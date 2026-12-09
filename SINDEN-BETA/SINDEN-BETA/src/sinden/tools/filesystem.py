"""Workspace-confined filesystem handlers using descriptor-relative access."""

import os
import secrets
import stat
from pathlib import Path


class WorkspaceFilesystem:
    """Read and write regular files beneath one explicitly configured root.

    Paths passed to handlers must be absolute paths already normalized by
    SecurityGate. Every path component is opened relative to a directory
    descriptor with O_NOFOLLOW to reject symlinks.
    """

    def __init__(self, workspace_root: str | os.PathLike, *, max_bytes: int = 1_048_576):
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer.")

        required_flags = ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC")
        if any(not hasattr(os, flag) for flag in required_flags):
            raise RuntimeError("Secure filesystem operations require O_DIRECTORY, O_NOFOLLOW and O_CLOEXEC.")

        if os.open not in os.supports_dir_fd:
            raise RuntimeError("This platform does not support descriptor-relative os.open.")

        self.root = Path(workspace_root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Workspace root must be an existing directory.")

        self.max_bytes = max_bytes

    def _open_root(self) -> int:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        return os.open(self.root, flags)

    def _relative_parts(self, path: str) -> tuple[str, ...]:
        if not isinstance(path, str) or not path:
            raise PermissionError("A normalized absolute resource path is required.")
        if "\x00" in path:
            raise PermissionError("Resource path contains a null byte.")

        candidate = Path(path)
        if not candidate.is_absolute():
            raise PermissionError("Filesystem handler requires an absolute normalized path.")

        if ".." in candidate.parts:
            raise PermissionError("Path traversal is not allowed.")

        try:
            relative = candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError("Resource path is outside the configured workspace.") from exc

        parts = relative.parts
        if not parts or any(part in ("", ".", "..") for part in parts):
            raise PermissionError("A file path inside the workspace is required.")
        return parts

    def _open_parent(self, parts: tuple[str, ...]) -> tuple[int, str]:
        root_fd = self._open_root()
        current_fd = root_fd
        try:
            for component in parts[:-1]:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
                next_fd = os.open(component, flags, dir_fd=current_fd)
                if current_fd != root_fd:
                    os.close(current_fd)
                current_fd = next_fd

            if current_fd == root_fd:
                parent_fd = os.dup(root_fd)
            else:
                parent_fd = current_fd
                current_fd = root_fd

            return parent_fd, parts[-1]
        finally:
            if current_fd >= 0:
                os.close(current_fd)

    @staticmethod
    def _check_regular_file(fd: int) -> os.stat_result:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError("Resource must be a regular file.")
        if info.st_nlink != 1:
            raise PermissionError("Files with multiple hard links are not allowed.")
        return info

    def read(self, payload: dict) -> dict:
        if not isinstance(payload, dict) or set(payload) != {"path"}:
            raise ValueError("workspace_read expects exactly one field: path.")

        parts = self._relative_parts(payload["path"])
        parent_fd, filename = self._open_parent(parts)
        file_fd = None
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            file_fd = os.open(filename, flags, dir_fd=parent_fd)
            info = self._check_regular_file(file_fd)
            if info.st_size > self.max_bytes:
                raise PermissionError("File exceeds the configured read limit.")

            chunks = []
            remaining = self.max_bytes + 1
            while remaining:
                chunk = os.read(file_fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)

            data = b"".join(chunks)
            if len(data) > self.max_bytes:
                raise PermissionError("File exceeds the configured read limit.")

            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("File content is not valid UTF-8.") from exc

            return {"path": str(self.root.joinpath(*parts)), "content": content}
        finally:
            if file_fd is not None:
                os.close(file_fd)
            os.close(parent_fd)

    def write(self, payload: dict) -> dict:
        if not isinstance(payload, dict) or set(payload) != {"path", "content"}:
            raise ValueError("workspace_write expects exactly path and content.")

        content = payload["content"]
        if not isinstance(content, str):
            raise ValueError("File content must be a string.")

        data = content.encode("utf-8")
        if len(data) > self.max_bytes:
            raise PermissionError("Content exceeds the configured write limit.")

        parts = self._relative_parts(payload["path"])
        parent_fd, filename = self._open_parent(parts)
        file_fd = None
        temp_name = None

        try:
            target_flags = (
                os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            )
            try:
                target_fd = os.open(
                    filename, target_flags, dir_fd=parent_fd
                )
            except FileNotFoundError:
                target_fd = None

            if target_fd is not None:
                try:
                    self._check_regular_file(target_fd)
                finally:
                    os.close(target_fd)

            create_flags = (
                os.O_WRONLY | os.O_CREAT | os.O_EXCL
                | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            )

            for _ in range(10):
                candidate = f".sinden-tmp-{secrets.token_hex(16)}"
                try:
                    file_fd = os.open(
                        candidate,
                        create_flags,
                        0o600,
                        dir_fd=parent_fd,
                    )
                    temp_name = candidate
                    break
                except FileExistsError:
                    continue
            else:
                raise FileExistsError("Unable to allocate temporary file.")

            view = memoryview(data)
            written = 0

            while written < len(view):
                count = os.write(file_fd, view[written:])
                if count <= 0:
                    raise OSError("Filesystem write made no progress.")
                written += count

            os.fchmod(file_fd, 0o600)
            os.fsync(file_fd)

            os.close(file_fd)
            file_fd = None

            os.replace(
                temp_name,
                filename,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            temp_name = None
            os.fsync(parent_fd)

            return {
                "path": str(self.root.joinpath(*parts)),
                "bytes_written": written,
            }
        finally:
            if file_fd is not None:
                os.close(file_fd)

            if temp_name is not None:
                try:
                    os.unlink(temp_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass

            os.close(parent_fd)

    def read_handler(self, payload: dict) -> dict:
        return self.read(payload)

    def write_handler(self, payload: dict) -> dict:
        return self.write(payload)


def register_workspace_filesystem(registry, filesystem):
    """Register workspace read/write tools with trusted security metadata."""
    from .interface import ToolSpec

    if not isinstance(filesystem, WorkspaceFilesystem):
        raise TypeError("filesystem must be a WorkspaceFilesystem instance.")

    read_spec = ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read a regular file inside the configured workspace.",
        handler=filesystem.read_handler,
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )

    write_spec = ToolSpec(
        name="workspace_write",
        capability="write",
        description="Write a regular file inside the configured workspace.",
        handler=filesystem.write_handler,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        destructive=True,
    )

    registry.register_many((read_spec, write_spec))

    return ("workspace_read", "workspace_write")
