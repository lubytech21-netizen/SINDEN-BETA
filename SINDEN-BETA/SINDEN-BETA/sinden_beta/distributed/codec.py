"""Compressed project/package archives. Compression is not quantum computing."""
from pathlib import Path
import tarfile
import zstandard as zstd

def compress_directory(source: str, output: str, level: int = 10) -> dict:
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_dir():
        raise ValueError(f"Source directory does not exist: {source_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(level=max(1, min(level, 19)))
    with output_path.open("wb") as raw:
        with compressor.stream_writer(raw) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for item in source_path.rglob("*"):
                    if item.is_file() and not any(
                        part in {".git", ".venv", "__pycache__", "node_modules"}
                        for part in item.parts
                    ):
                        archive.add(item, arcname=item.relative_to(source_path))
    return {
        "archive": str(output_path),
        "format": "tar.zst",
        "compression": "Zstandard",
        "size_bytes": output_path.stat().st_size
    }

def extract_archive(archive_path: str, destination: str) -> None:
    """Extract only regular files/directories; reject path traversal and links."""
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    dctx = zstd.ZstdDecompressor()
    with open(archive_path, "rb") as raw:
        with dctx.stream_reader(raw) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as archive:
                for member in archive:
                    target = (dest / member.name).resolve()
                    if dest not in target.parents and target != dest:
                        raise ValueError("Unsafe archive path detected.")
                    if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                        raise ValueError("Archive contains unsupported entry type.")
                    archive.extract(member, path=dest, filter="data")
