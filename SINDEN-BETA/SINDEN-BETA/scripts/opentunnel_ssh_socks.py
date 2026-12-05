#!/usr/bin/env python3
"""Start an optional OpenTunnel.net SSH SOCKS5 proxy.

This is an outbound proxy only. It does NOT create a public URL or a node-to-node
private network. For private node networking, use the WireGuard profile helper.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys


def main() -> int:
    p = argparse.ArgumentParser(description="SINDEN-BETA OpenTunnel.net SSH SOCKS proxy")
    p.add_argument("--host", default=os.getenv("OPENTUNNEL_SSH_HOST", ""))
    p.add_argument("--port", type=int, default=int(os.getenv("OPENTUNNEL_SSH_PORT", "22")))
    p.add_argument("--user", default=os.getenv("OPENTUNNEL_SSH_USER", ""))
    p.add_argument("--local-port", type=int, default=int(os.getenv("OPENTUNNEL_SOCKS_PORT", "1080")))
    p.add_argument("--key", default=os.getenv("OPENTUNNEL_SSH_KEY", ""))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    if args.check:
        print("ssh:", shutil.which("ssh") or "NOT FOUND")
        print("host configured:", bool(args.host))
        print("user configured:", bool(args.user))
        print("private key configured:", bool(args.key))
        return 0

    if not args.host or not args.user:
        p.error("Set OPENTUNNEL_SSH_HOST and OPENTUNNEL_SSH_USER from your OpenTunnel.net account.")
    if shutil.which("ssh") is None:
        print("OpenSSH client is not installed.", file=sys.stderr)
        return 127

    cmd = [
        "ssh", "-N", "-D", f"127.0.0.1:{args.local_port}",
        "-p", str(args.port),
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "StrictHostKeyChecking=ask",
    ]
    if args.key:
        cmd += ["-i", args.key]
    cmd.append(f"{args.user}@{args.host}")
    print(f"Starting SOCKS5 proxy on 127.0.0.1:{args.local_port}")
    print("Use HTTPS_PROXY only if your application supports HTTP proxies; SOCKS-aware clients need socks5h://127.0.0.1:<port>.")
    print("This process does not expose the SINDEN-BETA API publicly.")
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
