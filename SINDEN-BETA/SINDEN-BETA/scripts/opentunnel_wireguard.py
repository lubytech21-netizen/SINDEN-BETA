#!/usr/bin/env python3
"""Manage an OpenTunnel.net WireGuard profile for SINDEN-BETA nodes.

This script uses a WireGuard configuration file created/downloaded by the user
from OpenTunnel.net. It never stores account credentials in source code.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(args: list[str]) -> int:
    try:
        proc = subprocess.run(args, check=False)
        return proc.returncode
    except FileNotFoundError:
        print(f"Required command not found: {args[0]}", file=sys.stderr)
        return 127


def main() -> int:
    parser = argparse.ArgumentParser(description="SINDEN-BETA OpenTunnel.net WireGuard helper")
    parser.add_argument("action", choices=("up", "down", "status", "check"))
    parser.add_argument(
        "--config",
        default=os.getenv("OPENTUNNEL_WG_CONFIG", "/etc/wireguard/sinden.conf"),
        help="Path to the WireGuard .conf downloaded from OpenTunnel.net",
    )
    parser.add_argument(
        "--interface",
        default=os.getenv("OPENTUNNEL_INTERFACE", "sinden"),
        help="WireGuard interface name (default: sinden)",
    )
    ns = parser.parse_args()
    config = Path(ns.config).expanduser()

    if ns.action == "check":
        missing = [cmd for cmd in ("wg", "wg-quick") if shutil.which(cmd) is None]
        if missing:
            print("Missing commands:", ", ".join(missing))
            print("Install WireGuard tools for your OS, then retry.")
            return 1
        if not config.is_file():
            print(f"WireGuard config not found: {config}")
            print("Download your own WireGuard profile from OpenTunnel.net and set OPENTUNNEL_WG_CONFIG.")
            return 1
        print(f"WireGuard tools found; config exists: {config}")
        return 0

    if shutil.which("wg-quick") is None:
        print("wg-quick is not installed. Install WireGuard tools first.", file=sys.stderr)
        return 1
    if ns.action in ("up", "down") and not config.is_file():
        print(f"WireGuard config not found: {config}", file=sys.stderr)
        return 1

    if ns.action == "up":
        # The config filename determines the interface name for wg-quick.
        # Use a temporary canonical name only when the supplied filename differs.
        if config.stem != ns.interface:
            print(
                f"wg-quick uses the config filename as interface name. "
                f"Rename/copy it to /etc/wireguard/{ns.interface}.conf, then run up.",
                file=sys.stderr,
            )
            return 2
        return run(["sudo", "wg-quick", "up", str(config)])
    if ns.action == "down":
        return run(["sudo", "wg-quick", "down", ns.interface])
    return run(["sudo", "wg", "show", ns.interface])


if __name__ == "__main__":
    raise SystemExit(main())
