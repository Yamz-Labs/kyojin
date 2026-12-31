# SPDX-License-Identifier: MIT
"""`kyojin` CLI: launch, connect, top and check (zero-dependency UX; check needs huggingface_hub)."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .add.precheck import add_parser as add_check_parser, check_main
from .ux.connect import add_parser as add_connect_parser, connect_main
from .ux.launch import add_parser as add_launch_parser, launch_main
from .ux.top import add_parser as add_top_parser, top_main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kyojin",
        description="Kyojin V2 UX: launch a local model, connect your client, watch the server.",
    )
    ap.add_argument("--version", action="version", version=f"kyojin {__version__}")
    sub = ap.add_subparsers(dest="command")
    add_launch_parser(sub)
    add_connect_parser(sub)
    add_top_parser(sub)
    add_check_parser(sub)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args, extra = ap.parse_known_args(argv)
    # launch passes the server's options on; a stray word is a mistake to say now, not after a download
    if extra and (args.command != "launch" or not extra[0].startswith("-")):
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if args.command == "launch":
            args.server_args = [x for x in extra if x != "--"]
            return launch_main(args)
        if args.command == "connect":
            return connect_main(args)
        if args.command == "top":
            return top_main(args)
        if args.command == "check":
            return check_main(args)
    except KeyboardInterrupt:
        return 130
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
