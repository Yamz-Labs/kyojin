# SPDX-License-Identifier: MIT
"""Support `python -m kyojin_core ...` as an alias for the `kyojin` CLI."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
