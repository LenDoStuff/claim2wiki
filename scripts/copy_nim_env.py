"""Copy only the NVIDIA NIM settings from one dotenv file to another."""

from __future__ import annotations

import argparse
from pathlib import Path

from claim2wiki.env_copy import REQUIRED_KEYS, copy_nim_env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    copy_nim_env(args.source.resolve(), args.target.resolve(), overwrite=args.overwrite)
    print(f"Copied {', '.join(REQUIRED_KEYS)} to {args.target} without displaying values.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
