"""Secret-safe dotenv copying for the local NVIDIA NIM configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

REQUIRED_KEYS = ("nvidia_base_url", "nvidia_api_key_ds4")


def copy_nim_env(source: Path, target: Path, *, overwrite: bool = False) -> None:
    """Write a minimal target dotenv without displaying either secret value."""

    if not source.is_file():
        raise SystemExit(f"Source dotenv does not exist: {source}")
    if target.exists() and not overwrite:
        raise SystemExit(f"Target already exists: {target} (pass --overwrite to replace it)")

    values = dotenv_values(source)
    missing = [key for key in REQUIRED_KEYS if not (values.get(key) or "").strip()]
    if missing:
        raise SystemExit("Source dotenv is missing required NIM setting(s): " + ", ".join(missing))

    target.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{key}={values[key]}\n" for key in REQUIRED_KEYS)
    target.write_text(body, encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
