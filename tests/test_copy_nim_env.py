from pathlib import Path

import pytest
from dotenv import dotenv_values

from claim2wiki.env_copy import copy_nim_env


def test_copy_nim_env_selects_only_required_values(tmp_path: Path):
    source = tmp_path / "source.env"
    target = tmp_path / "target.env"
    source.write_text(
        "nvidia_base_url=https://integrate.api.nvidia.com/v1\n"
        "nvidia_api_key_ds4=secret-nim-key\n"
        "UNRELATED_SECRET=must-not-be-copied\n",
        encoding="utf-8",
    )

    copy_nim_env(source, target)

    assert dotenv_values(target) == {
        "nvidia_base_url": "https://integrate.api.nvidia.com/v1",
        "nvidia_api_key_ds4": "secret-nim-key",
    }
    assert "UNRELATED_SECRET" not in target.read_text(encoding="utf-8")


def test_copy_nim_env_refuses_overwrite(tmp_path: Path):
    source = tmp_path / "source.env"
    target = tmp_path / "target.env"
    source.write_text(
        "nvidia_base_url=https://example.test/v1\nnvidia_api_key_ds4=secret\n",
        encoding="utf-8",
    )
    target.write_text("existing=true\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="already exists"):
        copy_nim_env(source, target)
