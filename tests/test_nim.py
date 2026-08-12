from pathlib import Path

import pytest

from claim2wiki.ai import (
    NimCompatibilityError,
    NimConfigurationError,
    NimSettings,
    check_nim,
    is_transient_ai_error,
)
from claim2wiki.ai.settings import DEFAULT_NIM_MODEL


def test_load_settings_and_repr_do_not_expose_secret(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "nvidia_base_url=https://integrate.api.nvidia.com/v1/\n"
        "nvidia_api_key_ds4=secret-test-key\n",
        encoding="utf-8",
    )

    settings = NimSettings.load(env_path, environ={})

    assert settings.base_url == "https://integrate.api.nvidia.com/v1"
    assert settings.model == DEFAULT_NIM_MODEL
    assert "secret-test-key" not in repr(settings)


def test_process_environment_overrides_dotenv(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "nvidia_base_url=https://file.example/v1\nnvidia_api_key_ds4=file-secret\n",
        encoding="utf-8",
    )

    settings = NimSettings.load(
        env_path,
        environ={
            "nvidia_base_url": "https://process.example/v1",
            "nvidia_api_key_ds4": "process-secret",
        },
    )

    assert settings.base_url == "https://process.example/v1"
    assert settings.api_key == "process-secret"


@pytest.mark.parametrize(
    "content,missing_name",
    [
        ("nvidia_api_key_ds4=secret\n", "nvidia_base_url"),
        ("nvidia_base_url=https://example.test/v1\n", "nvidia_api_key_ds4"),
    ],
)
def test_missing_settings_are_explicit(tmp_path: Path, content: str, missing_name: str):
    env_path = tmp_path / ".env"
    env_path.write_text(content, encoding="utf-8")

    with pytest.raises(NimConfigurationError, match=missing_name):
        NimSettings.load(env_path, environ={})


def test_nim_preflight_retries_transient_overload(monkeypatch):
    settings = NimSettings(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="secret-test-key",
    )
    attempts = 0
    waits = []

    def responses_check(_settings):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            cause = RuntimeError("Error code: 529 - service temporarily overloaded")
            raise NimCompatibilityError("safe wrapper") from cause

    monkeypatch.setattr("claim2wiki.ai.clients.check_responses_api", responses_check)

    check_nim(settings, retry_delays=(20, 60, 120), sleeper=waits.append)

    assert attempts == 3
    assert waits == [20, 60]


def test_nim_preflight_does_not_retry_permanent_failure(monkeypatch):
    settings = NimSettings(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="secret-test-key",
    )
    waits = []

    def responses_check(_settings):
        raise NimCompatibilityError("structured output mismatch")

    monkeypatch.setattr("claim2wiki.ai.clients.check_responses_api", responses_check)

    with pytest.raises(NimCompatibilityError, match="structured output mismatch"):
        check_nim(settings, retry_delays=(20, 60), sleeper=waits.append)

    assert waits == []


def test_internal_server_error_is_transient():
    class InternalServerError(RuntimeError):
        status_code = 500

    assert is_transient_ai_error(InternalServerError("provider failure"))
    assert is_transient_ai_error(RuntimeError("Internal server error"))
