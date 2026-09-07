"""AI provider configuration and selection."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, TypeAlias, TypeVar

from dotenv import dotenv_values


class AIServiceError(RuntimeError):
    """Raised when an external AI service cannot complete a request."""


class NimConfigurationError(AIServiceError):
    """Raised when required NIM settings are absent or invalid."""


class NimCompatibilityError(AIServiceError):
    """Raised when NIM does not satisfy the required API contract."""


class AzureConfigurationError(AIServiceError):
    """Raised when required Azure settings are absent or invalid."""


DEFAULT_RETRY_DELAYS = (20.0, 60.0, 120.0)
DEFAULT_NIM_MODEL = "deepseek-ai/deepseek-v4-flash-0731"
_TRANSIENT_MARKERS = (
    "429",
    "too many requests",
    "rate limit",
    "internal server error",
    "529",
    "overloaded",
    "503",
    "service unavailable",
    "504",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection error",
)
_T = TypeVar("_T")


def _load_value(
    process: Mapping[str, str],
    values: Mapping[str, str | None],
    *names: str,
) -> str:
    for name in names:
        value = process.get(name)
        if value:
            return str(value).strip()
    for name in names:
        value = values.get(name)
        if value:
            return str(value).strip()
    return ""


def _validated_url(value: str, name: str) -> str:
    if not value:
        raise AzureConfigurationError(f"Missing required Azure setting: {name}")
    if not value.startswith(("http://", "https://")):
        raise AzureConfigurationError(f"{name} must be an http:// or https:// URL")
    return value.rstrip("/")


def _load_config(
    env_path: Path | str,
    config_path: Path | str | None,
) -> dict[str, object]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(env_path).parent / "claim2wiki.toml"
    )
    if not path.is_file():
        return {}
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise AIServiceError(f"Cannot read Claim2Wiki configuration: {path}") from exc
    if not isinstance(config, dict):
        raise AIServiceError(f"Claim2Wiki configuration must be a TOML table: {path}")
    return config


def _section_value(config: Mapping[str, object], section: str, key: str) -> str:
    table = config.get(section)
    if table is None:
        return ""
    if not isinstance(table, dict):
        raise AIServiceError(f"claim2wiki.toml [{section}] must be a table")
    value = table.get(key)
    if value is None:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise AIServiceError(f"claim2wiki.toml [{section}] {key} must be a non-empty string")
    return value.strip()


def _configured_provider(
    section: str,
    env_names: tuple[str, ...],
    env_path: Path | str,
    environ: Mapping[str, str] | None,
    config_path: Path | str | None,
    *,
    default: str,
    allowed: set[str],
) -> str:
    process = os.environ if environ is None else environ
    provider = _load_value(process, dotenv_values(Path(env_path)), *env_names).casefold()
    if not provider:
        provider = _section_value(
            _load_config(env_path, config_path), section, "provider"
        ).casefold()
    provider = provider or default
    if provider not in allowed:
        choices = " or ".join(repr(value) for value in sorted(allowed))
        raise AIServiceError(f"[{section}] provider must be {choices}")
    return provider


@dataclass(frozen=True)
class NimSettings:
    """Secret-safe NVIDIA NIM settings."""

    base_url: str
    api_key: str = field(repr=False)
    model: str = DEFAULT_NIM_MODEL
    reasoning_effort: Literal["low", "medium", "high"] = "medium"

    @classmethod
    def load(
        cls,
        env_path: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
        config_path: Path | str | None = None,
    ) -> "NimSettings":
        process = os.environ if environ is None else environ
        values = dotenv_values(Path(env_path))
        config = _load_config(env_path, config_path)
        base_url = _load_value(process, values, "nvidia_base_url")
        api_key = _load_value(process, values, "nvidia_api_key_ds4")
        model = _load_value(
            process,
            values,
            "CLAIM2WIKI_NIM_MODEL",
            "NVIDIA_NIM_MODEL",
            "nvidia_model",
        ) or _section_value(config, "nim", "model")
        reasoning_effort = _section_value(config, "nim", "reasoning_effort") or "medium"
        if reasoning_effort not in {"low", "medium", "high"}:
            raise NimConfigurationError(
                "claim2wiki.toml [nim] reasoning_effort must be 'low', 'medium', or 'high'"
            )
        missing = [
            name
            for name, value in (
                ("nvidia_base_url", base_url),
                ("nvidia_api_key_ds4", api_key),
            )
            if not value
        ]
        if missing:
            raise NimConfigurationError("Missing required NIM setting(s): " + ", ".join(missing))
        if not base_url.startswith(("http://", "https://")):
            raise NimConfigurationError("nvidia_base_url must be an http:// or https:// URL")
        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model or DEFAULT_NIM_MODEL,
            reasoning_effort=reasoning_effort,
        )


@dataclass(frozen=True)
class AzureLlmSettings:
    """Azure AI Projects settings for text briefs and claim synthesis."""

    project_endpoint: str
    model: str

    @classmethod
    def load(
        cls,
        env_path: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> "AzureLlmSettings":
        process = os.environ if environ is None else environ
        values = dotenv_values(Path(env_path))
        project_endpoint = _load_value(
            process,
            values,
            "azure_project_endpoint",
            "AZURE_PROJECT_ENDPOINT",
        )
        deployment = _load_value(
            process,
            values,
            "azure_llm_deployment",
            "AZURE_LLM_DEPLOYMENT",
        )
        missing = [
            name
            for name, value in (
                ("azure_project_endpoint", project_endpoint),
                ("azure_llm_deployment", deployment),
            )
            if not value
        ]
        if missing:
            raise AzureConfigurationError(
                "Missing required Azure LLM setting(s): " + ", ".join(missing)
            )
        return cls(
            project_endpoint=_validated_url(
                project_endpoint,
                "azure_project_endpoint",
            ),
            model=deployment,
        )


LlmSettings: TypeAlias = NimSettings | AzureLlmSettings


def _configured_llm_provider(
    env_path: Path | str = Path(".env"),
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> str:
    return _configured_provider(
        "llm",
        ("claim2wiki_llm_provider", "CLAIM2WIKI_LLM_PROVIDER"),
        env_path,
        environ,
        config_path,
        default="nim",
        allowed={"nim", "azure", "azure_ai_projects"},
    )


def load_llm_settings(
    env_path: Path | str = Path(".env"),
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> LlmSettings:
    """Load the TOML-configured text provider, with a deployment override."""

    process = os.environ if environ is None else environ
    provider = _configured_llm_provider(env_path, process, config_path)
    if provider == "nim":
        return NimSettings.load(env_path, environ=process, config_path=config_path)
    return AzureLlmSettings.load(env_path, environ=process)


@dataclass(frozen=True)
class AzureVisionSettings:
    """Azure AI Projects settings used only for image-based PDF splitting."""

    project_endpoint: str
    vision_deployment: str

    @classmethod
    def load(
        cls,
        env_path: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> "AzureVisionSettings":
        process = os.environ if environ is None else environ
        values = dotenv_values(Path(env_path))
        project_endpoint = _load_value(
            process,
            values,
            "azure_project_endpoint",
            "AZURE_PROJECT_ENDPOINT",
        )
        deployment = _load_value(
            process,
            values,
            "azure_vision_deployment",
            "AZURE_VISION_DEPLOYMENT",
        )
        missing = [
            name
            for name, value in (
                ("azure_project_endpoint", project_endpoint),
                ("azure_vision_deployment", deployment),
            )
            if not value
        ]
        if missing:
            raise AzureConfigurationError(
                "Missing required Azure setting(s): " + ", ".join(missing)
            )
        return cls(
            project_endpoint=_validated_url(project_endpoint, "azure_project_endpoint"),
            vision_deployment=deployment,
        )


@dataclass(frozen=True)
class AzureOcrSettings:
    """Azure Document Intelligence settings used only for searchable-PDF OCR."""

    document_intelligence_endpoint: str

    @classmethod
    def load(
        cls,
        env_path: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> "AzureOcrSettings":
        process = os.environ if environ is None else environ
        endpoint = _load_value(
            process,
            dotenv_values(Path(env_path)),
            "azure_document_intelligence_endpoint",
            "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT",
            "DOCUMENTINTELLIGENCE_ENDPOINT",
        )
        return cls(
            document_intelligence_endpoint=_validated_url(
                endpoint,
                "azure_document_intelligence_endpoint",
            )
        )


SplitterSettings: TypeAlias = NimSettings | AzureVisionSettings
OcrSettings: TypeAlias = AzureOcrSettings


def load_splitter_settings(
    env_path: Path | str = Path(".env"),
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> SplitterSettings:
    """Load settings for text-based NIM or image-based Azure splitting."""

    process = os.environ if environ is None else environ
    provider = _configured_provider(
        "splitter",
        ("claim2wiki_splitter_provider", "CLAIM2WIKI_SPLITTER_PROVIDER"),
        env_path,
        process,
        config_path,
        default=_configured_llm_provider(env_path, process, config_path),
        allowed={"nim", "azure"},
    )
    if provider == "nim":
        return NimSettings.load(env_path, environ=process, config_path=config_path)
    return AzureVisionSettings.load(env_path, environ=process)


def load_ocr_settings(
    env_path: Path | str = Path(".env"),
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> OcrSettings | None:
    """Load the independently configured OCR provider, or disable OCR with ``none``."""

    process = os.environ if environ is None else environ
    llm_provider = _configured_llm_provider(env_path, process, config_path)
    provider = _configured_provider(
        "ocr",
        ("claim2wiki_ocr_provider", "CLAIM2WIKI_OCR_PROVIDER"),
        env_path,
        process,
        config_path,
        default="azure" if llm_provider != "nim" else "none",
        allowed={"azure", "none"},
    )
    return AzureOcrSettings.load(env_path, environ=process) if provider == "azure" else None
