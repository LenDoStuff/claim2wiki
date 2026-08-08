"""NVIDIA NIM configuration and compatibility checks.

The direct client construction intentionally mirrors the sibling
knowledge-agent repository: an OpenAI SDK client with an explicit base URL,
API key, and SDK retries disabled.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Literal, Mapping, Sequence

from dotenv import dotenv_values
from openai import OpenAI
from pydantic import BaseModel

from claim2wiki.constants import NIM_MODEL, OPENKB_MODEL


class NimConfigurationError(RuntimeError):
    """Raised when required NIM settings are absent or invalid."""


class NimCompatibilityError(RuntimeError):
    """Raised when the configured endpoint does not satisfy the required API contract."""


DEFAULT_PREFLIGHT_RETRY_DELAYS = (20.0, 60.0, 120.0)
_TRANSIENT_NIM_MARKERS = (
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


@dataclass(frozen=True)
class NimSettings:
    """Secret-safe NVIDIA NIM settings."""

    base_url: str
    api_key: str = field(repr=False)
    model: str = NIM_MODEL

    @classmethod
    def load(
        cls,
        env_path: Path | str = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> "NimSettings":
        """Load process overrides first, then the target project's dotenv file."""

        process = os.environ if environ is None else environ
        values = dotenv_values(Path(env_path))

        base_url = (process.get("nvidia_base_url") or values.get("nvidia_base_url") or "").strip()
        api_key = (
            process.get("nvidia_api_key_ds4") or values.get("nvidia_api_key_ds4") or ""
        ).strip()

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
        return cls(base_url=base_url.rstrip("/"), api_key=api_key)

    def openkb_environment(
        self,
        base: Mapping[str, str] | None = None,
        *,
        wikis_root: Path | None = None,
    ) -> dict[str, str]:
        """Return an environment compatible with every OpenKB LLM call path."""

        env = dict(os.environ if base is None else base)
        env.update(
            {
                "LLM_API_KEY": self.api_key,
                "NVIDIA_NIM_API_KEY": self.api_key,
                "NVIDIA_NIM_API_BASE": self.base_url,
                "OPENAI_API_BASE": self.base_url,
            }
        )
        if wikis_root is not None:
            env["OPENKB_KB_ROOT"] = str(wikis_root.resolve())
        return env


@contextmanager
def open_nim_client(settings: NimSettings) -> Iterator[OpenAI]:
    """Open and reliably close the direct OpenAI-compatible NIM client."""

    client = OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        max_retries=0,
    )
    try:
        yield client
    finally:
        client.close()


class _ResponsesCheck(BaseModel):
    status: Literal["ok"]


def check_responses_api(settings: NimSettings) -> None:
    """Validate structured output, falling back when NIM omits `/responses`."""

    try:
        with open_nim_client(settings) as client:
            messages = [
                {
                    "role": "system",
                    "content": "Return the requested structured result exactly.",
                },
                {
                    "role": "user",
                    "content": 'Return JSON with one field: {"status": "ok"}.',
                },
            ]
            try:
                response = client.responses.parse(
                    model=settings.model,
                    input=messages,
                    text_format=_ResponsesCheck,
                    extra_body={"chat_template_kwargs": {"thinking": False}},
                )
                parsed = response.output_parsed
            except Exception as exc:
                is_not_found = (
                    getattr(exc, "status_code", None) == 404
                    or type(exc).__name__ == "NotFoundError"
                )
                if not is_not_found:
                    raise
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": _ResponsesCheck.__name__,
                            "strict": True,
                            "schema": _ResponsesCheck.model_json_schema(),
                        },
                    },
                    extra_body={"chat_template_kwargs": {"thinking": False}},
                )
                content = response.choices[0].message.content
                parsed = _ResponsesCheck.model_validate_json(content or "")
    except Exception as exc:
        raise NimCompatibilityError(
            f"NIM structured-output check failed: {type(exc).__name__}"
        ) from exc

    if parsed != _ResponsesCheck(status="ok"):
        raise NimCompatibilityError(
            "NIM structured-output check returned an unexpected result"
        )


def check_openkb_chat_api(settings: NimSettings) -> None:
    """Validate the LiteLLM Chat Completions JSON path used by OpenKB."""

    import litellm

    try:
        response = litellm.completion(
            model=OPENKB_MODEL,
            api_key=settings.api_key,
            api_base=settings.base_url,
            messages=[
                {
                    "role": "system",
                    "content": "Return only a valid JSON object.",
                },
                {
                    "role": "user",
                    "content": 'Return exactly {"status":"ok"}.',
                },
            ],
            response_format={"type": "json_object"},
            max_tokens=64,
            temperature=0,
            extra_body={"chat_template_kwargs": {"thinking": False}},
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
    except Exception as exc:
        raise NimCompatibilityError(
            f"OpenKB LiteLLM/NIM JSON check failed: {type(exc).__name__}"
        ) from exc

    if parsed != {"status": "ok"}:
        raise NimCompatibilityError("OpenKB LiteLLM/NIM JSON check returned an unexpected result")


def _is_transient_nim_error(exc: BaseException) -> bool:
    """Inspect a wrapped SDK/LiteLLM exception without exposing request data."""

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status_code = getattr(current, "status_code", None)
        if status_code in {429, 500, 529, 503, 504}:
            return True
        message = str(current).casefold()
        if any(marker in message for marker in _TRANSIENT_NIM_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


def check_nim(
    settings: NimSettings,
    *,
    retry_delays: Sequence[float] = DEFAULT_PREFLIGHT_RETRY_DELAYS,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Run both live NIM contracts with bounded transient-error backoff."""

    delays = tuple(retry_delays)
    if any(delay < 0 for delay in delays):
        raise ValueError("retry delays must be non-negative")
    attempts = len(delays) + 1
    for attempt in range(attempts):
        try:
            check_responses_api(settings)
            check_openkb_chat_api(settings)
            return
        except NimCompatibilityError as exc:
            if not _is_transient_nim_error(exc) or attempt == len(delays):
                raise
            delay = delays[attempt]
            print(
                "Transient NVIDIA NIM preflight failure; "
                f"retrying in {delay:g} seconds "
                f"(attempt {attempt + 2}/{attempts})."
            )
            sleeper(delay)
