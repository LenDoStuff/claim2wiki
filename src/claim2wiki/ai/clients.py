"""Provider clients, retries, structured responses, and health checks."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Literal, Sequence

from openai import OpenAI
from pydantic import BaseModel

from claim2wiki.ai.settings import (
    _T,
    _TRANSIENT_MARKERS,
    DEFAULT_RETRY_DELAYS,
    AIServiceError,
    AzureLlmSettings,
    AzureOcrSettings,
    AzureVisionSettings,
    LlmSettings,
    NimCompatibilityError,
    NimSettings,
)


@contextmanager
def open_nim_client(settings: NimSettings) -> Iterator[OpenAI]:
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, max_retries=0)
    try:
        yield client
    finally:
        client.close()


@contextmanager
def open_azure_openai_client(
    settings: AzureLlmSettings | AzureVisionSettings,
) -> Iterator[Any]:
    """Yield one Azure OpenAI client authenticated through Azure Identity."""

    from azure.ai.projects import AIProjectClient
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential()
    project_client = AIProjectClient(endpoint=settings.project_endpoint, credential=credential)
    openai_client = project_client.get_openai_client()
    try:
        yield openai_client
    finally:
        for value in (openai_client, project_client, credential):
            close = getattr(value, "close", None)
            if callable(close):
                close()


@contextmanager
def open_llm_client(settings: LlmSettings) -> Iterator[Any]:
    """Yield the selected provider's OpenAI-compatible text client."""

    context = (
        open_nim_client(settings)
        if isinstance(settings, NimSettings)
        else open_azure_openai_client(settings)
    )
    with context as client:
        yield client


@contextmanager
def open_document_intelligence_client(
    settings: AzureOcrSettings,
) -> Iterator[Any]:
    """Yield one Document Intelligence client using the same Azure identity chain."""

    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential()
    client = DocumentIntelligenceClient(
        endpoint=settings.document_intelligence_endpoint,
        credential=credential,
    )
    try:
        yield client
    finally:
        for value in (client, credential):
            close = getattr(value, "close", None)
            if callable(close):
                close()


def is_transient_ai_error(exc: BaseException) -> bool:
    """Inspect wrapped provider errors without exposing request content."""

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "status_code", None) in {429, 500, 529, 503, 504}:
            return True
        if any(marker in str(current).casefold() for marker in _TRANSIENT_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


def retry_ai_call(
    call: Callable[[], _T],
    *,
    label: str,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleeper: Callable[[float], None] = time.sleep,
) -> _T:
    delays = tuple(retry_delays)
    if any(delay < 0 for delay in delays):
        raise ValueError("retry delays must be non-negative")
    for attempt in range(len(delays) + 1):
        try:
            return call()
        except Exception as exc:
            if not is_transient_ai_error(exc) or attempt == len(delays):
                if isinstance(exc, AIServiceError):
                    raise
                detail = " ".join(str(exc).split())[:500]
                suffix = f": {detail}" if detail else ""
                raise AIServiceError(
                    f"AI service failed for {label}: {type(exc).__name__}{suffix}"
                ) from exc
            sleeper(delays[attempt])
    raise AssertionError("unreachable AI retry state")


class StructuredClient:
    """Reusable typed-output client for NIM or Azure AI Projects."""

    def __init__(
        self,
        settings: LlmSettings,
        *,
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.api_model = settings.model
        self.model = (
            settings.model
            if isinstance(settings, NimSettings)
            else f"azure-ai-projects/{settings.model}"
        )
        self.retry_delays = tuple(retry_delays)
        self.sleeper = sleeper
        self._responses_supported: bool | None = None
        self.last_metadata: dict[str, Any] = {}
        self.last_response: str | None = None

    @property
    def cache_identity(self) -> dict[str, str]:
        """Only non-secret settings that affect editorial output belong in checkpoints."""
        identity = {"model": self.model}
        if isinstance(self.settings, NimSettings):
            identity["reasoning_effort"] = self.settings.reasoning_effort
            identity["thinking"] = "false"
        return identity

    def _capture_response(self, response: Any, api: str) -> None:
        usage = getattr(response, "usage", None)
        self.last_metadata = {
            "api": api, "response_id": getattr(response, "id", None),
            "model": getattr(response, "model", self.api_model),
            "usage": usage.model_dump(mode="json") if hasattr(usage, "model_dump") else None,
        }
        if api == "chat.completions":
            self.last_response = response.choices[0].message.content
            self.last_metadata["finish_reason"] = getattr(
                response.choices[0], "finish_reason", None
            )
        else:
            self.last_response = getattr(response, "output_text", None)
            self.last_metadata["status"] = getattr(response, "status", None)

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        return getattr(exc, "status_code", None) == 404 or type(exc).__name__ == "NotFoundError"

    def _request(
        self,
        *,
        system: str,
        user: str,
        output_type: type[BaseModel],
    ) -> BaseModel:
        self.last_metadata = {}
        self.last_response = None
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        with open_llm_client(self.settings) as client:
            if isinstance(self.settings, AzureLlmSettings):
                response = client.responses.parse(
                    model=self.api_model,
                    input=messages,
                    text_format=output_type,
                )
                self._capture_response(response, "responses")
                if response.output_parsed is None:
                    raise AIServiceError("Azure LLM returned no structured output")
                return response.output_parsed
            if self._responses_supported is not False:
                try:
                    response = client.responses.parse(
                        model=self.api_model,
                        input=messages,
                        text_format=output_type,
                        reasoning={"effort": self.settings.reasoning_effort},
                        extra_body={"chat_template_kwargs": {"thinking": False}},
                    )
                    self._responses_supported = True
                    self._capture_response(response, "responses")
                    if response.output_parsed is None:
                        raise AIServiceError("NIM returned no structured output")
                    return response.output_parsed
                except Exception as exc:
                    if not self._is_not_found(exc):
                        raise
                    self._responses_supported = False

            response = client.chat.completions.create(
                model=self.api_model,
                messages=messages,
                reasoning_effort=self.settings.reasoning_effort,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_type.__name__,
                        "strict": True,
                        "schema": output_type.model_json_schema(),
                    },
                },
                extra_body={"chat_template_kwargs": {"thinking": False}},
            )
        self._capture_response(response, "chat.completions")
        content = self.last_response
        if not content:
            raise AIServiceError("NIM returned empty Chat Completions JSON")
        return output_type.model_validate_json(content)

    def parse(
        self,
        *,
        system: str,
        user: str,
        output_type: type[BaseModel],
        label: str,
    ) -> BaseModel:
        return retry_ai_call(
            lambda: self._request(system=system, user=user, output_type=output_type),
            label=label,
            retry_delays=self.retry_delays,
            sleeper=self.sleeper,
        )


class _ResponsesCheck(BaseModel):
    status: Literal["ok"]


def check_responses_api(settings: NimSettings) -> None:
    try:
        parsed = StructuredClient(settings, retry_delays=())._request(
            system="Return the requested structured result exactly.",
            user='Return JSON with one field: {"status": "ok"}.',
            output_type=_ResponsesCheck,
        )
    except Exception as exc:
        raise NimCompatibilityError(
            f"NIM structured-output check failed: {type(exc).__name__}"
        ) from exc
    if parsed != _ResponsesCheck(status="ok"):
        raise NimCompatibilityError("NIM structured-output check returned an unexpected result")


def check_nim(
    settings: NimSettings,
    *,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    retry_ai_call(
        lambda: check_responses_api(settings),
        label="NVIDIA NIM preflight",
        retry_delays=retry_delays,
        sleeper=sleeper,
    )


def check_llm(settings: LlmSettings) -> None:
    """Check the configured structured-output text provider."""

    if isinstance(settings, NimSettings):
        check_nim(settings)
        return
    try:
        parsed = StructuredClient(settings, retry_delays=())._request(
            system="Return the requested structured result exactly.",
            user='Return JSON with one field: {"status": "ok"}.',
            output_type=_ResponsesCheck,
        )
    except Exception as exc:
        raise AIServiceError(
            f"Azure AI Projects structured-output check failed: {type(exc).__name__}"
        ) from exc
    if parsed != _ResponsesCheck(status="ok"):
        raise AIServiceError(
            "Azure AI Projects structured-output check returned an unexpected result"
        )
