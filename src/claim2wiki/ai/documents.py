"""Vision classification and searchable-PDF operations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

from pydantic import BaseModel

from claim2wiki.ai.clients import retry_ai_call
from claim2wiki.ai.settings import (
    DEFAULT_RETRY_DELAYS,
    AIServiceError,
    AzureVisionSettings,
)


def parse_azure_vision(
    client: Any,
    settings: AzureVisionSettings,
    *,
    input_messages: list[dict[str, Any]],
    output_type: type[BaseModel],
    label: str,
    temperature: float = 0.0,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleeper: Callable[[float], None] = time.sleep,
) -> BaseModel:
    """Run one typed Azure vision request through the Responses API."""

    def request() -> BaseModel:
        response = client.responses.parse(
            model=settings.vision_deployment,
            input=input_messages,
            text_format=output_type,
            temperature=temperature,
        )
        if response.output_parsed is None:
            raise AIServiceError("Azure vision returned no structured output")
        return response.output_parsed

    return retry_ai_call(
        request,
        label=label,
        retry_delays=retry_delays,
        sleeper=sleeper,
    )


def create_searchable_pdf(
    client: Any,
    input_pdf: Path,
    output_pdf: Path,
    *,
    label: str,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Create a searchable PDF with Azure Document Intelligence prebuilt-read."""

    from azure.ai.documentintelligence.models import AnalyzeOutputOption

    def request() -> bytes:
        with input_pdf.open("rb") as stream:
            poller = client.begin_analyze_document(
                "prebuilt-read",
                body=stream,
                output=[AnalyzeOutputOption.PDF],
            )
        result = poller.result()
        operation_id = poller.details["operation_id"]
        response = client.get_analyze_result_pdf(
            model_id=result.model_id,
            result_id=operation_id,
        )
        if isinstance(response, (bytes, bytearray)):
            return bytes(response)
        return b"".join(response)

    content = retry_ai_call(
        request,
        label=label,
        retry_delays=retry_delays,
        sleeper=sleeper,
    )
    if not content:
        raise AIServiceError(f"Document Intelligence returned an empty PDF for {label}")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_pdf.with_suffix(output_pdf.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(output_pdf)
