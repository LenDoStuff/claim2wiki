from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from claim2wiki.ai.clients import StructuredClient, open_azure_openai_client
from claim2wiki.ai.documents import create_searchable_pdf, parse_azure_vision
from claim2wiki.ai.settings import (
    AzureConfigurationError,
    AzureLlmSettings,
    AzureOcrSettings,
    AzureVisionSettings,
    NimSettings,
    load_llm_settings,
    load_ocr_settings,
    load_splitter_settings,
)


class _Answer(BaseModel):
    value: str


def _vision_settings() -> AzureVisionSettings:
    return AzureVisionSettings(
        project_endpoint="https://example.services.ai.azure.com/api/projects/demo",
        vision_deployment="claims-vision",
    )


def test_azure_settings_load_independently_and_validate_values(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "azure_project_endpoint=https://file.invalid/project\n"
        "azure_vision_deployment=file-model\n",
        encoding="utf-8",
    )

    vision = AzureVisionSettings.load(
        env_path,
        environ={
            "AZURE_PROJECT_ENDPOINT": "https://project.example/api/projects/claims/",
            "AZURE_VISION_DEPLOYMENT": "vision-model",
        },
    )
    ocr = AzureOcrSettings.load(
        env_path,
        environ={"DOCUMENTINTELLIGENCE_ENDPOINT": "https://documents.example/"},
    )

    assert vision.project_endpoint == "https://project.example/api/projects/claims"
    assert vision.vision_deployment == "vision-model"
    assert ocr.document_intelligence_endpoint == "https://documents.example"
    with pytest.raises(AzureConfigurationError, match="document_intelligence"):
        AzureOcrSettings.load(env_path, environ={})


def test_text_provider_settings_select_nim_or_azure(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "azure_project_endpoint=https://project.example/api/projects/claims/\n"
        "azure_llm_deployment=claims-text\n",
        encoding="utf-8",
    )
    (tmp_path / "claim2wiki.toml").write_text(
        '[llm]\nprovider = "azure"\n',
        encoding="utf-8",
    )

    azure = load_llm_settings(env_path, environ={})
    nim = load_llm_settings(
        env_path,
        environ={
            "CLAIM2WIKI_LLM_PROVIDER": "nim",
            "nvidia_base_url": "https://nim.example/v1",
            "nvidia_api_key_ds4": "secret",
        },
    )

    assert azure == AzureLlmSettings(
        project_endpoint="https://project.example/api/projects/claims",
        model="claims-text",
    )
    assert isinstance(nim, NimSettings)


def test_text_splitter_and_ocr_providers_are_independent(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "nvidia_base_url=https://nim.example/v1\n"
        "nvidia_api_key_ds4=secret\n"
        "azure_project_endpoint=https://project.example/api/projects/claims/\n"
        "azure_vision_deployment=claims-vision\n"
        "azure_document_intelligence_endpoint=https://documents.example/\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "claim2wiki.toml"
    config_path.write_text(
        '[llm]\nprovider = "nim"\n\n'
        '[splitter]\nprovider = "azure"\n\n'
        '[ocr]\nprovider = "azure"\n\n'
        '[nim]\nmodel = "deepseek-custom"\n',
        encoding="utf-8",
    )

    text = load_llm_settings(env_path, environ={})
    splitter = load_splitter_settings(env_path, environ={})
    ocr = load_ocr_settings(env_path, environ={})
    nim_splitter = load_splitter_settings(
        env_path,
        environ={
            "CLAIM2WIKI_SPLITTER_PROVIDER": "nim",
            "nvidia_base_url": "https://nim.example/v1",
            "nvidia_api_key_ds4": "secret",
        },
    )

    assert isinstance(text, NimSettings)
    assert text.model == "deepseek-custom"
    assert splitter == AzureVisionSettings(
        project_endpoint="https://project.example/api/projects/claims",
        vision_deployment="claims-vision",
    )
    assert ocr == AzureOcrSettings(
        document_intelligence_endpoint="https://documents.example"
    )
    assert load_ocr_settings(
        env_path,
        environ={"CLAIM2WIKI_OCR_PROVIDER": "none"},
    ) is None
    assert isinstance(nim_splitter, NimSettings)


def test_nim_model_environment_override_wins_over_toml(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "nvidia_base_url=https://nim.example/v1\n"
        "nvidia_api_key_ds4=secret\n",
        encoding="utf-8",
    )
    (tmp_path / "claim2wiki.toml").write_text(
        '[nim]\nmodel = "toml-model"\nreasoning_effort = "low"\n',
        encoding="utf-8",
    )

    settings = NimSettings.load(
        env_path,
        environ={"CLAIM2WIKI_NIM_MODEL": "environment-model"},
    )

    assert settings.model == "environment-model"
    assert settings.reasoning_effort == "low"


def test_nim_structured_client_falls_back_to_chat_json_schema(monkeypatch):
    class NotFoundError(RuntimeError):
        status_code = 404

    responses = SimpleNamespace(parse=lambda **_: (_ for _ in ()).throw(NotFoundError()))
    chat_calls = []

    def create(**kwargs):
        chat_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":"ok"}'))]
        )

    fake_client = SimpleNamespace(
        responses=responses,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )

    @contextmanager
    def open_fake(_settings):
        yield fake_client

    monkeypatch.setattr("claim2wiki.ai.clients.open_nim_client", open_fake)
    client = StructuredClient(
        NimSettings(base_url="https://nim.example/v1", api_key="secret"),
        retry_delays=(),
    )

    parsed = client.parse(system="system", user="user", output_type=_Answer, label="test")

    assert parsed == _Answer(value="ok")
    assert chat_calls[0]["response_format"]["json_schema"]["strict"] is True
    assert chat_calls[0]["reasoning_effort"] == "medium"
    assert chat_calls[0]["extra_body"] == {"chat_template_kwargs": {"thinking": False}}


def test_invalid_provider_json_retains_response_metadata_without_credentials(monkeypatch):
    from claim2wiki.ai.settings import AIServiceError

    response = SimpleNamespace(
        id="response-1", model="model", usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":'),
                                 finish_reason="length")],
    )

    @contextmanager
    def open_fake(_settings):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: response,
        )))

    monkeypatch.setattr("claim2wiki.ai.clients.open_nim_client", open_fake)
    client = StructuredClient(NimSettings(base_url="https://nim.example/v1", api_key="secret",
                                          model="model", reasoning_effort="low"), retry_delays=())
    client._responses_supported = False
    with pytest.raises(AIServiceError):
        client.parse(system="Return JSON", user="Evidence", output_type=_Answer, label="test")
    assert client.last_response == '{"value":'
    assert client.last_metadata["finish_reason"] == "length"
    assert client.last_metadata["response_id"] == "response-1"
    assert "secret" not in repr(client.cache_identity)
    assert client.cache_identity["reasoning_effort"] == "low"


def test_azure_structured_client_uses_project_openai_client(monkeypatch):
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_parsed=_Answer(value="azure"))

    @contextmanager
    def open_fake(_settings):
        yield SimpleNamespace(responses=SimpleNamespace(parse=parse))

    monkeypatch.setattr("claim2wiki.ai.clients.open_azure_openai_client", open_fake)
    client = StructuredClient(
        AzureLlmSettings(
            project_endpoint="https://project.example/api/projects/claims",
            model="claims-text",
        ),
        retry_delays=(),
    )

    parsed = client.parse(system="system", user="user", output_type=_Answer, label="test")

    assert parsed == _Answer(value="azure")
    assert client.model == "azure-ai-projects/claims-text"
    assert calls == [
        {
            "model": "claims-text",
            "input": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "user"},
            ],
            "text_format": _Answer,
        }
    ]


def test_azure_project_client_calls_get_openai_client(monkeypatch):
    events = []

    class Credential:
        def close(self):
            events.append("credential.close")

    class OpenAIClient:
        def close(self):
            events.append("openai.close")

    class ProjectClient:
        def __init__(self, *, endpoint, credential):
            events.append((endpoint, credential))

        @staticmethod
        def get_openai_client():
            events.append("get_openai_client")
            return OpenAIClient()

        def close(self):
            events.append("project.close")

    monkeypatch.setattr("azure.identity.DefaultAzureCredential", Credential)
    monkeypatch.setattr("azure.ai.projects.AIProjectClient", ProjectClient)
    settings = AzureLlmSettings(
        project_endpoint="https://project.example/api/projects/claims",
        model="claims-text",
    )

    with open_azure_openai_client(settings) as client:
        assert isinstance(client, OpenAIClient)

    assert events[1] == "get_openai_client"
    assert events[-3:] == ["openai.close", "project.close", "credential.close"]


def test_azure_vision_request_shape_and_retry():
    attempts = []
    waits = []

    def parse(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            error = RuntimeError("service unavailable")
            error.status_code = 503
            raise error
        return SimpleNamespace(output_parsed=_Answer(value="classified"))

    messages = [{"role": "user", "content": [{"type": "input_image", "image_url": "data:"}]}]
    parsed = parse_azure_vision(
        SimpleNamespace(responses=SimpleNamespace(parse=parse)),
        _vision_settings(),
        input_messages=messages,
        output_type=_Answer,
        label="page batch",
        retry_delays=(0.25,),
        sleeper=waits.append,
    )

    assert parsed == _Answer(value="classified")
    assert waits == [0.25]
    assert attempts[-1] == {
        "model": "claims-vision",
        "input": messages,
        "text_format": _Answer,
        "temperature": 0.0,
    }


def test_document_intelligence_searchable_pdf_request_shape(tmp_path: Path):
    source = tmp_path / "input.pdf"
    target = tmp_path / "output.pdf"
    source.write_bytes(b"%PDF-input")
    calls = []

    class Poller:
        details = {"operation_id": "operation-123"}

        @staticmethod
        def result():
            return SimpleNamespace(model_id="prebuilt-read")

    class Client:
        @staticmethod
        def begin_analyze_document(model_id, **kwargs):
            calls.append(("begin", model_id, kwargs["body"].read(), kwargs["output"]))
            return Poller()

        @staticmethod
        def get_analyze_result_pdf(**kwargs):
            calls.append(("result", kwargs))
            return b"%PDF-searchable"

    create_searchable_pdf(Client(), source, target, label="scan", retry_delays=())

    assert calls[0][0:3] == ("begin", "prebuilt-read", b"%PDF-input")
    assert [getattr(item, "value", item) for item in calls[0][3]] == ["pdf"]
    assert calls[1] == (
        "result",
        {"model_id": "prebuilt-read", "result_id": "operation-123"},
    )
    assert target.read_bytes() == b"%PDF-searchable"
