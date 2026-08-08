from claim2wiki.constants import OPENKB_MODEL
from claim2wiki.nim_litellm import nonthinking_kwargs


def test_flash_requests_disable_thinking_and_preserve_existing_body():
    original = {
        "temperature": 0,
        "extra_body": {
            "chat_template_kwargs": {"reasoning_effort": "high"},
            "provider_option": "kept",
        },
    }

    patched = nonthinking_kwargs(OPENKB_MODEL, original)

    assert patched["temperature"] == 0
    assert patched["extra_body"]["provider_option"] == "kept"
    assert patched["extra_body"]["chat_template_kwargs"] == {
        "reasoning_effort": "high",
        "thinking": False,
    }
    assert "thinking" not in original["extra_body"]["chat_template_kwargs"]


def test_other_models_are_not_modified():
    original = {"temperature": 0}

    assert nonthinking_kwargs("nvidia_nim/another-model", original) is original
