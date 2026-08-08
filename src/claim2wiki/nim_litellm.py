"""LiteLLM request policy for NVIDIA NIM models used through OpenKB."""

from __future__ import annotations

from functools import wraps
from typing import Any, Awaitable, Callable

from claim2wiki.constants import OPENKB_MODEL

_PATCH_MARKER = "_claim2wiki_nim_nonthinking"


def nonthinking_kwargs(model: object, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return request kwargs with DeepSeek V4 Flash reasoning disabled."""

    if model != OPENKB_MODEL:
        return kwargs
    patched = dict(kwargs)
    extra_body = dict(patched.get("extra_body") or {})
    chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
    chat_template_kwargs["thinking"] = False
    extra_body["chat_template_kwargs"] = chat_template_kwargs
    patched["extra_body"] = extra_body
    return patched


def install_nonthinking_litellm() -> None:
    """Patch this process's LiteLLM calls without modifying upstream OpenKB."""

    import litellm

    if getattr(litellm, _PATCH_MARKER, False):
        return

    original_completion: Callable[..., Any] = litellm.completion
    original_acompletion: Callable[..., Awaitable[Any]] = litellm.acompletion

    @wraps(original_completion)
    def completion(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", args[0] if args else None)
        return original_completion(*args, **nonthinking_kwargs(model, kwargs))

    @wraps(original_acompletion)
    async def acompletion(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", args[0] if args else None)
        return await original_acompletion(*args, **nonthinking_kwargs(model, kwargs))

    litellm.completion = completion
    litellm.acompletion = acompletion
    setattr(litellm, _PATCH_MARKER, True)
