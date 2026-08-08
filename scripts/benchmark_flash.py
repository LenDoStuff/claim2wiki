"""Build a two-document OpenKB canary with DeepSeek V4 Flash non-thinking mode.

This is intentionally separate from the production case wikis. It patches
LiteLLM in this process only so every OpenKB compiler request includes
``chat_template_kwargs.thinking=false`` without modifying upstream OpenKB.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import litellm
import yaml

from claim2wiki.constants import OPENKB_ENTITY_TYPES, WIKI_GUIDANCE, WIKI_GUIDANCE_MARKER
from claim2wiki.mlcr import case_by_uuid, load_cases, render_case_document
from claim2wiki.nim import NimSettings
from claim2wiki.openkb_runner import initialize_openkb_kb
from claim2wiki.source_citations import install_openkb_source_citations

CASE_UUID = "5bea0e37-15ab-4d5e-a4ee-f144cde6446e"
DOCUMENT_LIMIT = 2
NIM_MODEL = "deepseek-ai/deepseek-v4-flash"
OPENKB_MODEL = f"nvidia_nim/{NIM_MODEL}"
WIKI_NAME = f"benchmark-mlcr-{CASE_UUID}-deepseek-v4-flash-nonthink"
RETRY_DELAYS_SECONDS = (20.0, 60.0, 120.0)


def _nonthinking_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    patched = dict(kwargs)
    extra_body = dict(patched.get("extra_body") or {})
    chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
    chat_template_kwargs["thinking"] = False
    extra_body["chat_template_kwargs"] = chat_template_kwargs
    patched["extra_body"] = extra_body
    return patched


def _install_nonthinking_litellm_patch(metrics: list[dict[str, Any]]) -> None:
    """Inject the NIM chat-template flag and record secret-free call timing."""

    original_completion: Callable[..., Any] = litellm.completion
    original_acompletion: Callable[..., Any] = litellm.acompletion

    def completion(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = original_completion(*args, **_nonthinking_kwargs(kwargs))
        except Exception as exc:
            metrics.append(
                {
                    "api": "completion",
                    "seconds": round(time.perf_counter() - started, 3),
                    "outcome": type(exc).__name__,
                }
            )
            raise
        metrics.append(
            {
                "api": "completion",
                "seconds": round(time.perf_counter() - started, 3),
                "outcome": "ok",
            }
        )
        return result

    async def acompletion(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = await original_acompletion(*args, **_nonthinking_kwargs(kwargs))
        except Exception as exc:
            metrics.append(
                {
                    "api": "acompletion",
                    "seconds": round(time.perf_counter() - started, 3),
                    "outcome": type(exc).__name__,
                }
            )
            raise
        metrics.append(
            {
                "api": "acompletion",
                "seconds": round(time.perf_counter() - started, 3),
                "outcome": "ok",
            }
        )
        return result

    litellm.completion = completion
    litellm.acompletion = acompletion


def _configure(kb_dir: Path) -> None:
    config_path = kb_dir / ".openkb" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config.update(
        {
            "model": OPENKB_MODEL,
            "language": "en",
            "concurrency": 1,
            "parallel_tool_calls": False,
            "entity_types": list(OPENKB_ENTITY_TYPES),
        }
    )
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )

    agents_path = kb_dir / "wiki" / "AGENTS.md"
    agents_text = agents_path.read_text(encoding="utf-8")
    upstream_text = (
        agents_text.partition(WIKI_GUIDANCE_MARKER)[0]
        if WIKI_GUIDANCE_MARKER in agents_text
        else agents_text
    )
    agents_path.write_text(
        upstream_text.rstrip() + "\n" + WIKI_GUIDANCE,
        encoding="utf-8",
    )


def _stage_documents(kb_dir: Path) -> tuple[Path, ...]:
    case = case_by_uuid(load_cases(), CASE_UUID)
    document_dir = kb_dir / "raw" / "documents"
    document_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, document in enumerate(case.documents[:DOCUMENT_LIMIT], start=1):
        path = document_dir / document.markdown_filename
        path.write_text(
            render_case_document(case, document, index),
            encoding="utf-8",
        )
        paths.append(path)
    return tuple(paths)


def _add_with_retry(document_path: Path, kb_dir: Path) -> tuple[str, int, float]:
    from openkb.cli import add_single_file

    attempts = len(RETRY_DELAYS_SECONDS) + 1
    started = time.perf_counter()
    for attempt in range(attempts):
        print(f"Benchmark add {document_path.name}: attempt {attempt + 1}/{attempts}")
        outcome = add_single_file(document_path, kb_dir)
        if outcome in {"added", "skipped"}:
            return outcome, attempt + 1, time.perf_counter() - started
        if attempt == len(RETRY_DELAYS_SECONDS):
            break
        delay = RETRY_DELAYS_SECONDS[attempt]
        print(f"Retrying {document_path.name} in {delay:g}s...")
        time.sleep(delay)
    raise RuntimeError(f"OpenKB could not add {document_path.name} after {attempts} attempts")


def _validate(kb_dir: Path) -> dict[str, Any]:
    from openkb.cli import run_lint

    registry = json.loads(
        (kb_dir / ".openkb" / "hashes.json").read_text(encoding="utf-8")
    )
    sources = sorted((kb_dir / "wiki" / "sources").glob("*.md"))
    summaries = sorted((kb_dir / "wiki" / "summaries").glob("*.md"))
    concepts = sorted((kb_dir / "wiki" / "concepts").glob("*.md"))
    entities = sorted((kb_dir / "wiki" / "entities").glob("*.md"))
    lint_report = asyncio.run(run_lint(kb_dir))
    return {
        "registered_documents": len(registry),
        "sources": len(sources),
        "summaries": len(summaries),
        "concepts": len(concepts),
        "entities": len(entities),
        "index_exists": (kb_dir / "wiki" / "index.md").is_file(),
        "lint_report": str(lint_report) if lint_report else None,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    kb_dir = project_root / "wikis" / WIKI_NAME
    if (kb_dir / ".openkb").exists():
        raise RuntimeError(f"Benchmark wiki already exists: {kb_dir}")

    settings = NimSettings.load(project_root / ".env")
    os.environ.update(
        settings.openkb_environment(wikis_root=project_root / "wikis")
    )

    metrics: list[dict[str, Any]] = []
    _install_nonthinking_litellm_patch(metrics)
    install_openkb_source_citations()
    initialize_openkb_kb(kb_dir, OPENKB_MODEL)
    _configure(kb_dir)
    document_paths = _stage_documents(kb_dir)

    overall_started = time.perf_counter()
    documents: list[dict[str, Any]] = []
    for document_path in document_paths:
        outcome, attempts, elapsed = _add_with_retry(document_path, kb_dir)
        documents.append(
            {
                "name": document_path.name,
                "outcome": outcome,
                "attempts": attempts,
                "seconds": round(elapsed, 3),
            }
        )

    report = {
        "wiki": str(kb_dir),
        "case_uuid": CASE_UUID,
        "model": OPENKB_MODEL,
        "reasoning": "disabled",
        "documents": documents,
        "overall_seconds": round(time.perf_counter() - overall_started, 3),
        "llm_calls": metrics,
        "validation": _validate(kb_dir),
    }
    output_dir = kb_dir / "output"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / "benchmark-metrics.json"
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("CLAIM2WIKI_BENCHMARK_RESULT=" + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
