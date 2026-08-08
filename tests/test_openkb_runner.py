from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import pytest
import yaml

from claim2wiki.constants import (
    OPENKB_ENTITY_TYPES,
    OPENKB_MODEL,
    PILOT_CASE_UUID,
    WIKI_GUIDANCE_MARKER,
)
from claim2wiki.mlcr import CaseDocument, CaseRecord
from claim2wiki.nim import NimSettings
from claim2wiki.openkb_runner import CommandResult, OpenKBCaseBuilder, OpenKBError


class FakeOpenKB:
    def __init__(
        self,
        *,
        transient_failures: dict[str, int] | None = None,
        permanent_failures: set[str] | None = None,
    ):
        self.calls = []
        self.init_calls = []
        self.transient_failures = dict(transient_failures or {})
        self.permanent_failures = set(permanent_failures or set())
        self.add_attempts: dict[str, int] = {}

    def initialize(self, kb_dir: Path, model: str) -> None:
        self.init_calls.append((kb_dir, model))
        (kb_dir / ".openkb").mkdir(parents=True)
        (kb_dir / ".openkb" / "config.yaml").write_text(
            "model: placeholder\nlanguage: en\n", encoding="utf-8"
        )
        (kb_dir / ".openkb" / "hashes.json").write_text("{}\n", encoding="utf-8")
        for directory in ("raw", "wiki/sources", "wiki/summaries", "wiki/concepts"):
            (kb_dir / directory).mkdir(parents=True, exist_ok=True)
        (kb_dir / "wiki" / "AGENTS.md").write_text("# OpenKB instructions\n", encoding="utf-8")
        (kb_dir / "wiki" / "index.md").write_text("# Index\n", encoding="utf-8")

    def __call__(
        self,
        args: Sequence[str],
        cwd: Path,
        env: Mapping[str, str],
        input_text: str | None,
        capture_output: bool,
    ) -> CommandResult:
        self.calls.append((list(args), cwd, dict(env), input_text, capture_output))
        if args[0] == "add":
            source = Path(args[1])
            self.add_attempts[source.name] = self.add_attempts.get(source.name, 0) + 1
            failures_remaining = self.transient_failures.get(source.name, 0)
            if failures_remaining:
                self.transient_failures[source.name] = failures_remaining - 1
                return CommandResult(
                    0,
                    stdout="  [ERROR] Compilation failed: HTTP 429 Too Many Requests\n",
                )
            if source.name in self.permanent_failures:
                return CommandResult(
                    0,
                    stdout="  [ERROR] Compilation failed: invalid model output\n",
                )

            stem = source.stem
            source_output = cwd / "wiki" / "sources" / f"{stem}.md"
            summary_output = cwd / "wiki" / "summaries" / f"{stem}.md"
            source_output.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            summary_output.write_text("# Summary\n", encoding="utf-8")
            registry_path = cwd / ".openkb" / "hashes.json"
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            registry[f"hash-{stem}"] = {
                "name": source.name,
                "doc_name": stem,
                "type": "md",
                "source_path": f"wiki/sources/{stem}.md",
            }
            registry_path.write_text(json.dumps(registry), encoding="utf-8")
            (cwd / "wiki" / "concepts" / "timeline.md").write_text("# Timeline\n", encoding="utf-8")
            return CommandResult(0, stdout=f"  [OK] {source.name} added\n")
        elif args[0] == "remove":
            stem = Path(args[1]).stem
            (cwd / "wiki" / "sources" / f"{stem}.md").unlink(missing_ok=True)
            (cwd / "wiki" / "summaries" / f"{stem}.md").unlink(missing_ok=True)
            (cwd / ".openkb" / "hashes.json").write_text("{}\n", encoding="utf-8")
        elif args[0] == "status":
            return CommandResult(0, stdout="Documents: 2\n")
        elif args[0] == "lint":
            return CommandResult(0, stdout="No issues found.\n")
        elif args[0] == "query":
            return CommandResult(0, stdout="Grounded answer with [[summaries/001]].\n")
        return CommandResult(0)


def _case() -> CaseRecord:
    return CaseRecord(
        case_uuid=PILOT_CASE_UUID,
        documents=(
            CaseDocument(filename="001.txt", text="Initial injury."),
            CaseDocument(filename="002.txt", text="Follow-up treatment."),
        ),
    )


def _builder(
    tmp_path: Path,
    fake: FakeOpenKB,
    *,
    retry_delays: tuple[float, ...] = (),
    sleeper=lambda _delay: None,
) -> OpenKBCaseBuilder:
    return OpenKBCaseBuilder(
        tmp_path,
        NimSettings(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="secret-test-key",
        ),
        command_runner=fake,
        kb_initializer=fake.initialize,
        retry_delays=retry_delays,
        sleeper=sleeper,
    )


def test_build_initializes_configures_adds_each_document_and_validates(
    tmp_path: Path,
):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)

    validation = builder.build_case(_case())

    kb_dir = tmp_path / "wikis" / f"mlcr-{PILOT_CASE_UUID}"
    assert validation.kb_dir == kb_dir
    assert [path.name for path in validation.source_paths] == ["001.md", "002.md"]
    assert all(path.is_file() for path in validation.source_paths)
    assert [path.name for path in validation.summary_paths] == ["001.md", "002.md"]
    assert all(path.is_file() for path in validation.summary_paths)
    assert len(validation.concept_paths) == 1

    config = yaml.safe_load((kb_dir / ".openkb" / "config.yaml").read_text())
    assert config["model"] == OPENKB_MODEL
    assert config["concurrency"] == 1
    assert config["parallel_tool_calls"] is False
    assert config["entity_types"] == OPENKB_ENTITY_TYPES

    agents = (kb_dir / "wiki" / "AGENTS.md").read_text(encoding="utf-8")
    assert WIKI_GUIDANCE_MARKER in agents
    assert "Strict source-only policy" in agents
    assert "only authoritative factual source" in agents
    assert "Do not infer causation from chronology" in agents
    assert "[[summaries/NNN]]" in agents
    assert "medical encyclopedia pages" in agents
    assert "aliases on one entity page" in agents
    assert "Direct source citations" in agents
    assert "[[sources/<document-stem>#^<block-id>]]" in agents
    assert "do not count as evidence citations" in agents
    assert "A bare block ID" in agents

    assert fake.init_calls == [(kb_dir, OPENKB_MODEL)]
    add_calls = [call for call in fake.calls if call[0][0] == "add"]
    assert [Path(call[0][1]).name for call in add_calls] == ["001.md", "002.md"]
    assert all(call[4] is True for call in add_calls)
    for call in fake.calls:
        assert call[2]["LLM_API_KEY"] == "secret-test-key"
        assert call[2]["NVIDIA_NIM_API_BASE"] == builder.settings.base_url
        assert call[2]["OPENKB_KB_ROOT"] == str((tmp_path / "wikis").resolve())


def test_repeated_build_is_init_idempotent_and_guidance_is_not_duplicated(
    tmp_path: Path,
):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)

    builder.build_case(_case())
    builder.build_case(_case())

    assert len(fake.init_calls) == 1
    agents = builder.kb_dir(PILOT_CASE_UUID) / "wiki" / "AGENTS.md"
    assert agents.read_text(encoding="utf-8").count(WIKI_GUIDANCE_MARKER) == 1
    assert len([call for call in fake.calls if call[0][0] == "add"]) == 2


def test_transient_failure_retries_same_document_with_backoff(tmp_path: Path):
    fake = FakeOpenKB(transient_failures={"001.md": 2})
    waits = []
    builder = _builder(
        tmp_path,
        fake,
        retry_delays=(120, 300, 900),
        sleeper=waits.append,
    )

    validation = builder.build_case(_case())

    assert fake.add_attempts == {"001.md": 3, "002.md": 1}
    assert waits == [120, 300]
    assert len(validation.source_paths) == 2


def test_exhausted_transient_retries_stop_before_next_document(tmp_path: Path):
    fake = FakeOpenKB(transient_failures={"001.md": 10})
    waits = []
    builder = _builder(
        tmp_path,
        fake,
        retry_delays=(120, 300, 900),
        sleeper=waits.append,
    )

    with pytest.raises(OpenKBError, match="after 4 attempts"):
        builder.build_case(_case())

    assert fake.add_attempts == {"001.md": 4}
    assert waits == [120, 300, 900]


def test_permanent_failure_is_not_retried(tmp_path: Path):
    fake = FakeOpenKB(permanent_failures={"001.md"})
    waits = []
    builder = _builder(
        tmp_path,
        fake,
        retry_delays=(120, 300, 900),
        sleeper=waits.append,
    )

    with pytest.raises(OpenKBError, match="did not register '001.md'"):
        builder.build_case(_case())

    assert fake.add_attempts == {"001.md": 1}
    assert waits == []


def test_registered_document_with_missing_artifact_fails_integrity_check(
    tmp_path: Path,
):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)
    builder.build_case(_case())
    kb_dir = builder.kb_dir(PILOT_CASE_UUID)
    (kb_dir / "wiki" / "summaries" / "001.md").unlink()

    with pytest.raises(OpenKBError, match="compiled artifact.*missing"):
        builder.build_case(_case())

    assert fake.add_attempts == {"001.md": 1, "002.md": 1}


def test_build_migrates_registered_legacy_aggregate_before_document_add(
    tmp_path: Path,
):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)
    kb_dir = builder.kb_dir(PILOT_CASE_UUID)
    fake.initialize(kb_dir, OPENKB_MODEL)
    legacy_name = f"mlcr-case-{PILOT_CASE_UUID}.md"
    legacy_stem = Path(legacy_name).stem
    (kb_dir / "wiki" / "sources" / legacy_name).write_text("legacy\n", encoding="utf-8")
    (kb_dir / "wiki" / "summaries" / legacy_name).write_text("legacy\n", encoding="utf-8")
    (kb_dir / ".openkb" / "hashes.json").write_text(
        json.dumps(
            {
                "legacy-hash": {
                    "name": legacy_name,
                    "doc_name": legacy_stem,
                    "type": "md",
                }
            }
        ),
        encoding="utf-8",
    )

    builder.build_case(_case())

    command_names = [call[0][0] for call in fake.calls]
    assert command_names.index("remove") < command_names.index("add")
    remove_call = next(call for call in fake.calls if call[0][0] == "remove")
    assert remove_call[0] == ["remove", legacy_name, "--yes"]
    assert not (kb_dir / "wiki" / "sources" / legacy_name).exists()
    assert not (kb_dir / "wiki" / "summaries" / legacy_name).exists()


def test_build_refuses_unregistered_legacy_artifacts(tmp_path: Path):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)
    kb_dir = builder.kb_dir(PILOT_CASE_UUID)
    fake.initialize(kb_dir, OPENKB_MODEL)
    legacy_name = f"mlcr-case-{PILOT_CASE_UUID}.md"
    (kb_dir / "wiki" / "sources" / legacy_name).write_text("legacy\n", encoding="utf-8")

    with pytest.raises(OpenKBError, match="without an OpenKB registry entry"):
        builder.build_case(_case())


def test_query_smoke_is_not_saved(tmp_path: Path):
    fake = FakeOpenKB()
    builder = _builder(tmp_path, fake)
    builder.build_case(_case())

    answer = builder.query_smoke(PILOT_CASE_UUID)

    assert "Grounded answer" in answer
    query_call = next(call for call in fake.calls if call[0][0] == "query")
    assert "--save" not in query_call[0]
