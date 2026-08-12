from __future__ import annotations

import tomllib
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pymupdf
from streamlit.testing.v1 import AppTest

import claim2wiki.agents as agent_api
import claim2wiki.ai.settings as ai_api
import claim2wiki.ingestion.service as ingestion_api
from claim2wiki.ai import AzureOcrSettings, NimSettings
from claim2wiki.claims.models import PdfRectangle
from claim2wiki.ingestion import ClaimBuildStatus, ClaimWorkspace
from claim2wiki.splitter import SplitConfig, SplitDocument, SplitResult
from claim2wiki.web.pages import browse as browse_page
from claim2wiki.web.pages import upload as upload_page
from claim2wiki.web.styles import CSS
from claim2wiki.wiki.models import PdfSource, WikiPage

APP_PATH = Path(__file__).parents[1] / "src" / "claim2wiki" / "web" / "app.py"
APP_TIMEOUT = 10


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_controls_use_native_streamlit_theme():
    assert "data-testid" not in CSS
    assert "data-baseweb" not in CSS
    assert "!important" not in CSS
    assert ".evidence-anchor" in CSS
    assert ".c2w-badge" in CSS

    config = tomllib.loads(
        (Path(__file__).parents[1] / ".streamlit" / "config.toml").read_text(
            encoding="utf-8"
        )
    )
    assert config["theme"] == {
        "base": "light",
        "primaryColor": "#2563eb",
        "backgroundColor": "#ffffff",
        "secondaryBackgroundColor": "#f3f4f6",
        "textColor": "#111827",
        "linkColor": "#1d4ed8",
        "borderColor": "#d1d5db",
        "showWidgetBorder": True,
        "baseRadius": "0.5rem",
        "buttonRadius": "0.5rem",
    }


def test_build_progress_shows_processed_document_count():
    class Status:
        labels = []

        def update(self, *, label):
            self.labels.append(label)

    class Progress:
        values = []

        def progress(self, value):
            self.values.append(value)

    class Text:
        captions = []

        def caption(self, value):
            self.captions.append(value)

    status, progress, text = Status(), Progress(), Text()
    update = upload_page._progress_callback(status, progress, text)

    update("preprocess", 3, 10, "Processed document 3 of 10")

    assert status.labels == ["Processed document 3 of 10"]
    assert progress.values == [0.3]
    assert text.captions == ["Documents processed: 3 / 10"]


def test_upload_renders_durable_build_states(monkeypatch, tmp_path):
    workspace = ClaimWorkspace(tmp_path, "CLM-STATUS", "clm-status", "a" * 64)
    now = datetime.now(timezone.utc)
    common = {
        "owner_id": "worker",
        "hostname": "test-host",
        "pid": 123,
        "started_at": now,
        "updated_at": now,
    }
    current = [
        ClaimBuildStatus(
            state="building",
            stage="preprocess",
            current=2,
            total=4,
            message="Processing documents",
            **common,
        )
    ]
    events = []

    def recorder(name):
        def record(*args, **kwargs):
            events.append((name, args, kwargs))

        return record

    monkeypatch.setattr(upload_page, "load_claim_build_status", lambda _workspace: current[0])
    monkeypatch.setattr(
        upload_page,
        "claim_build_is_active",
        lambda _workspace: current[0].state == "building",
    )
    for name in ("info", "progress", "caption", "button", "error", "success", "page_link"):
        monkeypatch.setattr(upload_page.st, name, recorder(name))

    assert upload_page._render_build_state(workspace) is True
    current[0] = ClaimBuildStatus(
        state="failed",
        stage="synthesis",
        current=3,
        total=4,
        message="Synthesizing",
        error="model timeout",
        finished_at=now,
        **common,
    )
    assert upload_page._render_build_state(workspace) is False
    current[0] = ClaimBuildStatus(
        state="complete",
        stage="build",
        current=1,
        total=1,
        message="Private wiki built",
        finished_at=now,
        wiki_name="uploaded-claim-clm-status",
        **common,
    )
    assert upload_page._render_build_state(workspace) is False

    assert any(name == "progress" and args == (0.5,) for name, args, _ in events)
    assert any(name == "error" and "model timeout" in args[0] for name, args, _ in events)
    assert any(name == "success" for name, _args, _kwargs in events)
    assert any(name == "page_link" for name, _args, _kwargs in events)


def test_streamlit_app_browses_compact_and_generic_vaults(monkeypatch, tmp_path):
    compact = tmp_path / "wikis" / "claim-v2-demo" / "wiki"
    _write(
        compact / "index.md",
        """---
claim_id: DEMO-1
description: Current claim position.
---
# Demo Claim
See the [[concepts/claim-timeline|timeline]].
""",
    )
    _write(
        compact / "concepts" / "claim-timeline.md",
        "# Claim Timeline\n\nWorkplace injury recorded.\n",
    )
    _write(compact / "summaries" / "001.md", "# Injury Report\n\nInitial injury.\n")
    _write(compact / "sources" / "001.md", "# Source\n\nEvidence.\n^src-one\n")

    generic = tmp_path / "wikis" / "other-demo" / "wiki"
    _write(generic / "index.md", "# Knowledge Base Index\n\n[[entities/medication]]\n")
    _write(generic / "entities" / "medication.md", "# Medication\n\nAn entity.\n")

    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()

    assert list(app.exception) == []
    assert app.selectbox[0].value == "claim-v2-demo"
    assert app.selectbox[0].options == ["Claim DEMO-1", "other-demo"]
    assert [title.value for title in app.title] == ["Demo Claim"]
    assert app.text_input[0].label == "Search this wiki"

    app.text_input[0].set_value("workplace injury").run()
    assert any("Claim Timeline" in markdown.value for markdown in app.markdown)

    app.selectbox[0].select_index(1).run()
    assert list(app.exception) == []
    assert app.selectbox[0].value == "other-demo"
    assert app.text_input[0].value == ""
    assert [title.value for title in app.title] == ["Knowledge Base Index"]

    app.switch_page("pages/export_bundle.py").run()
    assert list(app.exception) == []
    assert app.selectbox[0].label == "Wiki vault"
    assert app.selectbox[0].value == "other-demo"


def test_research_page_answers_and_downloads_reports(monkeypatch, tmp_path):
    wiki = tmp_path / "wikis" / "claim-v2-research" / "wiki"
    _write(
        wiki / "index.md",
        """---
claim_id: CLM-RESEARCH
description: Current position.
---
# Research claim
""",
    )
    _write(
        wiki / "sources" / "001.md",
        """# Source

The claimant reported an injury.
^src-001-s001
""",
    )
    source_ref = "sources/001#^src-001-s001"
    evidence = agent_api.EvidenceItem(
        source_ref=source_ref,
        page_target="sources/001",
        block_id="src-001-s001",
        text="The claimant reported an injury.",
        source_title="Source",
        browse_url=(
            "/?wiki=claim-v2-research&page=sources%2F001&block=src-001-s001#src-001-s001"
        ),
        reached_from=["concepts/claim-timeline via lexical navigation"],
        score=3,
    )
    step = agent_api.ResearchStep(stage="source", message="Opened Source", source_ref=source_ref)
    answer = agent_api.ResearchAnswer(
        question="What happened?",
        answer=f"The claimant reported an injury. [[{source_ref}]]",
        source_refs=[source_ref],
        findings=[],
        evidence=[evidence],
        steps=[step],
    )
    report = agent_api.ResearchReport(
        question="Create a report",
        title="Injury evidence report",
        markdown=f"# Injury evidence report\n\nThe claimant reported an injury. [[{source_ref}]]\n",
        source_refs=[source_ref],
        findings=[],
        evidence=[evidence],
        steps=[step],
    )
    received_history = []

    def fake_answer(vault, question, client, *, history, on_step):
        assert vault.name == "claim-v2-research"
        assert question == "What happened?"
        assert history == ()
        on_step(step)
        return answer

    def fake_report(vault, question, client, *, history, on_step):
        received_history.extend(history)
        on_step(step)
        return report

    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ai_api, "load_llm_settings", lambda *args, **kwargs: NimSettings("x", "y"))
    monkeypatch.setattr(agent_api, "answer_wiki_question", fake_answer)
    monkeypatch.setattr(agent_api, "create_wiki_report", fake_report)

    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()
    app.switch_page("pages/research.py").run()
    assert list(app.exception) == []
    assert app.selectbox[0].value == "claim-v2-research"
    assert app.chat_input[0].placeholder == "Ask a question about this wiki"

    app.chat_input[0].set_value("What happened?").run()
    assert list(app.exception) == []
    assert any("src-001-s001" in markdown.value for markdown in app.markdown)
    assert any("/?wiki=claim-v2-research" in markdown.value for markdown in app.markdown)

    app.radio[0].set_value("Report").run()
    app.chat_input[0].set_value("Create a report").run()
    assert list(app.exception) == []
    assert len(app.download_button) == 1
    assert app.download_button[0].label == "Download Markdown report"
    assert [message.content for message in received_history] == [
        "What happened?",
        answer.answer,
    ]


def test_research_page_isolates_vault_history_and_handles_errors(monkeypatch, tmp_path):
    for name, claim_id in (("claim-v2-one", "ONE"), ("claim-v2-two", "TWO")):
        _write(
            tmp_path / "wikis" / name / "wiki" / "index.md",
            f"---\nclaim_id: {claim_id}\n---\n# Claim {claim_id}\n",
        )
    result = agent_api.ResearchAnswer(
        question="Remember this",
        answer="First-vault answer",
        source_refs=[],
        findings=[],
        evidence=[],
        steps=[],
    )

    def fake_answer(vault, question, client, *, history, on_step):
        if question == "Fail now":
            raise RuntimeError("provider unavailable")
        return result

    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ai_api, "load_llm_settings", lambda *args, **kwargs: NimSettings("x", "y"))
    monkeypatch.setattr(agent_api, "answer_wiki_question", fake_answer)

    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()
    app.switch_page("pages/research.py").run()
    app.chat_input[0].set_value("Remember this").run()
    assert any("First-vault answer" in item.value for item in app.markdown)

    app.selectbox[0].set_value("claim-v2-two").run()
    assert not any("First-vault answer" in item.value for item in app.markdown)
    app.chat_input[0].set_value("Fail now").run()
    assert list(app.exception) == []
    assert app.error[0].value == "provider unavailable"


def test_research_page_has_a_no_vault_empty_state(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))

    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()
    app.switch_page("pages/research.py").run()

    assert list(app.exception) == []
    assert app.info[0].value == "Build or import a wiki before starting research."


def test_pdf_source_viewer_receives_exact_active_annotations(monkeypatch, tmp_path):
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"pdf fixture")
    source = PdfSource(
        path=pdf_path,
        source_sha256="a" * 64,
        page_count=2,
        blocks=MappingProxyType(
            {
                "src-report-s001": (
                    PdfRectangle(page=2, x=72.0, y=90.0, width=180.0, height=12.0),
                    PdfRectangle(page=2, x=72.0, y=104.0, width=75.0, height=12.0),
                )
            }
        ),
    )
    page = WikiPage(
        target="sources/report",
        path=tmp_path / "report.md",
        section="sources",
        title="report.pdf",
        description="",
        metadata=MappingProxyType({}),
        body="Sentence.\n^src-report-s001",
        pdf_source=source,
    )
    calls = []
    monkeypatch.setattr(
        browse_page,
        "pdf_viewer",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    browse_page._render_pdf_source(page, "src-report-s001")

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (pdf_path,)
    assert kwargs["width"] == "100%"
    assert kwargs["height"] == 900
    assert kwargs["annotation_outline_size"] == 5
    assert kwargs["render_text"] is True
    assert kwargs["zoom_level"] == "auto"
    assert kwargs["scroll_to_page"] == 2
    assert kwargs["scroll_to_annotation"] is None
    assert kwargs["scroll_behavior"] == "instant"
    assert len(kwargs["annotations"]) == 2
    assert kwargs["annotations"][0]["page"] == 2


def test_pdf_scroll_target_uses_exact_annotation_away_from_page_top():
    assert browse_page._pdf_scroll_target([]) == (None, None)
    assert browse_page._pdf_scroll_target([{"page": 1, "y": 45.0}]) == (None, None)
    assert browse_page._pdf_scroll_target([{"page": 2, "y": 45.0}]) == (2, None)
    assert browse_page._pdf_scroll_target([{"page": 3, "y": 240.0}]) == (None, 1)


def test_upload_view_is_available_without_an_existing_wiki(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()

    assert list(app.exception) == []
    app.switch_page("pages/upload.py").run()

    assert list(app.exception) == []
    assert [title.value for title in app.title] == ["Upload a combined claim PDF"]
    assert app.text_input[0].label == "Claim ID"
    assert [uploader.label for uploader in app.file_uploader] == ["Combined claim PDF"]


def test_native_navigation_exposes_all_four_workflow_pages(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()

    assert [title.value for title in app.title] == ["Claim2Wiki"]
    pages = (
        ("pages/upload.py", "Upload a combined claim PDF"),
        ("pages/import_bundle.py", "Import a Claim2Wiki bundle"),
        ("pages/export_bundle.py", "Export a Claim2Wiki bundle"),
        ("pages/browse.py", "Claim2Wiki"),
    )
    for path, title in pages:
        app.switch_page(path).run()
        assert list(app.exception) == []
        assert [item.value for item in app.title] == [title]


def test_import_success_stays_on_receipt(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()
    app.session_state["import_receipt_wiki"] = "imported-vault"
    app.switch_page("pages/import_bundle.py").run()

    assert list(app.exception) == []
    assert [title.value for title in app.title] == ["Claim bundle imported"]
    assert "Import another bundle" in [button.label for button in app.button]


def test_browse_supports_direct_dynamic_page_routes(monkeypatch, tmp_path):
    wiki = tmp_path / "wikis" / "claim-v2-routed" / "wiki"
    _write(wiki / "index.md", "# Routed Claim\n")
    _write(wiki / "concepts" / "timeline.md", "# Routed Timeline\n\nDirect route.\n")
    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT)
    app.query_params["wiki"] = "claim-v2-routed"
    app.query_params["page"] = "concepts/timeline"
    app.run()

    assert list(app.exception) == []
    assert [title.value for title in app.title] == ["Routed Timeline"]


def test_review_table_supports_insert_delete_and_metadata_edits(tmp_path):
    split = SplitResult(
        source_pdf=tmp_path / "claim.pdf",
        source_sha256="a" * 64,
        page_count=8,
        model="vision",
        config_sha256="b" * 64,
        manifest_path=tmp_path / "detected.json",
        documents=[
            SplitDocument(
                document_id=1,
                title="Detected first",
                category="other",
                start_page=1,
                end_page=4,
                page_count=4,
                confidence=0.8,
            ),
            SplitDocument(
                document_id=2,
                title="Detected second",
                category="other",
                start_page=5,
                end_page=8,
                page_count=4,
                confidence=0.8,
            ),
        ],
    )
    config = SplitConfig()

    inserted = upload_page._review_items(
        [
            {"start_page": 1, "title": "Edited title", "category": "communications"},
            {"start_page": 5, "title": "Last document", "category": "payments"},
            {"start_page": 3, "title": "Inserted document", "category": "medical"},
        ],
        split,
        config,
    )
    deleted = upload_page._review_items(
        [{"start_page": 1, "title": "Merged claim file", "category": "other"}],
        split,
        config,
    )

    assert [(item.start_page, item.title, item.category) for item in inserted] == [
        (1, "Edited title", "communications"),
        (3, "Inserted document", "medical"),
        (5, "Last document", "payments"),
    ]
    assert [(item.start_page, item.title) for item in deleted] == [(1, "Merged claim file")]


def test_successful_upload_build_stays_on_receipt(monkeypatch, tmp_path):
    source = tmp_path / ".claim2wiki" / "claims" / "clm-redirect" / "source" / "original.pdf"
    source.parent.mkdir(parents=True)
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Combined claim source")
    pdf.save(source)
    pdf.close()
    workspace = ClaimWorkspace(
        project_root=tmp_path,
        claim_id="CLM-REDIRECT",
        claim_slug="clm-redirect",
        source_sha256="a" * 64,
    )
    split = SplitResult(
        source_pdf=source,
        source_sha256="a" * 64,
        page_count=1,
        model="vision",
        config_sha256="b" * 64,
        manifest_path=workspace.split_dir / "detected.json",
        documents=[
            SplitDocument(
                document_id=1,
                title="Detected Document",
                category="other",
                start_page=1,
                end_page=1,
                page_count=1,
                confidence=0.9,
            )
        ],
    )

    build_ocr_settings = []
    ocr_settings = AzureOcrSettings(
        document_intelligence_endpoint="https://documents.example"
    )

    def fake_build(*args, **_kwargs):
        build_ocr_settings.append(args[3])
        wiki_name = "uploaded-claim-clm-redirect"
        _write(
            tmp_path / ".claim2wiki" / "vaults" / wiki_name / "wiki" / "index.md",
            "---\nclaim_id: CLM-REDIRECT\n---\n# Redirected Claim\n",
        )
        return SimpleNamespace(kb_dir=tmp_path / ".claim2wiki" / "vaults" / wiki_name)

    monkeypatch.setenv("CLAIM2WIKI_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ingestion_api, "build_claim", fake_build)
    monkeypatch.setattr(
        ai_api,
        "load_ocr_settings",
        lambda *_: ocr_settings,
    )
    monkeypatch.setattr(
        ai_api,
        "load_llm_settings",
        lambda *_: NimSettings(base_url="https://nim.example/v1", api_key="secret"),
    )
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT).run()
    app.switch_page("pages/upload.py").run()
    app.session_state["upload_workspace"] = workspace
    app.session_state["upload_split"] = split
    app.session_state["upload_claim_id"] = workspace.claim_id
    app.text_input[0].set_value(workspace.claim_id).run()

    approve = next(button for button in app.button if button.label == "Approve and build wiki")
    approve.click().run()

    assert list(app.exception) == []
    assert build_ocr_settings == [ocr_settings]
    assert [title.value for title in app.title] == ["Private wiki built"]
    assert "Upload another claim" in [button.label for button in app.button]
