"""Upload, review, and build a combined claim PDF."""

from __future__ import annotations

import warnings
from pathlib import Path

import streamlit as st

from claim2wiki.ai.settings import (
    load_llm_settings,
    load_ocr_settings,
    load_splitter_settings,
)
from claim2wiki.ingestion.models import ClaimWorkspace
from claim2wiki.ingestion.service import (
    analyze_claim,
    build_claim,
    claim_build_is_active,
    load_claim_build_status,
)
from claim2wiki.ingestion.workspace import create_claim_workspace
from claim2wiki.splitter.models import (
    ReviewedDocument,
    SplitConfig,
    SplitResult,
    SplitterError,
)
from claim2wiki.splitter.review import validate_review
from claim2wiki.web.components import project_root
from claim2wiki.wiki.catalog import discover_vaults
from claim2wiki.wiki.models import WikiVault

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"streamlit-pdf-viewer: Streamlit >= 1\.41 has a known regression.*",
        category=UserWarning,
    )
    from streamlit_pdf_viewer import pdf_viewer


def _upload_sidebar(vaults: tuple[WikiVault, ...]) -> None:
    with st.sidebar:
        st.markdown("### Claim2Wiki")
        st.caption("Private claim upload")
        if vaults and st.button("Browse claims", use_container_width=True):
            st.query_params.from_dict({"wiki": vaults[0].name, "page": "index"})
            st.rerun()


def _progress_callback(status, progress_bar, progress_text=None):
    def update(stage: str, current: int, total: int, message: str) -> None:
        progress_bar.progress(current / total if total else 0.0)
        status.update(label=message)
        if progress_text is not None:
            if stage == "materialize":
                text = f"Split PDFs prepared: {current} / {total}"
            elif stage == "preprocess":
                text = f"Documents processed: {current} / {total}"
            elif stage == "synthesis":
                text = "Synthesizing the claim overview…"
            else:
                text = message
            progress_text.caption(text)

    return update


def _review_rows(split: SplitResult) -> list[dict[str, object]]:
    return [
        {
            "start_page": item.start_page,
            "title": item.title,
            "category": item.category,
            "confidence": round(item.confidence, 3),
        }
        for item in split.documents
    ]


def _review_items(
    rows: list[dict[str, object]],
    split: SplitResult,
    config: SplitConfig,
) -> list[ReviewedDocument]:
    review = sorted(
        [
            ReviewedDocument(
                start_page=row.get("start_page"),
                title=row.get("title"),
                category=row.get("category"),
            )
            for row in rows
        ],
        key=lambda item: item.start_page,
    )
    return validate_review(
        review,
        page_count=split.page_count,
        categories=config.category_names,
    )


def _render_build_state(workspace: ClaimWorkspace) -> bool:
    """Render durable build state and return whether this claim is currently leased."""

    active = claim_build_is_active(workspace)
    try:
        build = load_claim_build_status(workspace)
    except SplitterError as exc:
        st.warning(str(exc))
        build = None

    if build is None:
        if active:
            st.info("This claim is building in another session.")
        return active

    if build.state == "building" and active:
        st.info(f"Build in progress: {build.message}")
        st.progress(build.progress)
        st.caption(
            f"Stage: {build.stage} · {build.current} / {build.total} · "
            f"worker {build.hostname}:{build.pid}"
        )
        st.button(
            "Refresh build status",
            key=f"refresh-build::{workspace.claim_slug}",
            use_container_width=True,
        )
    elif build.state == "building":
        st.warning(
            "The previous build stopped before completion. Approve again to resume "
            "from its checkpoints."
        )
    elif build.state == "failed":
        st.error(f"Last build failed: {build.error or build.message}")
        st.caption(f"Last completed stage: {build.stage}")
    else:
        st.success("The private wiki build completed.")
        if build.wiki_name:
            st.page_link(
                "pages/browse.py",
                label="Open built wiki",
                query_params={"wiki": build.wiki_name, "page": "index"},
                icon=":material/menu_book:",
            )
    return active


@st.fragment
def _build_upload_fragment(
    project_root: Path,
    workspace: ClaimWorkspace,
    split: SplitResult,
    reviewed: list[ReviewedDocument] | None,
    config: SplitConfig,
) -> None:
    build_active = _render_build_state(workspace)
    if st.button(
        "Approve and build wiki",
        type="primary",
        disabled=reviewed is None or build_active,
        use_container_width=True,
    ):
        with st.status("Preparing reviewed documents…", expanded=True) as status:
            progress_bar = st.progress(0.0)
            progress_text = st.empty()
            try:
                llm = load_llm_settings(project_root / ".env")
                ocr = load_ocr_settings(project_root / ".env")
                validation = build_claim(
                    workspace,
                    split,
                    reviewed or [],
                    ocr,
                    llm,
                    config=config,
                    progress=_progress_callback(status, progress_bar, progress_text),
                )
            except Exception as exc:
                status.update(label="Claim build failed", state="error")
                st.error(str(exc))
            else:
                status.update(label="Private wiki built", state="complete")
                progress_bar.progress(1.0)
                st.session_state["upload_receipt_wiki"] = validation.kb_dir.name
                for key in ("upload_workspace", "upload_split", "upload_claim_id"):
                    st.session_state.pop(key, None)
                st.rerun()


def _upload_view(project_root: Path, vaults: tuple[WikiVault, ...]) -> None:
    _upload_sidebar(vaults)
    receipt = st.session_state.get("upload_receipt_wiki")
    if isinstance(receipt, str):
        st.title("Private wiki built")
        st.success(f"{receipt} is ready.")
        st.page_link(
            "pages/browse.py",
            label="Open wiki",
            query_params={"wiki": receipt, "page": "index"},
            icon=":material/menu_book:",
        )
        if st.button("Upload another claim"):
            st.session_state.pop("upload_receipt_wiki", None)
            st.rerun()
        return
    st.markdown('<div class="c2w-kicker">New private claim</div>', unsafe_allow_html=True)
    st.title("Upload a combined claim PDF")
    st.markdown(
        "The file is stored under the project’s gitignored runtime directory. "
        "Claim2Wiki detects logical documents first; you approve the boundaries before build."
    )
    claim_id = st.text_input(
        "Claim ID",
        placeholder="CLM-2026-001",
        help="A stable reference used for checkpoints and the private wiki URL.",
    )
    uploaded = st.file_uploader(
        "Combined claim PDF",
        type=["pdf"],
        accept_multiple_files=False,
        max_upload_size=500,
    )
    if st.button("Analyze and split", type="primary", disabled=uploaded is None):
        with st.status("Validating upload…", expanded=True) as status:
            progress_bar = st.progress(0.0)
            try:
                splitter_settings = load_splitter_settings(project_root / ".env")
                workspace = create_claim_workspace(project_root, claim_id, uploaded.getvalue())
                split = analyze_claim(
                    workspace,
                    splitter_settings,
                    progress=_progress_callback(status, progress_bar),
                )
            except Exception as exc:
                status.update(label="Upload analysis failed", state="error")
                st.error(str(exc))
            else:
                st.session_state["upload_workspace"] = workspace
                st.session_state["upload_split"] = split
                st.session_state["upload_claim_id"] = workspace.claim_id
                status.update(label="Document detection complete", state="complete")
                progress_bar.progress(1.0)

    workspace = st.session_state.get("upload_workspace")
    split = st.session_state.get("upload_split")
    if workspace is not None and not isinstance(workspace, ClaimWorkspace):
        try:
            workspace = ClaimWorkspace(**vars(workspace))
        except (TypeError, AttributeError):
            pass
        else:
            st.session_state["upload_workspace"] = workspace
    if not isinstance(workspace, ClaimWorkspace) or not isinstance(split, SplitResult):
        return
    if (
        st.session_state.get("upload_claim_id") != workspace.claim_id
        or claim_id.strip() != workspace.claim_id
    ):
        return

    st.divider()
    st.markdown("## Review detected documents")
    st.caption(
        "Add a row to split at a new start page, delete a row to merge, or edit the title "
        "and category. End pages are derived automatically."
    )
    preview, editor = st.columns([1.1, 1], gap="large")
    with preview:
        pdf_viewer(
            workspace.source_pdf,
            width="100%",
            height=760,
            key=f"upload-review::{split.source_sha256[:12]}",
            render_text=True,
            zoom_level="auto",
            viewer_align="center",
            show_page_separator=True,
        )
    config = SplitConfig()
    with editor:
        rows = st.data_editor(
            _review_rows(split),
            num_rows="dynamic",
            hide_index=True,
            disabled=["confidence"],
            column_config={
                "start_page": st.column_config.NumberColumn(
                    "Start page",
                    min_value=1,
                    max_value=split.page_count,
                    step=1,
                    required=True,
                ),
                "title": st.column_config.TextColumn("Title", required=True),
                "category": st.column_config.SelectboxColumn(
                    "Category",
                    options=list(config.category_names),
                    required=True,
                ),
                "confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
            },
            key=f"split-review::{split.source_sha256[:12]}",
            use_container_width=True,
        )
        try:
            reviewed = _review_items(rows, split, config)
        except (SplitterError, ValueError, TypeError) as exc:
            reviewed = None
            st.error(str(exc))
        if reviewed is not None:
            derived = []
            for index, item in enumerate(reviewed):
                end_page = (
                    reviewed[index + 1].start_page - 1
                    if index + 1 < len(reviewed)
                    else split.page_count
                )
                derived.append(
                    {
                        "Document": item.title,
                        "Pages": f"{item.start_page}-{end_page}",
                        "Category": item.category,
                    }
                )
            st.dataframe(derived, hide_index=True, use_container_width=True)

        _build_upload_fragment(project_root, workspace, split, reviewed, config)


def render_upload_page(project_root: Path) -> None:
    _upload_view(project_root, discover_vaults(project_root))

if __name__ == "__main__":
    render_upload_page(project_root())
