"""Browse generated claim wikis."""

from __future__ import annotations

import html
import warnings
from pathlib import Path

import streamlit as st

from claim2wiki.web.components import project_root, select_vault
from claim2wiki.wiki.catalog import (
    SECTION_SPECS,
    discover_vaults,
    search_vault,
    select_page,
)
from claim2wiki.wiki.markdown import (
    build_page_url,
    internal_link_html,
    metadata_badges,
    render_wiki_markdown,
)
from claim2wiki.wiki.models import WikiPage, WikiVault
from claim2wiki.wiki.notes import read_note, save_note
from claim2wiki.wiki.pdf import pdf_annotations

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"streamlit-pdf-viewer: Streamlit >= 1\.41 has a known regression.*",
        category=UserWarning,
    )
    from streamlit_pdf_viewer import pdf_viewer


def _query_value(key: str) -> str | None:
    value = st.query_params.get(key)
    return str(value) if value is not None else None


def _sync_wiki_selector(route_name: str) -> None:
    if st.session_state.get("route_wiki") != route_name:
        if "route_wiki" in st.session_state:
            st.session_state["wiki_search"] = ""
        st.session_state["wiki_selector"] = route_name
        st.session_state["route_wiki"] = route_name


def _vault_selector(vaults: tuple[WikiVault, ...], selected: WikiVault) -> WikiVault:
    _sync_wiki_selector(selected.name)
    chosen = select_vault(vaults, key="wiki_selector", default=selected.name)
    if chosen != selected:
        st.session_state["wiki_search"] = ""
        st.query_params.from_dict({"wiki": chosen.name, "page": "index"})
        st.session_state["route_wiki"] = chosen.name
        st.rerun()
    return selected


def _page_link(vault: WikiVault, page: WikiPage, *, active: bool = False) -> None:
    if active:
        st.markdown(f"**{html.escape(page.title)}**")
    else:
        st.markdown(
            internal_link_html(page.title, build_page_url(vault.name, page.target)),
            unsafe_allow_html=True,
        )


def _sidebar(
    vaults: tuple[WikiVault, ...],
    selected: WikiVault,
    page: WikiPage | None,
) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="c2w-brand"><span class="c2w-brand-mark">◆</span>'
            "Claim2Wiki</div>",
            unsafe_allow_html=True,
        )
        st.caption("Read and explore your case")
        selected = _vault_selector(vaults, selected)
        st.session_state["active_wiki"] = selected.name
        st.divider()
        query = st.text_input(
            "Search this case",
            placeholder="Search facts, documents, parties…",
            key="wiki_search",
        )
        if query.strip():
            results = search_vault(selected, query)
            st.caption(f"{len(results)} result{'s' if len(results) != 1 else ''}")
            for result in results:
                _page_link(selected, result.page, active=page == result.page)
                st.markdown(
                    f'<div class="c2w-result">{html.escape(result.excerpt)}</div>',
                    unsafe_allow_html=True,
                )
            if not results:
                st.info("No matching pages in this wiki.")

        st.divider()
        for section, label in SECTION_SPECS:
            section_pages = selected.pages_in_section(section)
            if not section_pages:
                continue
            if section == "overview":
                st.markdown("##### Overview")
                _page_link(selected, section_pages[0], active=page == section_pages[0])
                continue
            contains_active = page in section_pages
            with st.expander(label, expanded=contains_active or section in {"concepts"}):
                for candidate in section_pages:
                    _page_link(selected, candidate, active=page == candidate)


def _article_header(vault: WikiVault, page: WikiPage) -> None:
    section_label = dict(SECTION_SPECS)[page.section]
    breadcrumb = " / ".join((vault.label, section_label, page.title))
    st.markdown(
        f'<div class="c2w-breadcrumb">{html.escape(breadcrumb)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="c2w-kicker">{html.escape(section_label)}</div>',
        unsafe_allow_html=True,
    )
    st.title(page.title)
    if page.description and page.section != "articles":
        st.markdown(
            f'<div class="c2w-description">{html.escape(page.description)}</div>',
            unsafe_allow_html=True,
        )
    badges = metadata_badges(page)
    if badges:
        badge_html = "".join(
            f'<span class="c2w-badge"><b>{html.escape(label)}:</b> {html.escape(value)}</span>'
            for label, value in badges
        )
        st.markdown(f'<div class="c2w-badges">{badge_html}</div>', unsafe_allow_html=True)
    else:
        st.write("")


def _pdf_scroll_target(
    annotations: list[dict[str, object]],
) -> tuple[int | None, int | None]:
    if not annotations:
        return None, None
    first = annotations[0]
    if float(first["y"]) < 100:
        if int(first["page"]) == 1:
            return None, None
        return int(first["page"]), None
    return None, 1


def _render_pdf_source(page: WikiPage, active_block: str | None) -> None:
    source = page.pdf_source
    if source is None:
        if page.pdf_warning:
            st.warning(page.pdf_warning)
        return

    st.markdown("## Original PDF")
    annotations = pdf_annotations(source, active_block)
    if source.warning:
        st.warning(source.warning)
    elif active_block and not annotations:
        st.warning(
            "This citation has no PDF coordinates; the original PDF is shown without a highlight."
        )
    scroll_to_page, scroll_to_annotation = _pdf_scroll_target(annotations)
    pdf_viewer(
        source.path,
        width="100%",
        height=900,
        key=f"pdf::{page.target}::{active_block or 'first'}::{source.source_sha256[:12]}",
        annotations=annotations,
        annotation_outline_size=5,
        render_text=True,
        zoom_level="auto",
        viewer_align="center",
        show_page_separator=True,
        scroll_to_page=scroll_to_page,
        scroll_to_annotation=scroll_to_annotation,
        scroll_behavior="instant",
    )


def render_browse_page(project_root: Path) -> None:
    vaults = discover_vaults(project_root)
    if not vaults:
        st.title("Claim2Wiki")
        st.error("No generated wiki vaults were found.")
        st.markdown("Build or import a claim, then return here.")
        st.page_link("pages/upload.py", label="Upload a claim PDF", icon=":material/upload:")
        st.page_link(
            "pages/import_bundle.py",
            label="Import a claim bundle",
            icon=":material/archive:",
        )
        return
    requested_wiki = _query_value("wiki")
    selected = next((vault for vault in vaults if vault.name == requested_wiki), vaults[0])
    page = select_page(selected, _query_value("page"))
    requested_block = _query_value("block")
    _sidebar(vaults, selected, page)
    if page is None:
        st.title("Page not found")
        st.error("This link does not point to an indexed page in the selected wiki.")
        st.markdown(
            internal_link_html("Return to the overview", build_page_url(selected.name, "index")),
            unsafe_allow_html=True,
        )
        return
    _article_header(selected, page)
    _render_pdf_source(page, requested_block)
    article = render_wiki_markdown(selected, page, active_block=requested_block)
    if article:
        st.markdown(article, unsafe_allow_html=True)
    else:
        st.info("This page has no article content.")
    with st.expander("Your notes and corrections"):
        st.caption("Saved with this case and preserved when the wiki is rebuilt. "
                   "Your notes are separate from generated text and source evidence.")
        with st.form(f"note::{selected.name}::{page.target}"):
            note = st.text_area("Notes", value=read_note(selected, page), height=150)
            if st.form_submit_button("Save notes"):
                try:
                    save_note(selected, page, note)
                except (OSError, ValueError) as exc:
                    st.error(f"Notes could not be saved: {exc}")
                else:
                    st.success("Notes saved.")
    st.markdown(
        '<div class="c2w-footer">Follow a citation to check the original source. '
        "Generated articles and your notes are kept separately.</div>",
        unsafe_allow_html=True,
    )

if __name__ == "__main__":
    render_browse_page(project_root())
