"""Ask grounded questions and create downloadable reports from one wiki."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

import claim2wiki.agents as agent_api
from claim2wiki.ai.clients import StructuredClient
from claim2wiki.ai.settings import load_llm_settings
from claim2wiki.web.components import project_root, select_vault
from claim2wiki.wiki.catalog import discover_vaults
from claim2wiki.wiki.evidence import resolve_source_ref
from claim2wiki.wiki.markdown import build_browse_url
from claim2wiki.wiki.models import WikiVault

_CITATION_RE = re.compile(r"\[\[(sources/[^\[\]\s#]+#\^[A-Za-z0-9][A-Za-z0-9._:-]*)\]\]")


def _history_key(vault: WikiVault) -> str:
    return f"research_history::{vault.name}"


def _messages(entries: list[dict[str, object]]) -> tuple[agent_api.ChatMessage, ...]:
    messages = []
    for entry in entries:
        question = entry.get("question")
        result = entry.get("result")
        if isinstance(question, str) and isinstance(
            result, (agent_api.ResearchAnswer, agent_api.ResearchReport)
        ):
            content = (
                result.answer
                if isinstance(result, agent_api.ResearchAnswer)
                else result.markdown
            )
            messages.extend(
                (
                    agent_api.ChatMessage(role="user", content=question),
                    agent_api.ChatMessage(role="assistant", content=content),
                )
            )
    return tuple(messages)


def _app_markdown(vault: WikiVault, markdown: str) -> str:
    def citation(match: re.Match[str]) -> str:
        source_ref = match.group(1)
        try:
            block = resolve_source_ref(vault, source_ref)
        except ValueError:
            return f"`{source_ref}`"
        label = f"{block.source_title} · {block.block_id}"
        return f"[{label}]({build_browse_url(vault.name, block.page_target, block.block_id)})"

    return _CITATION_RE.sub(citation, markdown)


def _render_trace(result: agent_api.ResearchAnswer | agent_api.ResearchReport) -> None:
    with st.expander(f"Research path · {len(result.steps)} steps"):
        for step in result.steps:
            suffix = f" — `{step.source_ref}`" if step.source_ref else ""
            st.markdown(f"- **{step.stage.replace('_', ' ').title()}**: {step.message}{suffix}")


def _render_evidence(
    vault: WikiVault,
    result: agent_api.ResearchAnswer | agent_api.ResearchReport,
) -> None:
    with st.expander(f"Validated evidence · {len(result.evidence)} blocks"):
        for item in result.evidence:
            label = f"{item.source_title} · {item.block_id}"
            st.markdown(f"**[{label}]({item.browse_url})**")
            details = []
            if item.pdf_pages:
                details.append("PDF page " + ", ".join(map(str, item.pdf_pages)))
            if item.reached_from:
                details.append("Reached from " + "; ".join(item.reached_from))
            if details:
                st.caption(" · ".join(details))
            st.code(item.text, language=None)
        if not result.evidence:
            st.info("No source blocks matched the bounded searches.")


def _render_result(
    vault: WikiVault,
    result: agent_api.ResearchAnswer | agent_api.ResearchReport,
    *,
    key: str,
) -> None:
    if isinstance(result, agent_api.ResearchAnswer):
        st.markdown(_app_markdown(vault, result.answer))
    else:
        st.markdown(_app_markdown(vault, result.markdown))
        st.download_button(
            "Download Markdown report",
            data=result.markdown,
            file_name=agent_api.report_filename(vault, result.title),
            mime="text/markdown",
            key=f"download::{key}",
            use_container_width=True,
        )
    _render_trace(result)
    _render_evidence(vault, result)


def render_research_page(root: Path) -> None:
    st.markdown('<div class="c2w-kicker">Source-grounded research</div>', unsafe_allow_html=True)
    st.title("Ask the wiki")
    st.markdown(
        "Claim2Wiki searches the selected wiki, follows its citations to exact source blocks, "
        "and writes only from validated evidence."
    )
    vaults = discover_vaults(root)
    if not vaults:
        st.info("Build or import a wiki before starting research.")
        return

    selected = select_vault(vaults, key="research_wiki")
    mode = st.radio("Output", ("Answer", "Report"), horizontal=True, key="research_mode")
    history_key = _history_key(selected)
    entries = st.session_state.setdefault(history_key, [])
    if st.button("Clear conversation", disabled=not entries):
        st.session_state[history_key] = []
        st.rerun()

    for index, entry in enumerate(entries):
        question, result = entry.get("question"), entry.get("result")
        if not isinstance(question, str) or not isinstance(
            result, (agent_api.ResearchAnswer, agent_api.ResearchReport)
        ):
            continue
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            _render_result(selected, result, key=f"{selected.name}::{index}")

    question = st.chat_input("Ask a question about this wiki")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Planning source-grounded research…", expanded=True) as status:
            def update(step: agent_api.ResearchStep) -> None:
                status.update(label=step.message)
                status.write(step.message)

            try:
                settings = load_llm_settings(root / ".env")
                client = StructuredClient(settings)
                history = _messages(entries)
                if mode == "Report":
                    result = agent_api.create_wiki_report(
                        selected,
                        question,
                        client,
                        history=history,
                        on_step=update,
                    )
                else:
                    result = agent_api.answer_wiki_question(
                        selected,
                        question,
                        client,
                        history=history,
                        on_step=update,
                    )
            except Exception as exc:
                status.update(label="Research failed", state="error")
                st.error(str(exc))
                return
            status.update(label="Research complete", state="complete", expanded=False)
        entries.append({"question": question, "result": result})
        st.session_state[history_key] = entries
        _render_result(selected, result, key=f"{selected.name}::{len(entries) - 1}")


if __name__ == "__main__":
    render_research_page(project_root())
