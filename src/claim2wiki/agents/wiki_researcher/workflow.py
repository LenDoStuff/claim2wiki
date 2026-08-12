"""Bounded source-grounded research over one selected wiki vault."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar, cast

from pydantic import BaseModel, ConfigDict

from claim2wiki.agents.wiki_researcher.models import (
    AnswerDraft,
    ChatMessage,
    EvidenceItem,
    GapReview,
    ReportDraft,
    ResearchAnswer,
    ResearchFinding,
    ResearchLimits,
    ResearchPlan,
    ResearchQuery,
    ResearchReport,
    ResearchStep,
)
from claim2wiki.agents.wiki_researcher.prompts import (
    build_answer_prompt,
    build_extract_prompt,
    build_gap_prompt,
    build_plan_prompt,
    build_report_prompt,
)
from claim2wiki.agents.wiki_researcher.reports import (
    render_answer,
    render_empty_report,
    render_report,
)
from claim2wiki.agents.wiki_researcher.tools import build_research_index, search_index
from claim2wiki.agents.wiki_researcher.validation import (
    unique_queries,
    validate_answer,
    validate_findings,
    validate_report,
)
from claim2wiki.ai.clients import StructuredClient
from claim2wiki.wiki.models import WikiVault

StepCallback = Callable[[ResearchStep], None]
_Parsed = TypeVar("_Parsed", bound=BaseModel)


class FindingSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[ResearchFinding]


@dataclass
class ResearchState:
    plan: ResearchPlan
    steps: list[ResearchStep] = field(default_factory=list)
    evidence_by_ref: dict[str, EvidenceItem] = field(default_factory=dict)
    findings: list[ResearchFinding] = field(default_factory=list)
    gap_review: GapReview | None = None


def _parse(
    client: StructuredClient,
    prompt: tuple[str, str],
    output_type: type[_Parsed],
    label: str,
) -> _Parsed:
    system, user = prompt
    return cast(
        _Parsed,
        client.parse(system=system, user=user, output_type=output_type, label=label),
    )


def _emit(state: ResearchState, step: ResearchStep, callback: StepCallback | None) -> None:
    state.steps.append(step)
    if callback is not None:
        callback(step)


def _merge_evidence(state: ResearchState, items: Sequence, limit: int) -> list:
    added = []
    for item in items:
        if item.source_ref in state.evidence_by_ref:
            continue
        if len(state.evidence_by_ref) >= limit:
            break
        state.evidence_by_ref[item.source_ref] = item
        added.append(item)
    return added


def _run_queries(
    state: ResearchState,
    index,
    queries: Sequence[ResearchQuery],
    limits: ResearchLimits,
    callback: StepCallback | None,
) -> list:
    added = []
    for query in queries:
        evidence, steps = search_index(
            index,
            query.query,
            top_k=limits.results_per_query,
            evidence_limit=limits.evidence_limit,
        )
        for step in steps:
            _emit(state, step, callback)
        added.extend(_merge_evidence(state, evidence, limits.evidence_limit))
        if len(state.evidence_by_ref) >= limits.evidence_limit:
            break
    return added


def _research(
    vault: WikiVault,
    question: str,
    client: StructuredClient,
    *,
    history: Sequence[ChatMessage],
    limits: ResearchLimits,
    on_step: StepCallback | None,
) -> tuple[ResearchState, tuple[ChatMessage, ...]]:
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    recent_history = tuple(history[-limits.history_messages :]) if limits.history_messages else ()
    plan = _parse(
        client,
        build_plan_prompt(vault, question, recent_history, limits),
        ResearchPlan,
        "plan wiki research",
    )
    plan_queries = unique_queries(plan.queries)[: limits.initial_queries]
    if not plan_queries:
        raise ValueError("research plan did not contain a usable query")
    plan = plan.model_copy(update={"queries": plan_queries})
    state = ResearchState(plan=plan)
    _emit(
        state,
        ResearchStep(
            stage="plan",
            message=f"Planned {len(plan_queries)} bounded searches",
        ),
        on_step,
    )

    index = build_research_index(vault)
    initial_evidence = _run_queries(state, index, plan_queries, limits, on_step)
    if initial_evidence:
        _emit(
            state,
            ResearchStep(stage="extract", message="Extracting grounded findings"),
            on_step,
        )
        extracted = _parse(
            client,
            build_extract_prompt(question, plan, initial_evidence),
            FindingSet,
            "extract wiki findings",
        )
        state.findings = validate_findings(
            extracted.findings,
            list(state.evidence_by_ref.values()),
        )

    _emit(
        state,
        ResearchStep(stage="gap_review", message="Reviewing remaining evidence gaps"),
        on_step,
    )
    state.gap_review = _parse(
        client,
        build_gap_prompt(question, plan, state.findings, limits.follow_up_queries),
        GapReview,
        "review wiki research gaps",
    )
    previous = {query.query.casefold() for query in plan_queries}
    follow_ups = [
        query
        for query in unique_queries(state.gap_review.follow_up_queries)
        if query.query.casefold() not in previous
    ][: limits.follow_up_queries]
    if not state.gap_review.complete and follow_ups:
        new_evidence = _run_queries(state, index, follow_ups, limits, on_step)
        if new_evidence:
            _emit(
                state,
                ResearchStep(stage="extract", message="Extracting follow-up findings"),
                on_step,
            )
            additional = _parse(
                client,
                build_extract_prompt(question, plan, new_evidence),
                FindingSet,
                "extract wiki findings",
            ).findings
            state.findings = validate_findings(
                [*state.findings, *additional],
                list(state.evidence_by_ref.values()),
            )
    return state, recent_history


def answer_wiki_question(
    vault: WikiVault,
    question: str,
    client: StructuredClient,
    *,
    history: Sequence[ChatMessage] = (),
    limits: ResearchLimits | None = None,
    on_step: StepCallback | None = None,
) -> ResearchAnswer:
    """Answer one question from validated source blocks in one vault."""

    limits = limits or ResearchLimits()
    state, recent_history = _research(
        vault,
        question,
        client,
        history=history,
        limits=limits,
        on_step=on_step,
    )
    evidence = list(state.evidence_by_ref.values())
    if not state.findings:
        return ResearchAnswer(
            question=question.strip(),
            answer="No validated source evidence was found for this question.",
            source_refs=[],
            findings=[],
            evidence=evidence,
            steps=state.steps,
        )
    _emit(state, ResearchStep(stage="write", message="Writing cited answer"), on_step)
    draft = _parse(
        client,
        build_answer_prompt(question.strip(), recent_history, state.plan, state.findings),
        AnswerDraft,
        "write wiki answer",
    )
    source_refs = validate_answer(draft, state.findings)
    return ResearchAnswer(
        question=question.strip(),
        answer=render_answer(draft),
        source_refs=source_refs,
        findings=state.findings,
        evidence=evidence,
        steps=state.steps,
    )


def create_wiki_report(
    vault: WikiVault,
    question: str,
    client: StructuredClient,
    *,
    history: Sequence[ChatMessage] = (),
    limits: ResearchLimits | None = None,
    on_step: StepCallback | None = None,
) -> ResearchReport:
    """Create a downloadable report from validated source blocks in one vault."""

    limits = limits or ResearchLimits()
    state, recent_history = _research(
        vault,
        question,
        client,
        history=history,
        limits=limits,
        on_step=on_step,
    )
    evidence = list(state.evidence_by_ref.values())
    if not state.findings:
        title = f"Research report: {question.strip()[:100]}"
        return ResearchReport(
            question=question.strip(),
            title=title,
            markdown=render_empty_report(question),
            source_refs=[],
            findings=[],
            evidence=evidence,
            steps=state.steps,
        )
    _emit(state, ResearchStep(stage="write", message="Writing cited report"), on_step)
    draft = _parse(
        client,
        build_report_prompt(question.strip(), recent_history, state.plan, state.findings),
        ReportDraft,
        "write wiki report",
    )
    source_refs = validate_report(draft, state.findings)
    return ResearchReport(
        question=question.strip(),
        title=draft.title,
        markdown=render_report(question, draft, source_refs),
        source_refs=source_refs,
        findings=state.findings,
        evidence=evidence,
        steps=state.steps,
    )
