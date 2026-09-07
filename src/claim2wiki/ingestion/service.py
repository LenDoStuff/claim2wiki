"""Private, resumable orchestration for uploaded claim PDFs."""

from __future__ import annotations

import os
import socket
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Sequence

from claim2wiki.ai.clients import open_document_intelligence_client
from claim2wiki.ai.settings import LlmSettings, OcrSettings, SplitterSettings
from claim2wiki.ingestion.models import ClaimBuildStatus, ClaimWorkspace
from claim2wiki.ingestion.workspace import complete_claim_workspace
from claim2wiki.splitter.detection import split_claim_pdf
from claim2wiki.splitter.models import (
    ProgressCallback,
    ReviewedDocument,
    SplitConfig,
    SplitResult,
    SplitterError,
)
from claim2wiki.splitter.review import (
    materialize_reviewed_split,
)
from claim2wiki.storage import atomic_write_text
from claim2wiki.wiki.builder import WikiBuilder, WikiBuildResult


@dataclass(frozen=True)
class _BuildLease:
    owner_id: str
    hostname: str
    pid: int
    started_at: datetime


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _write_build_status(status: ClaimBuildStatus, workspace: ClaimWorkspace) -> None:
    atomic_write_text(workspace.build_status_path, status.model_dump_json(indent=2) + "\n")


def load_claim_build_status(workspace: ClaimWorkspace) -> ClaimBuildStatus | None:
    """Load durable progress from the latest build attempt."""

    if not workspace.build_status_path.is_file():
        return None
    try:
        return ClaimBuildStatus.model_validate_json(
            workspace.build_status_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise SplitterError(
            f"Claim build status is invalid: {workspace.build_status_path}"
        ) from exc


def _lock_file(stream) -> bool:
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"\0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock_file(stream) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def claim_build_is_active(workspace: ClaimWorkspace) -> bool:
    """Return whether a live process owns this claim's build lease."""

    if not workspace.build_lease_path.is_file():
        return False
    try:
        with workspace.build_lease_path.open("r+b") as stream:
            if not _lock_file(stream):
                return True
            _unlock_file(stream)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def _already_building(workspace: ClaimWorkspace) -> SplitterError:
    try:
        status = load_claim_build_status(workspace)
    except SplitterError:
        status = None
    detail = (
        f": {status.message}"
        if status is not None and status.state == "building"
        else ""
    )
    return SplitterError(f"Claim {workspace.claim_id!r} is already building{detail}")


@contextmanager
def _claim_build_lease(workspace: ClaimWorkspace) -> Iterator[_BuildLease]:
    workspace.root.mkdir(parents=True, exist_ok=True)
    lease = _BuildLease(uuid.uuid4().hex, socket.gethostname(), os.getpid(), _now())
    with workspace.build_lease_path.open("a+b") as stream:
        if not _lock_file(stream):
            raise _already_building(workspace)
        try:
            yield lease
        finally:
            _unlock_file(stream)


def analyze_claim(
    workspace: ClaimWorkspace,
    settings: SplitterSettings,
    *,
    config: SplitConfig | None = None,
    progress: ProgressCallback | None = None,
) -> SplitResult:
    return split_claim_pdf(
        workspace.source_pdf,
        workspace.split_dir,
        settings,
        config=config,
        progress=progress,
    )


def build_claim(
    workspace: ClaimWorkspace,
    split: SplitResult,
    review: Sequence[ReviewedDocument | dict[str, object]],
    ocr_settings: OcrSettings | None,
    llm_settings: LlmSettings,
    *,
    config: SplitConfig | None = None,
    progress: ProgressCallback | None = None,
) -> WikiBuildResult:
    """Materialize the review, OCR as needed, then build one private wiki."""

    with _claim_build_lease(workspace) as lease:
        latest = {
            "stage": "materialize",
            "current": 0,
            "total": len(review),
            "message": "Preparing reviewed documents",
        }

        def report(stage: str, current: int, total: int, message: str) -> None:
            latest.update(stage=stage, current=current, total=total, message=message)
            _write_build_status(
                ClaimBuildStatus(
                    state="building",
                    owner_id=lease.owner_id,
                    hostname=lease.hostname,
                    pid=lease.pid,
                    started_at=lease.started_at,
                    updated_at=_now(),
                    **latest,
                ),
                workspace,
            )
            if progress is not None:
                progress(stage, current, total, message)

        report("materialize", 0, len(review), "Preparing reviewed documents")
        ocr_context = (
            open_document_intelligence_client(ocr_settings)
            if ocr_settings is not None
            else nullcontext(None)
        )
        try:
            with ocr_context as ocr_client:
                reviewed = materialize_reviewed_split(
                    split,
                    review,
                    workspace.split_dir,
                    config=config,
                    ocr_client=ocr_client,
                    progress=report,
                )
            report(
                "preprocess",
                0,
                len(reviewed.documents),
                f"Processing 0 of {len(reviewed.documents)} documents",
            )
            builder = WikiBuilder(
                workspace.project_root,
                llm_settings,
                wikis_root=workspace.private_vaults_root,
                kb_prefix="uploaded-claim",
            )
            validation = builder.build_local(
                reviewed.manifest_path,
                workspace.claim_id,
                progress=report,
            )
            complete_claim_workspace(
                workspace,
                review_manifest=reviewed.manifest_path,
                wiki_name=validation.kb_dir.name,
            )
        except BaseException as exc:
            error = " ".join(str(exc).split())[:1000] or type(exc).__name__
            _write_build_status(
                ClaimBuildStatus(
                    state="failed",
                    owner_id=lease.owner_id,
                    hostname=lease.hostname,
                    pid=lease.pid,
                    started_at=lease.started_at,
                    updated_at=_now(),
                    finished_at=_now(),
                    error=error,
                    **latest,
                ),
                workspace,
            )
            raise
        finished = _now()
        _write_build_status(
            ClaimBuildStatus(
                state="complete",
                owner_id=lease.owner_id,
                hostname=lease.hostname,
                pid=lease.pid,
                stage="build",
                current=1,
                total=1,
                message="Private wiki built",
                started_at=lease.started_at,
                updated_at=finished,
                finished_at=finished,
                wiki_name=validation.kb_dir.name,
            ),
            workspace,
        )
        if progress is not None:
            progress("build", 1, 1, "Private wiki built")
        return validation
