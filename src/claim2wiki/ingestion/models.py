"""Typed state for one private uploaded-claim workspace."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ClaimWorkspace:
    project_root: Path
    claim_id: str
    claim_slug: str
    source_sha256: str
    review_manifest: str | None = None
    wiki_name: str | None = None
    imported_bundle_sha256: str | None = None

    @property
    def root(self) -> Path:
        return self.project_root / ".claim2wiki" / "claims" / self.claim_slug

    @property
    def state_path(self) -> Path:
        return self.root / "claim.json"

    @property
    def source_pdf(self) -> Path:
        return self.root / "source" / "original.pdf"

    @property
    def split_dir(self) -> Path:
        return self.root / "split"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def build_status_path(self) -> Path:
        return self.root / "build-status.json"

    @property
    def build_lease_path(self) -> Path:
        return self.root / "build.lease"

    @property
    def private_vaults_root(self) -> Path:
        return self.project_root / ".claim2wiki" / "vaults"

    @property
    def review_manifest_path(self) -> Path | None:
        if self.review_manifest is None:
            return None
        path = (self.root / self.review_manifest).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Claim workspace review manifest escapes its root")
        return path


class ClaimBuildStatus(BaseModel):
    """Durable progress from the most recent build attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    state: Literal["building", "failed", "complete"]
    owner_id: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    pid: int = Field(ge=1)
    stage: str = Field(min_length=1)
    current: int = Field(ge=0)
    total: int = Field(ge=0)
    message: str = Field(min_length=1)
    started_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    wiki_name: str | None = None

    @property
    def progress(self) -> float:
        return min(self.current / self.total, 1.0) if self.total else 0.0


__all__ = ["ClaimBuildStatus", "ClaimWorkspace"]
