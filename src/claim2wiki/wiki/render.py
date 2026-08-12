"""Shared helpers for rendering generated Markdown pages."""

from __future__ import annotations

import re
from collections.abc import Mapping

import yaml


def frontmatter(data: Mapping[str, object]) -> str:
    """Render deterministic YAML frontmatter for a generated page."""

    return "---\n" + yaml.safe_dump(
        dict(data), allow_unicode=True, sort_keys=False
    ).strip() + "\n---\n\n"


def clean_inline(text: str) -> str:
    """Collapse whitespace in text embedded in one Markdown line."""

    return re.sub(r"\s+", " ", text).strip()
