"""Small helpers shared by Streamlit page modules."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from claim2wiki.wiki.models import WikiVault


def project_root() -> Path:
    configured = os.environ.get("CLAIM2WIKI_PROJECT_ROOT")
    return Path(configured).resolve() if configured else Path.cwd().resolve()


def select_vault(
    vaults: tuple[WikiVault, ...],
    *,
    key: str,
    default: str | None = None,
) -> WikiVault:
    names = [vault.name for vault in vaults]
    preferred = default or st.session_state.get("active_wiki")
    if st.session_state.get(key) not in names:
        st.session_state[key] = preferred if preferred in names else names[0]
    selected = st.selectbox(
        "Wiki vault",
        names,
        format_func={vault.name: vault.label for vault in vaults}.get,
        key=key,
    )
    return next(vault for vault in vaults if vault.name == selected)
