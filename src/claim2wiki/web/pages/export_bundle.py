"""Export a portable Claim2Wiki bundle."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from claim2wiki.web.components import project_root, select_vault
from claim2wiki.wiki.catalog import discover_vaults


def render_export_page(project_root: Path) -> None:
    from claim2wiki.bundles.export import export_claim_bundle

    st.title("Export a Claim2Wiki bundle")
    vaults = discover_vaults(project_root)
    if not vaults:
        st.info("There are no readable wikis to export.")
        return
    selected = select_vault(vaults, key="export_wiki")
    export_key = f"export_bundle::{selected.name}"
    if st.button("Prepare export bundle", type="primary"):
        try:
            st.session_state[export_key] = export_claim_bundle(project_root, selected.name)
        except Exception as exc:
            st.error(str(exc))
    export_path = st.session_state.get(export_key)
    if isinstance(export_path, Path) and export_path.is_file():
        with export_path.open("rb") as bundle:
            st.download_button(
                "Download claim bundle",
                data=bundle,
                file_name=export_path.name,
                mime="application/zip",
                use_container_width=True,
            )

if __name__ == "__main__":
    render_export_page(project_root())
