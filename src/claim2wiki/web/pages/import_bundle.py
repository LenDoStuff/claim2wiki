"""Import a portable Claim2Wiki bundle."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from claim2wiki.web.components import project_root


def render_import_page(project_root: Path) -> None:
    receipt = st.session_state.get("import_receipt_wiki")
    if isinstance(receipt, str):
        st.title("Claim bundle imported")
        st.success(f"{receipt} is available in this session.")
        st.page_link(
            "pages/browse.py",
            label="Open wiki",
            query_params={"wiki": receipt, "page": "index"},
            icon=":material/menu_book:",
        )
        if st.button("Import another bundle"):
            st.session_state.pop("import_receipt_wiki", None)
            st.rerun()
        return
    from claim2wiki.bundles.import_ import import_claim_bundle

    st.title("Import a Claim2Wiki bundle")
    st.markdown("Restore a portable claim or standalone wiki into this private session.")
    bundle = st.file_uploader(
        "Claim2Wiki ZIP bundle",
        type=["zip"],
        accept_multiple_files=False,
        key="bundle_import",
        max_upload_size=2048,
    )
    if st.button("Import bundle", type="primary", disabled=bundle is None):
        with st.status("Validating claim bundle…", expanded=True) as status:
            try:
                imported = import_claim_bundle(project_root, bundle)
            except Exception as exc:
                status.update(label="Claim bundle import failed", state="error")
                st.error(str(exc))
            else:
                status.update(label="Claim bundle imported", state="complete")
                st.session_state["import_receipt_wiki"] = imported.wiki_name
                st.rerun()

if __name__ == "__main__":
    render_import_page(project_root())
