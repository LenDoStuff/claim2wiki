"""Native multipage Streamlit entrypoint."""

from __future__ import annotations

import streamlit as st

from claim2wiki.web.styles import CSS


def main() -> None:
    st.set_page_config(
        page_title="Claim2Wiki",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    page = st.navigation(
        [
            st.Page("pages/browse.py", title="Browse", icon=":material/menu_book:", default=True),
            st.Page(
                "pages/research.py",
                title="Research",
                icon=":material/manage_search:",
                url_path="research",
            ),
            st.Page("pages/upload.py", title="Upload", icon=":material/upload:", url_path="upload"),
            st.Page(
                "pages/import_bundle.py",
                title="Import",
                icon=":material/archive:",
                url_path="import",
            ),
            st.Page(
                "pages/export_bundle.py",
                title="Export",
                icon=":material/download:",
                url_path="export",
            ),
        ],
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
