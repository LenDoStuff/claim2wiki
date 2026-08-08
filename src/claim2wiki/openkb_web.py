"""Launch the upstream OpenKB Workbench with Claim2Wiki's NIM request policy."""

from __future__ import annotations

from claim2wiki.nim_litellm import install_nonthinking_litellm
from claim2wiki.source_citations import install_openkb_source_citations


def main() -> None:
    install_nonthinking_litellm()
    install_openkb_source_citations()

    from openkb.api import main as openkb_web_main

    openkb_web_main()


if __name__ == "__main__":
    main()
