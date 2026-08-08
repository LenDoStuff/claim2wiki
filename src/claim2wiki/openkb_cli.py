"""Launch the upstream OpenKB CLI with Claim2Wiki's NIM request policy."""

from __future__ import annotations

from claim2wiki.nim_litellm import install_nonthinking_litellm
from claim2wiki.source_citations import install_openkb_source_citations


def main() -> None:
    install_nonthinking_litellm()
    install_openkb_source_citations()

    from openkb.cli import cli

    cli(prog_name="openkb")


if __name__ == "__main__":
    main()
