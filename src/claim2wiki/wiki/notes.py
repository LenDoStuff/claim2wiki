"""Operator notes kept separately from generated prose and original evidence."""

from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path

from claim2wiki.storage import atomic_write_text
from claim2wiki.wiki.models import WikiPage, WikiVault


@contextmanager
def publication_lock(kb_dir: Path):
    """Serialise note saves with the brief final vault swap, using a lock outside the vault."""
    lock_path = kb_dir.parent / f".{kb_dir.name}-notes.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError(
                "The wiki is being published or a note is being saved. Try again."
            ) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def note_path(vault: WikiVault, page: WikiPage) -> Path:
    identity = page.metadata.get("page_id") or page.metadata.get("document_id")
    if not isinstance(identity, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}", identity
    ):
        identity = "page-" + hashlib.sha256(page.target.encode()).hexdigest()[:16]
    path = vault.root / "notes" / f"{identity}.md"
    if not path.resolve().is_relative_to(vault.root.resolve()):
        raise ValueError("Notes path escapes the selected wiki")
    return path


def read_note(vault: WikiVault, page: WikiPage) -> str:
    path = note_path(vault, page)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def save_note(vault: WikiVault, page: WikiPage, text: str) -> None:
    with publication_lock(vault.root.parent):
        atomic_write_text(note_path(vault, page), text)
