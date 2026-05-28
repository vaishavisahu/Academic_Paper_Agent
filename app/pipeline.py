"""Ingest + digest a PDF and sync display titles to the database."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from pathlib import Path

from app.config import Settings, get_settings
from app.ingest import clear_vectorstore_cache, ingest_paper, is_indexed
from app.metadata import (
    best_display_title,
    extract_bibliographic_metadata,
    looks_like_filename_title,
)
from app.storage import (
    list_chats,
    paper_display_title,
    register_paper,
    rename_chat,
    set_paper_status,
    update_paper_metadata,
)
from app.summarize import has_digest, load_digest, summarize_paper

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, str], None]


def _noop_progress(_pct: int, _msg: str) -> None:
    pass


def paper_is_ready(paper_id: str, settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return is_indexed(paper_id) and has_digest(paper_id, settings)


def process_paper(
    pdf_path: Path | str,
    paper_id: str,
    *,
    source_file: str | None = None,
    project_id: str | None = None,
    force: bool = False,
    settings: Settings | None = None,
    on_progress: ProgressFn | None = None,
) -> str:
    """
    Index and digest one PDF. Updates paper metadata and chat titles.

    Returns the display title for the paper.
    """
    settings = settings or get_settings()
    progress = on_progress or _noop_progress
    pdf_path = Path(pdf_path)
    source_file = source_file or pdf_path.name

    register_paper(
        paper_id,
        source_file=source_file,
        project_id=project_id,
        settings=settings,
    )
    set_paper_status(paper_id, "processing", "pending", settings=settings)

    try:
        progress(5, "Starting…")
        gc.collect()
        clear_vectorstore_cache(paper_id, settings, hard=True)

        already_indexed = is_indexed(paper_id) and not force

        def _ingest_progress(pct: int, msg: str) -> None:
            # Map ingest 0–100 → UI 15–52
            overall = 15 + int(37 * min(max(pct, 0), 100) / 100)
            progress(overall, msg)

        if already_indexed:
            progress(20, "Index found — skipping parse & embed…")
        else:
            progress(15, "Indexing PDF (parsing & embedding)…")

        ingest_paper(
            pdf_path,
            force=force or not is_indexed(paper_id),
            settings=settings,
            on_progress=None if already_indexed else _ingest_progress,
        )
        clear_vectorstore_cache(paper_id, settings, hard=True)
        set_paper_status(paper_id, "ready", "processing", settings=settings)
        progress(55, "Index complete — reading title & authors…")

        meta = extract_bibliographic_metadata(paper_id, settings)
        update_paper_metadata(
            paper_id,
            display_title=meta.title or None,
            authors=meta.authors or None,
            settings=settings,
        )
        progress(65, "Generating digest…")

        summarize_paper(
            paper_id,
            force=force,
            settings=settings,
            bibliographic=meta,
            on_progress=progress,
        )
        set_paper_status(paper_id, "ready", "ready", settings=settings)
        progress(90, "Finalizing…")

        digest_title = ""
        digest_authors: list[str] = []
        if has_digest(paper_id, settings):
            digest = load_digest(paper_id, settings)
            digest_title = digest.title or ""
            digest_authors = digest.authors or []
            if looks_like_filename_title(digest_title, source_file, paper_id):
                digest_title = ""

        title = best_display_title(
            paper_id=paper_id,
            source_file=source_file,
            digest_title=digest_title,
            meta_title=meta.title,
            settings=settings,
        )
        authors = meta.authors or digest_authors
        update_paper_metadata(
            paper_id,
            display_title=title,
            authors=authors or None,
            settings=settings,
        )

        if has_digest(paper_id, settings):
            digest = load_digest(paper_id, settings)
            digest.title = title
            digest.authors = authors
            from app.summarize import digest_json_path

            import json

            digest_json_path(paper_id, settings).write_text(
                json.dumps(digest.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        sync_chat_titles_for_paper(paper_id, settings)
        progress(100, "Done")
        return title
    except Exception:
        set_paper_status(paper_id, "error", "error", settings=settings)
        raise


def sync_chat_titles_for_paper(
    paper_id: str, settings: Settings | None = None
) -> None:
    """Rename standalone chats for this paper to the digest title."""
    settings = settings or get_settings()
    title = paper_display_title(paper_id, settings)
    for chat in list_chats(paper_id=paper_id, standalone_only=True, settings=settings):
        rename_chat(chat.id, title, settings)
