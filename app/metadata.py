"""Extract paper title and authors from indexed first pages (not the filename)."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings


class BibliographicMeta(BaseModel):
    title: str = Field(description="Exact title as printed on the paper")
    authors: list[str] = Field(default_factory=list)


_EXTRACT_SYSTEM = """\
Extract the official bibliographic metadata from the **beginning** of an academic paper.

Rules:
- **title** must be the full paper title exactly as printed on the first page(s).
- Do NOT use the PDF filename, upload name, or generic labels like "Science Article".
- Do NOT include journal name, volume, or "RESEARCH ARTICLE" banners as the title.
- **authors** in order as listed on the paper (full names if visible).
- If uncertain, use the longest clear title line from the text — not a section heading like "Abstract".
"""


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def looks_like_filename_title(title: str, source_file: str | None, paper_id: str) -> bool:
    """True when the title is probably derived from the upload name, not the paper."""
    t = (title or "").strip()
    if not t:
        return True
    candidates = {_normalize(paper_id), _normalize(t)}
    if source_file:
        stem = Path(source_file).stem
        candidates.add(_normalize(stem))
        candidates.add(_normalize(re.sub(r"\s*\(\d+\)\s*$", "", stem)))
    norm_title = _normalize(t)
    if norm_title in candidates:
        return True
    for c in candidates:
        if c and len(c) > 8 and (norm_title == c or norm_title.startswith(c + " ")):
            return True
    if re.search(r"\(\d+\)\s*$", t) and "_" in (source_file or paper_id):
        return True
    return False


def extract_bibliographic_metadata(
    paper_id: str, settings: Settings | None = None
) -> BibliographicMeta:
    from app.summarize import load_chunks_from_index

    settings = settings or get_settings()
    chunks = load_chunks_from_index(paper_id)[:8]
    excerpts = "\n\n---\n\n".join(
        f"[p. {c.metadata.get('page', '?')}]\n{c.page_content[:1200].strip()}"
        for c in chunks
    )
    llm = ChatOpenAI(
        model=settings.chat_model,
        temperature=0.0,
        api_key=settings.openai_api_key,
    )
    structured = llm.with_structured_output(BibliographicMeta)
    return structured.invoke(
        [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"paper_id hint (NOT the title): {paper_id}\n\n"
                    f"First pages of the PDF:\n\n{excerpts}"
                ),
            },
        ]
    )


def best_display_title(
    *,
    paper_id: str,
    source_file: str | None,
    digest_title: str | None = None,
    meta_title: str | None = None,
    settings: Settings | None = None,
) -> str:
    digest_title = (digest_title or "").strip()
    meta_title = (meta_title or "").strip()
    for candidate in (digest_title, meta_title):
        if candidate and not looks_like_filename_title(candidate, source_file, paper_id):
            return candidate
    if meta_title:
        return meta_title
    if digest_title:
        return digest_title
    if source_file:
        return Path(source_file).stem.replace("_", " ")
    return paper_id.replace("_", " ")
