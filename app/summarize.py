"""Map-reduce structured digest with per-experiment breakdown."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, ensure_data_dirs, get_settings
from app.ingest import get_vectorstore, is_indexed
from app.storage import update_paper_metadata
from app.prompts import (
    DIGEST_MAP_SYSTEM,
    DIGEST_MAP_USER,
    DIGEST_REDUCE_SYSTEM,
    DIGEST_REDUCE_USER,
)

logger = logging.getLogger(__name__)

MAP_BATCH_SIZE = 8
MAX_EXCERPT_CHARS = 12_000

ProgressFn = Callable[[int, str], None]


class ExperimentBlock(BaseModel):
    title: str
    how_it_was_done: str = ""
    results: str = ""
    page_refs: str = ""


class DigestMapOutput(BaseModel):
    title: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    abstract: list[str] = Field(default_factory=list)
    research_question: list[str] = Field(default_factory=list)
    motivation: list[str] = Field(default_factory=list)
    experiments: list[ExperimentBlock] = Field(default_factory=list)
    takeaway: list[str] = Field(default_factory=list)
    discussion: list[str] = Field(default_factory=list)


class PaperDigest(BaseModel):
    paper_id: str
    source_file: str | None = None
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    abstract: list[str] = Field(default_factory=list)
    research_question: str = ""
    motivation: str = ""
    experiments: list[ExperimentBlock] = Field(default_factory=list)
    main_takeaway: str = ""
    discussion: list[str] = Field(default_factory=list)


def digest_json_path(paper_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.digests_dir / f"{paper_id}.json"


def digest_md_path(paper_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.digests_dir / f"{paper_id}.md"


def has_digest(paper_id: str, settings: Settings | None = None) -> bool:
    return digest_json_path(paper_id, settings).exists()


def load_digest(paper_id: str, settings: Settings | None = None) -> PaperDigest:
    path = digest_json_path(paper_id, settings)
    if not path.exists():
        raise FileNotFoundError(
            f"No digest for paper_id={paper_id!r}. Run summarize first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    # Legacy digest (methods/results bullet lists only)
    if "experiments" not in data and "methods" in data:
        return _legacy_to_digest(paper_id, data)
    return PaperDigest.model_validate(data)


def _legacy_to_digest(paper_id: str, data: dict[str, Any]) -> PaperDigest:
    return PaperDigest(
        paper_id=paper_id,
        source_file=data.get("source_file"),
        title=data.get("title", ""),
        authors=data.get("authors", []),
        research_question="*(Regenerate digest for research question section.)*",
        motivation="*(Regenerate digest for motivation section.)*",
        experiments=[
            ExperimentBlock(
                title="Methods (legacy digest)",
                how_it_was_done="\n".join(f"- {b}" for b in data.get("methods", [])),
                results="\n".join(f"- {b}" for b in data.get("results", [])),
            )
        ],
        main_takeaway="\n".join(f"- {b}" for b in data.get("discussion", [])),
        abstract=data.get("abstract", []),
        discussion=data.get("discussion", []),
    )


def load_chunks_from_index(paper_id: str) -> list[Document]:
    if not is_indexed(paper_id):
        raise FileNotFoundError(
            f"No index for paper_id={paper_id!r}. Run ingest first."
        )
    vs = get_vectorstore(paper_id)
    result = vs._collection.get(include=["documents", "metadatas"])
    docs: list[Document] = []
    for text, meta in zip(result["documents"], result["metadatas"]):
        docs.append(Document(page_content=text, metadata=meta or {}))

    def sort_key(doc: Document) -> tuple[int, str]:
        page = doc.metadata.get("page")
        return (int(page) if page is not None else 0, doc.page_content[:40])

    return sorted(docs, key=sort_key)


def _format_excerpt(doc: Document) -> str:
    page = doc.metadata.get("page")
    section = doc.metadata.get("section")
    header = f"[p. {page}]" if page is not None else "[page unknown]"
    if section:
        header += f" ({section})"
    return f"{header}\n{doc.page_content.strip()}"


def select_digest_chunks(
    docs: list[Document], max_chunks: int
) -> list[Document]:
    """Optional digest sampling; max_chunks<=0 uses every indexed chunk."""
    if max_chunks <= 0 or len(docs) <= max_chunks:
        return docs
    head_n = min(12, max(4, max_chunks // 3))
    tail_n = min(6, max(2, max_chunks // 6))
    head = docs[:head_n]
    tail = docs[-tail_n:]
    middle = docs[head_n:-tail_n] if tail_n else docs[head_n:]
    budget = max_chunks - len(head) - len(tail)
    if budget <= 0 or not middle:
        return head + tail
    step = max(1, len(middle) // budget)
    sampled = middle[::step][:budget]
    return head + sampled + tail


def _batch_chunks(docs: list[Document], batch_size: int = MAP_BATCH_SIZE) -> list[list[Document]]:
    batches: list[list[Document]] = []
    current: list[Document] = []
    current_chars = 0
    for doc in docs:
        excerpt_len = len(doc.page_content)
        if current and (
            len(current) >= batch_size
            or current_chars + excerpt_len > MAX_EXCERPT_CHARS
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(doc)
        current_chars += excerpt_len
    if current:
        batches.append(current)
    return batches


def _chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.digest_temperature,
        api_key=settings.openai_api_key,
    )


def _map_batch(batch: list[Document], llm: ChatOpenAI) -> DigestMapOutput:
    excerpts = "\n\n---\n\n".join(_format_excerpt(d) for d in batch)
    structured = llm.with_structured_output(DigestMapOutput)
    return structured.invoke(
        [
            {"role": "system", "content": DIGEST_MAP_SYSTEM},
            {"role": "user", "content": DIGEST_MAP_USER.format(excerpts=excerpts)},
        ]
    )


def _map_batches_parallel(
    batches: list[list[Document]],
    llm: ChatOpenAI,
    *,
    workers: int,
    on_progress: ProgressFn | None = None,
) -> list[DigestMapOutput]:
    if not batches:
        return []
    if len(batches) == 1:
        return [_map_batch(batches[0], llm)]

    workers = max(1, min(workers, len(batches)))
    results: list[DigestMapOutput | None] = [None] * len(batches)
    done = 0

    def _run(i: int, batch: list[Document]) -> tuple[int, DigestMapOutput]:
        return i, _map_batch(batch, llm)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run, i, batch): i for i, batch in enumerate(batches)
        }
        for fut in as_completed(futures):
            i, partial = fut.result()
            results[i] = partial
            done += 1
            if on_progress:
                pct = 65 + int(20 * done / len(batches))
                on_progress(pct, f"Digest: batch {done}/{len(batches)}…")

    return [r for r in results if r is not None]


def _single_pass_digest(
    chunks: list[Document],
    paper_id: str,
    llm: ChatOpenAI,
    *,
    source_file: str | None = None,
) -> PaperDigest:
    excerpts = "\n\n---\n\n".join(_format_excerpt(d) for d in chunks)
    structured = llm.with_structured_output(PaperDigest)
    digest = structured.invoke(
        [
            {"role": "system", "content": DIGEST_REDUCE_SYSTEM},
            {
                "role": "user",
                "content": DIGEST_REDUCE_USER.format(
                    paper_id=paper_id,
                    source_file=source_file or paper_id,
                    partials=(
                        "Single-pass: extract the full digest directly from these excerpts.\n\n"
                        + excerpts
                    ),
                ),
            },
        ]
    )
    return digest


def _reduce_partials(
    paper_id: str,
    partials: list[DigestMapOutput],
    llm: ChatOpenAI,
    *,
    source_file: str | None = None,
) -> PaperDigest:
    blocks = []
    for i, partial in enumerate(partials, start=1):
        blocks.append(f"### Batch {i}\n{partial.model_dump_json(indent=2)}")
    structured = llm.with_structured_output(PaperDigest)
    return structured.invoke(
        [
            {"role": "system", "content": DIGEST_REDUCE_SYSTEM},
            {
                "role": "user",
                "content": DIGEST_REDUCE_USER.format(
                    paper_id=paper_id,
                    source_file=source_file or paper_id,
                    partials="\n\n".join(blocks),
                ),
            },
        ]
    )


def _display_title(digest: PaperDigest) -> str:
    title = (digest.title or "").strip()
    if title:
        return title
    if digest.source_file:
        return Path(digest.source_file).stem.replace("_", " ")
    return digest.paper_id.replace("_", " ")


def render_digest_markdown(digest: PaperDigest) -> str:
    lines: list[str] = []

    lines.append(f"# {_display_title(digest)}")
    lines.append("")
    if digest.authors:
        lines.append(f"*{', '.join(digest.authors)}*")
        lines.append("")

    lines.append("## Abstract")
    lines.append("")
    if digest.abstract:
        lines.extend(f"- {b}" for b in digest.abstract)
    else:
        lines.append("*(not extracted)*")
    lines.append("")

    lines.extend(["## Research question", "", digest.research_question or "*(not extracted)*", ""])
    lines.extend(["## Motivation", "", digest.motivation or "*(not extracted)*", ""])

    lines.append("## Experiments")
    lines.append("")
    if digest.experiments:
        for i, exp in enumerate(digest.experiments, start=1):
            lines.append(f"### {exp.title or f'Experiment {i}'}")
            lines.append("")
            lines.append("**What they did**")
            lines.append("")
            lines.append(exp.how_it_was_done or "*(not extracted)*")
            lines.append("")
            lines.append("**Results**")
            lines.append("")
            lines.append(exp.results or "*(not extracted)*")
            lines.append("")
            if exp.page_refs:
                lines.append(f"*Pages: {exp.page_refs}*")
            lines.append("")
    else:
        lines.append("*(No experiments extracted — regenerate digest.)*")
        lines.append("")

    lines.extend(["## Main takeaway", "", digest.main_takeaway or "*(not extracted)*", ""])

    if digest.discussion:
        lines.extend(["## Discussion", ""])
        lines.extend(f"- {b}" for b in digest.discussion)
        lines.append("")

    lines.append(
        "_Use the Chat tab for follow-up questions with page citations. "
        "Regenerate digest after re-indexing if content looks outdated._"
    )
    return "\n".join(lines)


def summarize_paper(
    paper_id: str,
    *,
    force: bool = False,
    settings: Settings | None = None,
    bibliographic: "BibliographicMeta | None" = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    ensure_data_dirs()

    json_path = digest_json_path(paper_id, settings)
    md_path = digest_md_path(paper_id, settings)

    if has_digest(paper_id, settings) and not force:
        logger.info("Digest exists for %s; skipping (use force=True).", paper_id)
        return {
            "paper_id": paper_id,
            "json_path": str(json_path),
            "md_path": str(md_path),
            "skipped": True,
        }

    all_chunks = load_chunks_from_index(paper_id)
    chunks = select_digest_chunks(all_chunks, settings.digest_max_chunks)
    source_file = chunks[0].metadata.get("source") if chunks else None
    if len(chunks) < len(all_chunks):
        logger.info(
            "Digest sampling: %d / %d chunks", len(chunks), len(all_chunks)
        )

    llm = _chat_model(settings)
    batches = _batch_chunks(chunks)
    src = str(source_file) if source_file else None

    if on_progress:
        on_progress(68, "Generating digest…")

    if len(batches) <= 1:
        logger.info("Single-pass digest over %d chunks", len(chunks))
        merged = _single_pass_digest(chunks, paper_id, llm, source_file=src)
    else:
        logger.info(
            "Map-reduce: %d batches over %d chunks (%d workers)",
            len(batches),
            len(chunks),
            settings.digest_map_workers,
        )
        partials = _map_batches_parallel(
            batches,
            llm,
            workers=settings.digest_map_workers,
            on_progress=on_progress,
        )
        if on_progress:
            on_progress(88, "Digest: merging sections…")
        merged = _reduce_partials(paper_id, partials, llm, source_file=src)

    merged.paper_id = paper_id
    merged.source_file = src or merged.source_file
    merged.experiments = merged.experiments[:8]

    from app.metadata import best_display_title, extract_bibliographic_metadata

    meta = bibliographic
    if meta is None:
        meta = extract_bibliographic_metadata(paper_id, settings)
    merged.title = best_display_title(
        paper_id=paper_id,
        source_file=src,
        digest_title=merged.title or "",
        meta_title=meta.title,
        settings=settings,
    )
    if meta.authors:
        merged.authors = meta.authors

    update_paper_metadata(
        paper_id,
        display_title=merged.title or None,
        authors=merged.authors or None,
        settings=settings,
    )

    json_path.write_text(
        json.dumps(merged.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(render_digest_markdown(merged), encoding="utf-8")

    logger.info("Wrote digest -> %s", json_path)
    return {
        "paper_id": paper_id,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "experiment_count": len(merged.experiments),
        "skipped": False,
    }


def main() -> None:
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Generate structured digest for an indexed paper."
    )
    parser.add_argument("paper_id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        result = summarize_paper(args.paper_id, force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
