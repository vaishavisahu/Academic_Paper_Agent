"""MMR retrieval with thresholds, query rewrite, and gated multi-query."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI

from app.config import Settings, get_settings
from app.ingest import get_vectorstore, is_indexed
from app.prompts import MULTI_QUERY_SYSTEM, REWRITE_QUERY_SYSTEM

logger = logging.getLogger(__name__)

MAX_MULTI_QUERY_VARIANTS = 2


@dataclass
class ScoredDocument:
    document: Document
    score: float


@dataclass
class SearchResult:
    """Retrieval outcome for one query (used by tools in Lesson 7)."""

    documents: list[ScoredDocument]
    weak: bool
    query_used: str
    strategy: str
    best_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _content_key(doc: Document) -> str:
    page = doc.metadata.get("page", "")
    text = re.sub(r"\s+", " ", doc.page_content.strip().lower())
    return f"{page}|{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def dedupe_documents(docs: list[Document]) -> list[Document]:
    """Drop duplicates by page + content hash (keeps first/highest-ranked)."""
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in docs:
        key = _content_key(doc)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique


def _boost_section_hint(
    scored: list[ScoredDocument], section_hint: str | None
) -> list[ScoredDocument]:
    """Prefer sections matching the hint; never drop all results if none match."""
    if not section_hint or not scored:
        return scored
    hint = section_hint.strip().lower()

    def _matches(s: ScoredDocument) -> bool:
        section = (s.document.metadata.get("section") or "").lower()
        return hint in section

    matching = [s for s in scored if _matches(s)]
    if not matching:
        return scored
    non_matching = [s for s in scored if not _matches(s)]
    return matching + non_matching


def load_retriever(
    paper_id: str, settings: Settings | None = None
) -> VectorStoreRetriever:
    """MMR retriever over the paper's Chroma index."""
    settings = settings or get_settings()
    if not is_indexed(paper_id):
        raise FileNotFoundError(
            f"No index for paper_id={paper_id!r}. Run ingest first."
        )
    vs = get_vectorstore(paper_id, settings)
    return vs.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": settings.retrieval_k,
            "fetch_k": settings.retrieval_fetch_k,
            "lambda_mult": settings.retrieval_lambda_mult,
        },
    )


def _chat(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.qa_temperature,
        api_key=settings.openai_api_key,
    )


def _attach_scores(
    mmr_docs: list[Document], candidates: list[tuple[Document, float]]
) -> list[ScoredDocument]:
    score_by_key = {_content_key(doc): score for doc, score in candidates}
    scored: list[ScoredDocument] = []
    for doc in mmr_docs:
        score = score_by_key.get(_content_key(doc))
        if score is None and candidates:
            score = candidates[0][1]
        scored.append(ScoredDocument(document=doc, score=score or 0.0))
    scored.sort(key=lambda s: s.score, reverse=True)
    return scored


def search(
    paper_id: str,
    query: str,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    section_hint: str | None = None,
    settings: Settings | None = None,
) -> SearchResult:
    """
    MMR search with relevance scores on the candidate pool.

    `weak=True` when there are no hits or the best relevance score is below threshold.
    """
    settings = settings or get_settings()
    if not is_indexed(paper_id):
        raise FileNotFoundError(
            f"No index for paper_id={paper_id!r}. Run ingest first."
        )

    k = k or settings.retrieval_k
    fetch_k = settings.retrieval_fetch_k
    threshold = (
        score_threshold
        if score_threshold is not None
        else settings.retrieval_score_threshold
    )
    vs = get_vectorstore(paper_id, settings)

    candidates = vs.similarity_search_with_relevance_scores(
        query,
        k=fetch_k,
    )

    if not candidates:
        return SearchResult(
            documents=[],
            weak=True,
            query_used=query,
            strategy="mmr",
            best_score=None,
        )

    best_score = candidates[0][1]
    low_confidence = best_score < threshold

    mmr_docs = vs.max_marginal_relevance_search(
        query,
        k=k,
        fetch_k=fetch_k,
        lambda_mult=settings.retrieval_lambda_mult,
    )
    scored = _boost_section_hint(_attach_scores(mmr_docs, candidates), section_hint)
    # `weak` means no usable chunks (not low similarity scores — Chroma often
    # returns relevance in a low numeric range even for good matches).
    weak = len(scored) == 0

    return SearchResult(
        documents=scored,
        weak=weak,
        query_used=query,
        strategy="mmr",
        best_score=best_score,
        extra={"low_confidence": low_confidence and not weak},
    )


def rewrite_query(query: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    llm = _chat(settings)
    rewritten = llm.invoke(
        [
            {"role": "system", "content": REWRITE_QUERY_SYSTEM},
            {"role": "user", "content": query},
        ]
    )
    text = str(rewritten.content).strip().strip('"')
    return text or query


def _generate_multi_queries(
    query: str, n: int, settings: Settings
) -> list[str]:
    llm = _chat(settings)
    response = llm.invoke(
        [
            {"role": "system", "content": MULTI_QUERY_SYSTEM.format(n=n)},
            {"role": "user", "content": query},
        ]
    )
    lines = [ln.strip().strip("-•") for ln in str(response.content).splitlines()]
    queries = [ln for ln in lines if ln]
    return queries[:n]


def search_with_rewrite(
    paper_id: str,
    query: str,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    section_hint: str | None = None,
    settings: Settings | None = None,
) -> SearchResult:
    """One rewrite + second search if the first pass is weak."""
    settings = settings or get_settings()
    first = search(
        paper_id,
        query,
        k=k,
        score_threshold=score_threshold,
        section_hint=section_hint,
        settings=settings,
    )
    if not first.weak and not first.extra.get("low_confidence"):
        return first

    rewritten = rewrite_query(query, settings)
    if rewritten.strip().lower() == query.strip().lower():
        return first

    second = search(
        paper_id,
        rewritten,
        k=k,
        score_threshold=score_threshold,
        section_hint=section_hint,
        settings=settings,
    )
    second.strategy = "rewrite"
    second.extra["original_query"] = query
    if second.weak:
        second.extra["rewrite_attempted"] = rewritten
    return second


def search_with_multiquery(
    paper_id: str,
    query: str,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    section_hint: str | None = None,
    max_queries: int = MAX_MULTI_QUERY_VARIANTS,
    settings: Settings | None = None,
) -> SearchResult:
    """Run up to `max_queries` alternate queries, merge, dedupe, keep top-k by score."""
    settings = settings or get_settings()
    k = k or settings.retrieval_k
    variants = _generate_multi_queries(query, max_queries, settings)
    queries = [query, *variants]

    merged_docs: list[Document] = []
    score_map: dict[str, float] = {}
    best_score: float | None = None

    for q in queries:
        result = search(
            paper_id,
            q,
            k=k,
            score_threshold=0.0,
            section_hint=section_hint,
            settings=settings,
        )
        if result.best_score is not None:
            best_score = (
                result.best_score
                if best_score is None
                else max(best_score, result.best_score)
            )
        for scored in result.documents:
            key = _content_key(scored.document)
            prev = score_map.get(key)
            if prev is None or scored.score > prev:
                score_map[key] = scored.score
            merged_docs.append(scored.document)

    unique = dedupe_documents(merged_docs)
    scored = [
        ScoredDocument(document=doc, score=score_map.get(_content_key(doc), 0.0))
        for doc in unique
    ]
    scored.sort(key=lambda s: s.score, reverse=True)
    scored = scored[:k]
    scored = _boost_section_hint(scored, section_hint)

    threshold = (
        score_threshold
        if score_threshold is not None
        else settings.retrieval_score_threshold
    )
    top = scored[0].score if scored else None
    weak = len(scored) == 0
    low_confidence = not scored or (top is not None and top < threshold)

    return SearchResult(
        documents=scored,
        weak=weak,
        query_used=query,
        strategy="multi_query",
        best_score=top,
        extra={"queries": queries, "low_confidence": low_confidence and not weak},
    )


def search_paper(
    paper_id: str,
    query: str,
    *,
    section_hint: str | None = None,
    settings: Settings | None = None,
) -> SearchResult:
    """
    Default gated retrieval: MMR → rewrite (once) → multi-query (if still weak).
    """
    settings = settings or get_settings()
    result = search_with_rewrite(
        paper_id, query, section_hint=section_hint, settings=settings
    )
    if not result.weak and not result.extra.get("low_confidence"):
        return result

    multi = search_with_multiquery(
        paper_id,
        query,
        section_hint=section_hint,
        settings=settings,
    )
    multi.extra["prior_strategy"] = result.strategy
    return multi


def format_results_for_prompt(result: SearchResult) -> str:
    """Serialize chunks for LLM evidence blocks."""
    blocks: list[str] = []
    for i, scored in enumerate(result.documents, start=1):
        doc = scored.document
        page = doc.metadata.get("page")
        section = doc.metadata.get("section")
        header = f"[{i}]"
        if page is not None:
            header += f" (p. {page})"
        if section:
            header += f" — {section}"
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks)


def main() -> None:
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Test retrieval for an indexed paper.")
    parser.add_argument("paper_id", help="e.g. science_article_2")
    parser.add_argument("query", help="Search query")
    parser.add_argument(
        "--section",
        default=None,
        help="Optional section hint (Methods, Results, ...)",
    )
    parser.add_argument(
        "--strategy",
        choices=["mmr", "rewrite", "gated"],
        default="gated",
        help="Retrieval path to test",
    )
    args = parser.parse_args()

    try:
        if args.strategy == "mmr":
            result = search(args.paper_id, args.query, section_hint=args.section)
        elif args.strategy == "rewrite":
            result = search_with_rewrite(
                args.paper_id, args.query, section_hint=args.section
            )
        else:
            result = search_paper(args.paper_id, args.query, section_hint=args.section)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(
        json.dumps(
            {
                "strategy": result.strategy,
                "weak": result.weak,
                "best_score": result.best_score,
                "query_used": result.query_used,
                "extra": result.extra,
                "hits": len(result.documents),
            },
            indent=2,
        )
    )
    print("\n--- chunks ---\n")
    print(format_results_for_prompt(result))


if __name__ == "__main__":
    main()
