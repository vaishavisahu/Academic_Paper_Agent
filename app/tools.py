"""ReAct tools: search_paper and compress_evidence."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingest import get_vectorstore
from app.prompts import COMPRESS_EVIDENCE_SYSTEM
from app.retrieval import SearchResult, search_paper

logger = logging.getLogger(__name__)

@dataclass
class ToolContext:
    """Per-conversation / per-turn state for paper-scoped tools."""

    paper_id: str
    settings: Settings
    project_id: str | None = None
    searches_this_turn: int = 0
    chunk_by_id: dict[str, Document] = field(default_factory=dict)
    last_search: SearchResult | None = None

    def reset_turn(self) -> None:
        self.searches_this_turn = 0
        self.chunk_by_id.clear()
        self.last_search = None


def _format_search_result(result: SearchResult, ctx: ToolContext) -> str:
    ctx.last_search = result
    n_chunks = len(result.documents)
    has_excerpts = n_chunks > 0 and not result.weak
    lines = [
        f"has_excerpts: {str(has_excerpts).lower()}",
        f"chunks_returned: {n_chunks}",
        f"best_score: {result.best_score}",
        f"strategy: {result.strategy}",
        f"query_used: {result.query_used}",
    ]
    if has_excerpts:
        lines.append(
            "IMPORTANT: Excerpts were found — read them and write a substantive answer. "
            "Cite (p. N) from each header. Expand with detail; do not say nothing was found."
        )
    else:
        lines.append(
            "No chunks matched — try another query (e.g. introduction, abstract, rationale, "
            "late-sighted, Prakash). Do not pass section_hint unless you saw that exact heading."
        )
    lines.extend(["", "--- evidence ---"])
    if not result.documents:
        lines.append("(no chunks returned)")
        return "\n".join(lines)

    for scored in result.documents:
        doc = scored.document
        chunk_id = doc.metadata.get("chunk_id") or _resolve_chunk_id(ctx.paper_id, doc)
        ctx.chunk_by_id[chunk_id] = doc
        page = doc.metadata.get("page")
        section = doc.metadata.get("section")
        header = f"[chunk_id: {chunk_id}]"
        if page is not None:
            header += f" (p. {page})"
        if section:
            header += f" — {section}"
        lines.append(f"{header}\n{doc.page_content.strip()}")
        lines.append("")

    return "\n".join(lines).strip()


def _resolve_chunk_id(paper_id: str, doc: Document) -> str:
    """Match document to Chroma id (for indexes ingested before chunk_id metadata)."""
    vs = get_vectorstore(paper_id)
    coll = vs._collection.get(include=["documents", "metadatas"])
    target = re.sub(r"\s+", " ", doc.page_content.strip())
    for chunk_id, text in zip(coll["ids"], coll["documents"]):
        if re.sub(r"\s+", " ", (text or "").strip()) == target:
            return str(chunk_id)
    page = doc.metadata.get("page", "x")
    return f"{paper_id}_unknown_p{page}"


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _compress_with_llm(query: str, excerpts: str, settings: Settings) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.qa_temperature,
        api_key=settings.openai_api_key,
    )
    response = llm.invoke(
        [
            {"role": "system", "content": COMPRESS_EVIDENCE_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {query}\n\nExcerpts:\n{excerpts}",
            },
        ]
    )
    return str(response.content).strip()


def build_tools(ctx: ToolContext) -> list[BaseTool]:
    """Create tool instances bound to a paper and per-turn limits."""

    class SearchInput(BaseModel):
        query: str = Field(description="What to look up in the paper")
        section_hint: str | None = Field(
            default=None,
            description=(
                "Optional: prefer chunks whose section title contains this text. "
                "Leave empty if unsure — wrong hints used to return zero results."
            ),
        )

    class CompressInput(BaseModel):
        query: str = Field(description="The user question being answered")
        chunk_ids: str = Field(
            description="Comma-separated chunk_id values from search_paper output"
        )

    def search_paper_tool(query: str, section_hint: str | None = None) -> str:
        """Search the indexed PDF for relevant passages."""
        if ctx.searches_this_turn >= ctx.settings.max_searches_per_turn:
            return (
                f"Search limit reached ({ctx.settings.max_searches_per_turn} per turn). "
                "Answer from evidence already retrieved in this turn."
            )
        ctx.searches_this_turn += 1
        result = search_paper(
            ctx.paper_id,
            query,
            section_hint=section_hint,
            settings=ctx.settings,
        )
        return _format_search_result(result, ctx)

    def compress_evidence_tool(query: str, chunk_ids: str) -> str:
        """Extract only query-relevant sentences from named chunks."""
        ids = [c.strip() for c in chunk_ids.split(",") if c.strip()]
        if not ids:
            return "No chunk_ids provided."

        blocks: list[str] = []
        for chunk_id in ids:
            doc = ctx.chunk_by_id.get(chunk_id)
            if doc is None:
                coll = get_vectorstore(ctx.paper_id, ctx.settings)._collection.get(
                    ids=[chunk_id], include=["documents", "metadatas"]
                )
                if coll["documents"]:
                    doc = Document(
                        page_content=coll["documents"][0],
                        metadata=coll["metadatas"][0] or {},
                    )
            if doc is None:
                blocks.append(f"[chunk_id: {chunk_id}] (not found)")
                continue
            page = doc.metadata.get("page")
            header = f"[chunk_id: {chunk_id}]"
            if page is not None:
                header += f" (p. {page})"
            blocks.append(f"{header}\n{doc.page_content.strip()}")

        excerpts = "\n\n---\n\n".join(blocks)
        if _estimate_tokens(excerpts) <= ctx.settings.max_evidence_tokens // 2:
            return excerpts
        return _compress_with_llm(query, excerpts, ctx.settings)

    return [
        StructuredTool.from_function(
            func=search_paper_tool,
            name="search_paper",
            description=(
                "Search the indexed PDF for passages. Always call this before answering. "
                "Returns text with (p. N) page tags — use has_excerpts:true results in your reply."
            ),
            args_schema=SearchInput,
        ),
        StructuredTool.from_function(
            func=compress_evidence_tool,
            name="compress_evidence",
            description="Shorten specific chunks to fit the context budget.",
            args_schema=CompressInput,
        ),
    ]
