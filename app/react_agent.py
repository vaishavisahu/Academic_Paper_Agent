"""LangGraph ReAct agent over one paper (search / compress tools)."""

from __future__ import annotations

import logging
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from app.config import Settings, get_settings
from app.ingest import get_vectorstore, is_indexed, make_paper_id
from app.prompts import AGENT_SYSTEM, EXPLAIN_CONCEPT_SYSTEM, QA_SYSTEM
from app.storage import list_papers, paper_display_title
from app.summarize import has_digest, load_digest
from app.tools import ToolContext, build_tools

logger = logging.getLogger(__name__)

Mode = Literal["qa", "explain"]


def _digest_brief(paper_id: str, settings: Settings) -> str:
    """Paper digest for orientation; still cite (p. N) from search_paper for specifics."""
    if not has_digest(paper_id, settings):
        return ""
    digest = load_digest(paper_id, settings)
    lines = [
        "## Paper digest (use to answer; add (p. N) from search_paper for quotes & detail)",
        "",
    ]
    if digest.research_question:
        lines.extend(["**Research question:**", digest.research_question, ""])
    if digest.motivation:
        lines.extend(["**Motivation:**", digest.motivation, ""])
    if digest.abstract:
        lines.append("**Abstract (bullets):**")
        lines.extend(f"- {b}" for b in digest.abstract[:6])
        lines.append("")
    if digest.main_takeaway:
        lines.extend(["**Main takeaway:**", digest.main_takeaway, ""])
    n = len(digest.experiments)
    if n:
        lines.append(f"**Experiments ({n}):**")
        for i, exp in enumerate(digest.experiments, start=1):
            title = (exp.title or f"Experiment {i}").strip()
            refs = (exp.page_refs or "").strip()
            suffix = f" ({refs})" if refs else ""
            lines.append(f"- {title}{suffix}")
        lines.append("")
    lines.append(
        "For motivation, methods, or results: answer from this digest AND search_paper "
        "(queries: introduction, rationale, abstract, Prakash, color cues). "
        "Never claim nothing was found if has_excerpts:true or the digest has the topic."
    )
    return "\n".join(lines)


def _project_context(
    project_id: str | None,
    active_paper_id: str,
    settings: Settings,
) -> str:
    if not project_id:
        return ""
    papers = list_papers(project_id, settings)
    if len(papers) <= 1:
        return ""
    names = [paper_display_title(p.paper_id, settings) for p in papers]
    active = paper_display_title(active_paper_id, settings)
    return (
        "## Project context\n"
        f"Sources in this project: {', '.join(names)}.\n"
        f"search_paper only searches the **active** paper: {active}.\n"
        "If the user asks how multiple papers relate or overlap, answer from the active "
        f"paper's evidence and briefly note that other project sources were not searched."
    )


def _system_prompt(
    paper_id: str,
    settings: Settings,
    mode: Mode = "qa",
    concept: str | None = None,
    project_id: str | None = None,
) -> str:
    if mode == "explain":
        if not concept:
            raise ValueError("explain mode requires concept=...")
        base = EXPLAIN_CONCEPT_SYSTEM.format(concept=concept)
    else:
        base = QA_SYSTEM

    agent_rules = AGENT_SYSTEM.format(
        paper_id=paper_id,
        max_searches=settings.max_searches_per_turn,
        project_context=_project_context(project_id, paper_id, settings),
        digest_brief=_digest_brief(paper_id, settings),
    )
    return f"{base}\n\n{agent_rules}"


def build_react_agent(
    paper_id: str,
    ctx: ToolContext,
    *,
    mode: Mode = "qa",
    concept: str | None = None,
) -> Any:
    """Compiled LangGraph ReAct agent for one paper."""
    settings = ctx.settings
    llm = ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.qa_temperature,
        api_key=settings.openai_api_key,
    )
    tools = build_tools(ctx)
    prompt = _system_prompt(
        paper_id,
        settings,
        mode=mode,
        concept=concept,
        project_id=ctx.project_id,
    )
    return create_react_agent(llm, tools, prompt=prompt)


def _expand_follow_up_message(
    user_message: str, history: list[tuple[str, str]]
) -> str:
    """Give the model thread context for short or referential follow-ups."""
    if not history:
        return user_message

    lower = user_message.lower()
    follow_up = len(lower) < 100 or any(
        phrase in lower
        for phrase in (
            "motivation",
            "more detail",
            "in detail",
            "in detial",
            "last experiment",
            "first experiment",
            "experiment 1",
            "experiment 2",
            "experiment 3",
            "experiment 4",
            "experiment 5",
            "that experiment",
            "those experiment",
            "explain it",
            "go deeper",
            "the last one",
            "the first one",
            "what proved",
            "overall experiment",
            "main finding",
            "elaborate",
        )
    )
    if not follow_up:
        return user_message

    last_assistant = ""
    for role, content in reversed(history):
        if role == "assistant":
            last_assistant = content[:2500]
            break

    return (
        f"{user_message}\n\n"
        "[Follow-up: use the prior exchange to infer which experiment or topic the user "
        "means. Call search_paper for that study. Answer with (p. N) citations. Do not "
        "ask clarifying questions.]\n"
        f"[Prior assistant reply:\n{last_assistant}]"
    )


def _to_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for role, content in history:
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def run_turn(
    paper_id: str,
    user_message: str,
    history: list[tuple[str, str]] | None = None,
    *,
    mode: Mode = "qa",
    concept: str | None = None,
    project_id: str | None = None,
    settings: Settings | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """
    One user turn: returns (assistant_text, updated_history).

    Resets per-turn tool limits (search count) each call.
    """
    settings = settings or get_settings()
    if not is_indexed(paper_id):
        raise FileNotFoundError(
            f"No index for paper_id={paper_id!r}. Run: python -m app.ingest <pdf>"
        )

    ctx = ToolContext(paper_id=paper_id, settings=settings, project_id=project_id)
    ctx.reset_turn()
    # Warm Chroma before parallel tool calls (LangGraph may invoke tools concurrently).
    get_vectorstore(paper_id, settings)
    graph = build_react_agent(paper_id, ctx, mode=mode, concept=concept)

    history = list(history or [])
    effective_message = _expand_follow_up_message(user_message, history)
    messages = _to_messages(history) + [HumanMessage(content=effective_message)]

    config = {"recursion_limit": settings.max_react_iterations * 2 + 4}
    result = graph.invoke({"messages": messages}, config=config)

    out_messages = result["messages"]
    assistant_msg = out_messages[-1]
    answer = (
        assistant_msg.content
        if isinstance(assistant_msg.content, str)
        else str(assistant_msg.content)
    )

    history.append(("user", user_message))
    history.append(("assistant", answer))
    return answer, history


def chat_repl(
    paper_id: str,
    *,
    mode: Mode = "qa",
    concept: str | None = None,
) -> None:
    """Interactive terminal chat."""
    print(f"Paper agent — {paper_id} ({mode}). Type 'quit' to exit.\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit", "q"}:
            break
        answer, history = run_turn(
            paper_id, user, history, mode=mode, concept=concept
        )
        print(f"\nAssistant: {answer}\n")


def main() -> None:
    import argparse
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.WARNING)

    parser = argparse.ArgumentParser(description="Chat with a paper via ReAct agent.")
    parser.add_argument(
        "paper_id",
        nargs="?",
        help="paper_id from ingest (e.g. science_article_2)",
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        type=Path,
        help="Optional PDF path — paper_id is derived from filename",
    )
    parser.add_argument(
        "-q",
        "--question",
        help="Single question (non-interactive)",
    )
    parser.add_argument(
        "--explain",
        metavar="CONCEPT",
        help="Explain-mode: focus on this concept",
    )
    args = parser.parse_args()

    if args.paper_id:
        paper_id = args.paper_id
    elif args.pdf:
        paper_id = make_paper_id(args.pdf)
    else:
        print("Provide paper_id or pdf path.", file=sys.stderr)
        raise SystemExit(1)

    mode: Mode = "explain" if args.explain else "qa"
    concept = args.explain

    if args.question:
        answer, _ = run_turn(
            paper_id, args.question, mode=mode, concept=concept
        )
        print(answer)
        return

    chat_repl(paper_id, mode=mode, concept=concept)


if __name__ == "__main__":
    main()
