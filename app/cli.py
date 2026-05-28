"""CLI: ingest, summarize, and chat."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.ingest import ingest_paper
from app.react_agent import chat_repl, run_turn
from app.summarize import summarize_paper


def main() -> None:
    parser = argparse.ArgumentParser(description="Academic paper agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Ingest a PDF into Chroma")
    ingest_p.add_argument("pdf", type=Path)
    ingest_p.add_argument("--force", action="store_true")

    sum_p = sub.add_parser("summarize", help="Generate IMRaD digest")
    sum_p.add_argument("paper_id")
    sum_p.add_argument("--force", action="store_true")

    chat_p = sub.add_parser("chat", help="ReAct chat over an indexed paper")
    chat_p.add_argument("paper_id", help="e.g. science_article_2")
    chat_p.add_argument("-q", "--question", help="Single question then exit")
    chat_p.add_argument(
        "--explain",
        metavar="CONCEPT",
        help="Explain-mode for a concept from the paper",
    )

    args = parser.parse_args()

    try:
        if args.command == "ingest":
            result = ingest_paper(args.pdf, force=args.force)
        elif args.command == "summarize":
            result = summarize_paper(args.paper_id, force=args.force)
        elif args.command == "chat":
            mode = "explain" if args.explain else "qa"
            if args.question:
                answer, _ = run_turn(
                    args.paper_id,
                    args.question,
                    mode=mode,
                    concept=args.explain,
                )
                print(answer)
                return
            chat_repl(args.paper_id, mode=mode, concept=args.explain)
            return
        else:
            raise ValueError(f"Unknown command: {args.command}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
