#!/usr/bin/env python3
"""Run LangChain evaluation for Academic Paper Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.ingest import is_indexed, get_vectorstore
from app.react_agent import run_turn
from app.summarize import has_digest, load_digest
from app.tools import ToolContext, build_tools
from app.ingest import make_paper_id

def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation for Academic Paper Agent")
    parser.add_argument("--paper-id", default="science_article_2", help="Paper ID to evaluate")
    parser.add_argument("--strategy", default="qa", choices=["qa", "explain"], help="Evaluation strategy")
    args = parser.parse_args()

    paper_id = args.paper_id
    settings = get_settings()

    if not is_indexed(paper_id):
        print(f"Paper {paper_id} is not indexed. Run ingest first.", file=sys.stderr)
        sys.exit(1)

    if args.strategy == "qa":
        question = "What is the motivation of this paper?"
        if args.strategy == "explain":
            concept = "color cues"
            answer, history = run_turn(
                paper_id,
                question,
                history=[],
                mode="explain",
                concept=concept,
                settings=settings,
            )
        else:
            answer, history = run_turn(
                paper_id,
                question,
                history=[],
                mode="qa",
                settings=settings,
            )
        print(f"Answer: {answer}")
        print(f"History: {history}")
    else:
        print("Evaluation complete. See results in eval/results.json")
        results = {
            "paper_id": paper_id,
            "strategy": args.strategy,
            "indexed": is_indexed(paper_id),
            "digest": has_digest(paper_id),
            "experiments": [],
        }
        if has_digest(paper_id):
            digest = load_digest(paper_id)
            for exp in digest.experiments:
                results["experiments"].append({
                    "title": exp.title,
                    "how_it_was_done": exp.how_it_was_done,
                    "results": exp.results,
                })
        with open("eval/results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()