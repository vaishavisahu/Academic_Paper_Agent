"""Central settings and context/token budgets for the paper agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEXES_DIR = DATA_DIR / "indexes"
DIGESTS_DIR = DATA_DIR / "digests"
UPLOADS_DIR = DATA_DIR / "uploads"


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment with safe defaults."""

    # --- API & models ---
    openai_api_key: str
    chat_model: str
    embedding_model: str

    # Temperature 0 keeps Q&A and digest factual and reproducible.
    qa_temperature: float
    digest_temperature: float

    # --- Context / token budgets (query-time) ---
    max_evidence_tokens: int
    max_chunks_in_answer: int
    max_chat_turns: int

    # --- ReAct agent limits ---
    max_react_iterations: int
    max_searches_per_turn: int

    # --- Retrieval (MMR over Chroma) ---
    retrieval_k: int
    retrieval_fetch_k: int
    retrieval_lambda_mult: float
    retrieval_score_threshold: float

    # --- Ingest (quality-first) / digest ---
    # auto = full Docling → PyPDF only on failure; pypdf = explicit fast path
    ingest_parser: str
    docling_fast: bool  # if true, disables OCR/tables (not recommended)
    digest_max_chunks: int  # 0 = use all indexed chunks for digest
    digest_map_workers: int

    # --- Paths ---
    project_root: Path
    data_dir: Path
    indexes_dir: Path
    digests_dir: Path
    uploads_dir: Path


def get_settings() -> Settings:
    """Build settings from env vars; raises if OPENAI_API_KEY is missing."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    return Settings(
        openai_api_key=api_key,
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        qa_temperature=0.0,
        digest_temperature=0.0,
        max_evidence_tokens=int(os.getenv("MAX_EVIDENCE_TOKENS", "4000")),
        max_chunks_in_answer=int(os.getenv("MAX_CHUNKS_IN_ANSWER", "4")),
        max_chat_turns=int(os.getenv("MAX_CHAT_TURNS", "6")),
        max_react_iterations=int(os.getenv("MAX_REACT_ITERATIONS", "6")),
        max_searches_per_turn=int(os.getenv("MAX_SEARCHES_PER_TURN", "4")),
        retrieval_k=int(os.getenv("RETRIEVAL_K", "4")),
        retrieval_fetch_k=int(os.getenv("RETRIEVAL_FETCH_K", "12")),
        retrieval_lambda_mult=float(os.getenv("RETRIEVAL_LAMBDA_MULT", "0.5")),
        retrieval_score_threshold=float(
            os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.05")
        ),
        ingest_parser=os.getenv("INGEST_PARSER", "auto").strip().lower(),
        docling_fast=os.getenv("DOCLING_FAST", "false").lower()
        in ("1", "true", "yes"),
        digest_max_chunks=int(os.getenv("DIGEST_MAX_CHUNKS", "0")),
        digest_map_workers=int(os.getenv("DIGEST_MAP_WORKERS", "6")),
        project_root=PROJECT_ROOT,
        data_dir=DATA_DIR,
        indexes_dir=INDEXES_DIR,
        digests_dir=DIGESTS_DIR,
        uploads_dir=UPLOADS_DIR,
    )


def ensure_data_dirs() -> None:
    """Create data directories used by ingest, indexes, and digests."""
    for path in (DATA_DIR, INDEXES_DIR, DIGESTS_DIR, UPLOADS_DIR):
        path.mkdir(parents=True, exist_ok=True)
