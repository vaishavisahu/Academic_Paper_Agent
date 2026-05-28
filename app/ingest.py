"""Parse PDFs (Docling-first, PyPDF fallback), chunk, and index into Chroma."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

ProgressFn = Callable[[int, str], None]

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType, MetaExtractor
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, ensure_data_dirs, get_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "paper_chunks"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# Chroma metadata values must be str | int | float | bool.
_CHROMA_ALLOWED = (str, int, float, bool)


def make_paper_id(pdf_path: Path) -> str:
    """Stable id from filename; append short hash if name is generic."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_path.stem).strip("_").lower()
    if not stem or stem in {"paper", "document", "untitled"}:
        digest = hashlib.sha256(str(pdf_path.resolve()).encode()).hexdigest()[:8]
        stem = f"paper_{digest}"
    return stem


def _page_from_dl_meta(dl_meta: dict[str, Any]) -> int | None:
    """First page number found in Docling chunk metadata (1-based)."""
    pages: list[int] = []
    for item in dl_meta.get("doc_items") or []:
        for prov in item.get("prov") or []:
            page_no = prov.get("page_no")
            if isinstance(page_no, int):
                pages.append(page_no)
    return min(pages) if pages else None


def _section_from_dl_meta(dl_meta: dict[str, Any]) -> str | None:
    headings = dl_meta.get("headings")
    if isinstance(headings, list) and headings:
        return " > ".join(str(h) for h in headings if h)
    return None


def chroma_safe_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Drop nested structures so Chroma accepts the metadata."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, _CHROMA_ALLOWED):
            clean[key] = value
        elif isinstance(value, (list, dict)):
            clean[key] = json.dumps(value, ensure_ascii=False)[:500]
        else:
            clean[key] = str(value)[:500]
    return clean


class AcademicMetaExtractor(MetaExtractor):
    """Map Docling chunk meta to source / page / section for citations."""

    def extract_chunk_meta(self, file_path: str, chunk: Any) -> dict[str, Any]:
        base = super().extract_chunk_meta(file_path=file_path, chunk=chunk)
        dl_meta = base.get("dl_meta") or {}
        page = _page_from_dl_meta(dl_meta)
        section = _section_from_dl_meta(dl_meta)
        return {
            "source": str(Path(file_path).name),
            "page": page,
            "section": section,
            "parser": "docling",
        }


def build_docling_converter(*, fast: bool = False) -> Any:
    """Docling converter; default CPU on macOS to avoid MPS float64 issues.

    fast=True skips OCR/tables/formulas — only set DOCLING_FAST=true if you accept
    lower parse quality.
    """
    from docling.datamodel.accelerator_options import AcceleratorDevice
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    device = os.getenv("DOCLING_DEVICE")
    if device is None and sys.platform == "darwin":
        device = AcceleratorDevice.CPU.value

    pipeline_options = PdfPipelineOptions()
    if device:
        pipeline_options.accelerator_options.device = device
    if fast:
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = False
        pipeline_options.do_formula_enrichment = False
        pipeline_options.do_code_enrichment = False
        pipeline_options.do_picture_classification = False
        pipeline_options.do_chart_extraction = False
        pipeline_options.do_picture_description = False

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def load_with_docling(pdf_path: Path, *, fast: bool = False) -> list[Document]:
    loader = DoclingLoader(
        file_path=str(pdf_path.resolve()),
        export_type=ExportType.DOC_CHUNKS,
        meta_extractor=AcademicMetaExtractor(),
        converter=build_docling_converter(fast=fast),
    )
    return list(loader.lazy_load())


def load_with_pypdf(pdf_path: Path) -> list[Document]:
    docs = PyPDFLoader(str(pdf_path.resolve())).load()
    normalized: list[Document] = []
    for doc in docs:
        # PyPDF uses 0-based page index; citations use 1-based (p. N).
        page_idx = doc.metadata.get("page", 0)
        page = int(page_idx) + 1 if page_idx is not None else None
        normalized.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source": pdf_path.name,
                    "page": page,
                    "section": None,
                    "parser": "pypdf",
                },
            )
        )
    return normalized


def split_oversized_chunks(docs: list[Document]) -> list[Document]:
    """Re-split only chunks that exceed CHUNK_SIZE (mainly PyPDF pages)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: list[Document] = []
    for doc in docs:
        if len(doc.page_content) <= CHUNK_SIZE:
            out.append(doc)
            continue
        for piece in splitter.split_documents([doc]):
            piece.metadata = {**doc.metadata, **piece.metadata}
            out.append(piece)
    return out


def load_documents(
    pdf_path: Path, settings: Settings | None = None
) -> tuple[list[Document], str]:
    """Parse PDF with full Docling by default (INGEST_PARSER=auto|docling|pypdf)."""
    settings = settings or get_settings()
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path}")

    mode = settings.ingest_parser
    fast_docling = settings.docling_fast

    if mode == "pypdf":
        docs = load_with_pypdf(pdf_path)
        parser = "pypdf"
    elif mode == "docling":
        docs = load_with_docling(pdf_path, fast=fast_docling)
        parser = "docling"
    else:
        try:
            docs = load_with_docling(pdf_path, fast=fast_docling)
            parser = "docling"
        except Exception as exc:
            logger.warning("Docling failed (%s); falling back to PyPDF.", exc)
            docs = load_with_pypdf(pdf_path)
            parser = "pypdf"

    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    if not docs:
        raise ValueError(f"No text extracted from {pdf_path.name}")

    docs = split_oversized_chunks(docs)
    paper_id = make_paper_id(pdf_path)
    for i, doc in enumerate(docs):
        doc.metadata["paper_id"] = paper_id
        doc.metadata["chunk_id"] = f"{paper_id}_{i}"
        doc.metadata = chroma_safe_metadata(doc.metadata)
    return docs, parser


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    settings = settings or get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        chunk_size=128,
    )


def index_dir_for(paper_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.indexes_dir / paper_id


def is_indexed(paper_id: str, settings: Settings | None = None) -> bool:
    index_dir = index_dir_for(paper_id, settings)
    return (index_dir / "chroma.sqlite3").is_file() and (
        index_dir / "manifest.json"
    ).is_file()


_vectorstore_cache: dict[str, Chroma] = {}
_vectorstore_lock = threading.Lock()


def clear_vectorstore_cache(
    paper_id: str | None = None,
    settings: Settings | None = None,
    *,
    hard: bool = False,
) -> None:
    """Drop cached LangChain Chroma instances for this paper (or all).

    Use hard=True only around ingest when the on-disk index is replaced.
  """
    if paper_id is None:
        _vectorstore_cache.clear()
    else:
        settings = settings or get_settings()
        key = str(index_dir_for(paper_id, settings).resolve())
        _vectorstore_cache.pop(key, None)

    if hard:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        _vectorstore_cache.clear()


def get_vectorstore(
    paper_id: str, settings: Settings | None = None
) -> Chroma:
    """Open an existing Chroma index (used by retrieval in later lessons)."""
    settings = settings or get_settings()
    index_dir = index_dir_for(paper_id, settings)
    if not index_dir.exists():
        raise FileNotFoundError(
            f"No index for paper_id={paper_id!r}. Run ingest first."
        )
    key = str(index_dir.resolve())
    with _vectorstore_lock:
        cached = _vectorstore_cache.get(key)
        if cached is not None:
            return cached
        # LangChain defaults for client_settings — custom Settings caused
        # "different settings" errors when mixed with other opens on same path.
        vs = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(settings),
            persist_directory=str(index_dir),
        )
        _vectorstore_cache[key] = vs
        return vs


def ingest_paper(
    pdf_path: Path | str,
    *,
    force: bool = False,
    settings: Settings | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """
    Parse, chunk, embed, and persist vectors under data/indexes/{paper_id}/.

    Returns a small manifest dict (paper_id, chunk_count, parser, index_dir).
    """
    settings = settings or get_settings()
    ensure_data_dirs()

    pdf_path = Path(pdf_path)
    paper_id = make_paper_id(pdf_path)
    index_dir = index_dir_for(paper_id, settings)

    if is_indexed(paper_id, settings) and not force:
        logger.info("Index already exists for %s; skipping (use force=True).", paper_id)
        return {
            "paper_id": paper_id,
            "chunk_count": None,
            "parser": None,
            "index_dir": str(index_dir),
            "skipped": True,
        }

    clear_vectorstore_cache(paper_id, settings, hard=True)

    def _prog(pct: int, msg: str) -> None:
        if on_progress:
            on_progress(pct, msg)

    _prog(
        10,
        "Parsing PDF with Docling (full quality — often 3–15 min on CPU; first run loads models)…",
    )
    docs, parser = load_documents(pdf_path, settings)
    _prog(40, f"Parsed {len(docs)} chunks ({parser}) — embedding…")

    # Build in a temp folder, then swap — avoids "readonly database" when Streamlit
    # or a prior Chroma client still has the old SQLite file open.
    tmp_dir = index_dir.parent / f".{paper_id}.ingest_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ids = [f"{paper_id}_{i}" for i in range(len(docs))]
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(settings),
        persist_directory=str(tmp_dir),
    )
    embed_batch = 20
    for start in range(0, len(docs), embed_batch):
        end = min(start + embed_batch, len(docs))
        vectorstore.add_documents(
            documents=docs[start:end],
            ids=ids[start:end],
        )
        embedded = end
        pct = 40 + int(55 * embedded / max(len(docs), 1))
        _prog(pct, f"Embedding chunks {embedded}/{len(docs)}…")
    del vectorstore
    _prog(95, "Saving index…")
    clear_vectorstore_cache(hard=True)

    if index_dir.exists():
        shutil.rmtree(index_dir, ignore_errors=True)
    tmp_dir.rename(index_dir)
    clear_vectorstore_cache(paper_id, settings, hard=True)

    manifest = {
        "paper_id": paper_id,
        "source_file": pdf_path.name,
        "chunk_count": len(docs),
        "parser": parser,
        "index_dir": str(index_dir),
        "skipped": False,
    }
    manifest_path = index_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Indexed %s: %d chunks via %s -> %s",
        paper_id,
        len(docs),
        parser,
        index_dir,
    )
    return manifest


def main() -> None:
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Ingest an academic PDF into Chroma.")
    parser.add_argument("pdf", type=Path, help="Path to the PDF file")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the index even if it already exists",
    )
    args = parser.parse_args()

    try:
        manifest = ingest_paper(args.pdf, force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
