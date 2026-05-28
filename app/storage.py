"""SQLite persistence for papers, projects, and chat history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings, ensure_data_dirs, get_settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ProjectRow:
    id: str
    name: str
    created_at: str


@dataclass
class PaperRow:
    paper_id: str
    source_file: str | None
    display_title: str | None
    authors: list[str]
    project_id: str | None
    index_status: str
    digest_status: str
    created_at: str


@dataclass
class ChatRow:
    id: str
    paper_id: str | None
    project_id: str | None
    title: str
    created_at: str
    updated_at: str


def db_path(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.data_dir / "app.db"


def _connect(settings: Settings | None = None) -> sqlite3.Connection:
    ensure_data_dirs()
    path = db_path(settings)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate_schema(conn: sqlite3.Connection) -> None:
    paper_cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)").fetchall()}
    if "index_status" not in paper_cols:
        conn.execute(
            "ALTER TABLE papers ADD COLUMN index_status TEXT NOT NULL DEFAULT 'unknown'"
        )
    if "digest_status" not in paper_cols:
        conn.execute(
            "ALTER TABLE papers ADD COLUMN digest_status TEXT NOT NULL DEFAULT 'unknown'"
        )

    chat_cols = {r[1] for r in conn.execute("PRAGMA table_info(chats)").fetchall()}
    if chat_cols and "paper_id" in chat_cols:
        info = conn.execute("PRAGMA table_info(chats)").fetchall()
        paper_col = next(r for r in info if r[1] == "paper_id")
        if paper_col[3] == 1:  # NOT NULL — rebuild for nullable paper_id
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chats_new (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT REFERENCES papers(paper_id) ON DELETE SET NULL,
                    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO chats_new (id, paper_id, project_id, title, created_at, updated_at)
                SELECT id, paper_id, project_id, title, created_at, updated_at FROM chats;
                DROP TABLE chats;
                ALTER TABLE chats_new RENAME TO chats;
                """
            )

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_one_project_chat
        ON chats(project_id) WHERE project_id IS NOT NULL
        """
    )


def init_db(settings: Settings | None = None) -> None:
    conn = _connect(settings)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                source_file TEXT,
                display_title TEXT,
                authors_json TEXT,
                project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
                index_status TEXT NOT NULL DEFAULT 'unknown',
                digest_status TEXT NOT NULL DEFAULT 'unknown',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                paper_id TEXT REFERENCES papers(paper_id) ON DELETE SET NULL,
                project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chats_paper ON chats(paper_id);
            CREATE INDEX IF NOT EXISTS idx_chats_project ON chats(project_id);
            CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id);
            CREATE INDEX IF NOT EXISTS idx_papers_project ON papers(project_id);
            """
        )
        _migrate_schema(conn)
        conn.commit()
    finally:
        conn.close()


def _authors_to_json(authors: list[str] | None) -> str | None:
    if not authors:
        return None
    return json.dumps([a.strip() for a in authors if a.strip()])


def _authors_from_json(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(x) for x in data if str(x).strip()]
    except json.JSONDecodeError:
        pass
    return []


def set_paper_status(
    paper_id: str,
    index_status: str,
    digest_status: str,
    settings: Settings | None = None,
) -> None:
    init_db(settings)
    conn = _connect(settings)
    try:
        conn.execute(
            """
            UPDATE papers SET index_status = ?, digest_status = ?, updated_at = ?
            WHERE paper_id = ?
            """,
            (index_status, digest_status, _utc_now(), paper_id),
        )
        conn.commit()
    finally:
        conn.close()


def paper_display_title(paper_id: str, settings: Settings | None = None) -> str:
    """Human title from stored metadata, not the PDF filename."""
    from app.metadata import best_display_title, looks_like_filename_title
    from app.summarize import has_digest, load_digest

    paper = get_paper(paper_id, settings)
    source_file = paper.source_file if paper else None
    if paper and paper.display_title:
        t = (paper.display_title or "").strip()
        if t and not looks_like_filename_title(t, source_file, paper_id):
            return t
    digest_title = ""
    if has_digest(paper_id, settings):
        try:
            digest_title = load_digest(paper_id, settings).title or ""
        except FileNotFoundError:
            pass
    return best_display_title(
        paper_id=paper_id,
        source_file=source_file,
        digest_title=digest_title,
        meta_title=(paper.display_title if paper else None),
        settings=settings,
    )


def register_paper(
    paper_id: str,
    *,
    source_file: str | None = None,
    display_title: str | None = None,
    authors: list[str] | None = None,
    project_id: str | None = None,
    index_status: str | None = None,
    digest_status: str | None = None,
    settings: Settings | None = None,
) -> PaperRow:
    init_db(settings)
    now = _utc_now()
    conn = _connect(settings)
    try:
        existing = conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if existing:
            row = _paper_from_row(existing)
            conn.execute(
                """
                UPDATE papers SET
                    source_file = COALESCE(?, source_file),
                    display_title = COALESCE(?, display_title),
                    authors_json = COALESCE(?, authors_json),
                    project_id = ?,
                    index_status = COALESCE(?, index_status),
                    digest_status = COALESCE(?, digest_status),
                    updated_at = ?
                WHERE paper_id = ?
                """,
                (
                    source_file,
                    display_title,
                    _authors_to_json(authors),
                    project_id if project_id is not None else row.project_id,
                    index_status,
                    digest_status,
                    now,
                    paper_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO papers (
                    paper_id, source_file, display_title, authors_json,
                    project_id, index_status, digest_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    source_file,
                    display_title,
                    _authors_to_json(authors),
                    project_id,
                    index_status or "unknown",
                    digest_status or "unknown",
                    now,
                    now,
                ),
            )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        return _paper_from_row(row)
    finally:
        conn.close()


def update_paper_metadata(
    paper_id: str,
    *,
    display_title: str | None = None,
    authors: list[str] | None = None,
    settings: Settings | None = None,
) -> None:
    register_paper(
        paper_id,
        display_title=display_title,
        authors=authors,
        settings=settings,
    )


def get_paper(paper_id: str, settings: Settings | None = None) -> PaperRow | None:
    init_db(settings)
    conn = _connect(settings)
    try:
        row = conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        return _paper_from_row(row) if row else None
    finally:
        conn.close()


def list_papers(
    project_id: str | None = None, settings: Settings | None = None
) -> list[PaperRow]:
    init_db(settings)
    conn = _connect(settings)
    try:
        if project_id:
            rows = conn.execute(
                "SELECT * FROM papers WHERE project_id = ? ORDER BY updated_at DESC",
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY updated_at DESC"
            ).fetchall()
        return [_paper_from_row(r) for r in rows]
    finally:
        conn.close()


def sync_papers_from_indexes(settings: Settings | None = None) -> None:
    """Register paper_ids found on disk that are not yet in the DB."""
    settings = settings or get_settings()
    init_db(settings)
    if not settings.indexes_dir.exists():
        return
    for path in settings.indexes_dir.iterdir():
        if path.is_dir() and (path / "chroma.sqlite3").exists():
            manifest = path / "manifest.json"
            source_file = None
            if manifest.exists():
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                    source_file = data.get("source_file")
                except json.JSONDecodeError:
                    pass
            register_paper(path.name, source_file=source_file, settings=settings)


def create_project(name: str, settings: Settings | None = None) -> ProjectRow:
    init_db(settings)
    pid = _new_id("proj")
    now = _utc_now()
    conn = _connect(settings)
    try:
        conn.execute(
            "INSERT INTO projects (id, name, created_at) VALUES (?, ?, ?)",
            (pid, name.strip(), now),
        )
        conn.commit()
        get_or_create_project_chat(pid, settings=settings)
        return ProjectRow(id=pid, name=name.strip(), created_at=now)
    finally:
        conn.close()


def list_projects(settings: Settings | None = None) -> list[ProjectRow]:
    init_db(settings)
    conn = _connect(settings)
    try:
        rows = conn.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        ).fetchall()
        return [ProjectRow(id=r["id"], name=r["name"], created_at=r["created_at"]) for r in rows]
    finally:
        conn.close()


def create_standalone_chat(
    paper_id: str,
    *,
    title: str | None = None,
    settings: Settings | None = None,
) -> ChatRow:
    """One chat per standalone paper (not inside a project)."""
    init_db(settings)
    register_paper(paper_id, settings=settings)
    existing = list_chats(paper_id=paper_id, standalone_only=True, settings=settings)
    if existing:
        return existing[0]
    cid = _new_id("chat")
    now = _utc_now()
    chat_title = (title or paper_display_title(paper_id, settings)).strip()[:120]
    conn = _connect(settings)
    try:
        conn.execute(
            """
            INSERT INTO chats (id, paper_id, project_id, title, created_at, updated_at)
            VALUES (?, ?, NULL, ?, ?, ?)
            """,
            (cid, paper_id, chat_title, now, now),
        )
        conn.commit()
        return get_chat(cid, settings=settings)
    finally:
        conn.close()


def get_or_create_project_chat(
    project_id: str, settings: Settings | None = None
) -> ChatRow:
    """Exactly one chat thread per project."""
    init_db(settings)
    existing = list_chats(project_id=project_id, settings=settings)
    if existing:
        return existing[0]
    proj = conn_get_project(project_id, settings)
    cid = _new_id("chat")
    now = _utc_now()
    title = proj.name if proj else "Project chat"
    conn = _connect(settings)
    try:
        conn.execute(
            """
            INSERT INTO chats (id, paper_id, project_id, title, created_at, updated_at)
            VALUES (?, NULL, ?, ?, ?, ?)
            """,
            (cid, project_id, title[:120], now, now),
        )
        conn.commit()
        return get_chat(cid, settings=settings)
    finally:
        conn.close()


def conn_get_project(project_id: str, settings: Settings | None = None) -> ProjectRow | None:
    conn = _connect(settings)
    try:
        row = conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        if row is None:
            return None
        return ProjectRow(id=row["id"], name=row["name"], created_at=row["created_at"])
    finally:
        conn.close()


def get_chat(chat_id: str, settings: Settings | None = None) -> ChatRow:
    conn = _connect(settings)
    try:
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown chat_id={chat_id!r}")
        return _chat_from_row(row)
    finally:
        conn.close()


def list_chats(
    *,
    paper_id: str | None = None,
    project_id: str | None = None,
    standalone_only: bool = False,
    settings: Settings | None = None,
) -> list[ChatRow]:
    init_db(settings)
    conn = _connect(settings)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if paper_id:
            clauses.append("paper_id = ?")
            params.append(paper_id)
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if standalone_only:
            clauses.append("project_id IS NULL AND paper_id IS NOT NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM chats {where} ORDER BY updated_at DESC",
            params,
        ).fetchall()
        return [_chat_from_row(r) for r in rows]
    finally:
        conn.close()


def set_chat_project(
    chat_id: str, project_id: str | None, settings: Settings | None = None
) -> None:
    conn = _connect(settings)
    try:
        conn.execute(
            "UPDATE chats SET project_id = ?, updated_at = ? WHERE id = ?",
            (project_id, _utc_now(), chat_id),
        )
        conn.commit()
    finally:
        conn.close()


def rename_chat(chat_id: str, title: str, settings: Settings | None = None) -> None:
    conn = _connect(settings)
    try:
        conn.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
            (title.strip()[:120], _utc_now(), chat_id),
        )
        conn.commit()
    finally:
        conn.close()


def delete_chat(chat_id: str, settings: Settings | None = None) -> None:
    conn = _connect(settings)
    try:
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()
    finally:
        conn.close()


def load_messages(
    chat_id: str, settings: Settings | None = None
) -> list[tuple[str, str]]:
    conn = _connect(settings)
    try:
        rows = conn.execute(
            """
            SELECT role, content FROM messages
            WHERE chat_id = ? ORDER BY id ASC
            """,
            (chat_id,),
        ).fetchall()
        return [(r["role"], r["content"]) for r in rows]
    finally:
        conn.close()


def save_messages(
    chat_id: str,
    history: list[tuple[str, str]],
    settings: Settings | None = None,
) -> None:
    conn = _connect(settings)
    try:
        now = _utc_now()
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        for role, content in history:
            conn.execute(
                """
                INSERT INTO messages (chat_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, role, content, now),
            )
        conn.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ?",
            (now, chat_id),
        )
        conn.commit()
    finally:
        conn.close()


def _paper_from_row(row: sqlite3.Row) -> PaperRow:
    keys = row.keys()
    return PaperRow(
        paper_id=row["paper_id"],
        source_file=row["source_file"],
        display_title=row["display_title"],
        authors=_authors_from_json(row["authors_json"]),
        project_id=row["project_id"],
        index_status=row["index_status"] if "index_status" in keys else "unknown",
        digest_status=row["digest_status"] if "digest_status" in keys else "unknown",
        created_at=row["created_at"],
    )


def reset_all_data(settings: Settings | None = None) -> None:
    """Delete all papers, indexes, digests, chats, and the SQLite database."""
    import shutil

    settings = settings or get_settings()
    ensure_data_dirs()

    db = db_path(settings)
    if db.exists():
        db.unlink()

    for directory in (settings.indexes_dir, settings.digests_dir, settings.uploads_dir):
        if not directory.exists():
            continue
        for child in directory.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    for tmp in settings.indexes_dir.parent.glob(".*.ingest_tmp"):
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)

    from app.ingest import clear_vectorstore_cache

    clear_vectorstore_cache(hard=True)

    init_db(settings)


def _chat_from_row(row: sqlite3.Row) -> ChatRow:
    return ChatRow(
        id=row["id"],
        paper_id=row["paper_id"],
        project_id=row["project_id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
