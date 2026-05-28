"""Streamlit UI: ChatGPT-style projects, auto index/digest, persistent chats."""

from __future__ import annotations

import html
import logging
from pathlib import Path

import streamlit as st

from app.config import ensure_data_dirs, get_settings
from app.ingest import is_indexed, make_paper_id
from app.pipeline import paper_is_ready, process_paper, sync_chat_titles_for_paper
from app.react_agent import run_turn
from app.storage import (
    create_project,
    create_standalone_chat,
    delete_chat,
    get_or_create_project_chat,
    get_paper,
    init_db,
    list_chats,
    list_papers,
    list_projects,
    load_messages,
    paper_display_title,
    register_paper,
    reset_all_data,
    save_messages,
    sync_papers_from_indexes,
)
from app.summarize import has_digest, load_digest, render_digest_markdown

logging.basicConfig(level=logging.WARNING)


def _inject_layout_css() -> None:
    st.markdown(
        """
        <style>
        section.main > div.block-container {
            padding-bottom: 6rem;
            max-width: 56rem;
        }
        [data-testid="stChatInput"] {
            position: fixed !important;
            bottom: 0.75rem;
            left: calc(21rem + 1rem);
            right: 1.5rem;
            z-index: 999;
            background: var(--background-color);
        }
        @media (max-width: 768px) {
            [data-testid="stChatInput"] {
                left: 1rem;
            }
        }
        [data-testid="stStatusWidget"] { display: none !important; }
        .digest-panel h1, .digest-panel h2, .digest-panel h3,
        .digest-panel h4, .digest-panel strong, .digest-panel b {
            font-weight: 400 !important;
        }
        .digest-panel h1 { font-size: 1.35rem; margin-bottom: 0.25rem; }
        .digest-panel h2 { font-size: 1.1rem; margin-top: 1.25rem; }
        .digest-title {
            font-size: 1.35rem;
            font-weight: 400;
            margin: 0 0 0.35rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Academic Paper Agent",
    page_icon="📄",
    layout="wide",
)

ensure_data_dirs()
settings = get_settings()
init_db(settings)
if not st.session_state.get("_startup_synced"):
    sync_papers_from_indexes(settings)
    for _chat in list_chats(standalone_only=True, settings=settings):
        if not _chat.paper_id:
            continue
        try:
            if has_digest(_chat.paper_id, settings):
                sync_chat_titles_for_paper(_chat.paper_id, settings)
        except Exception:
            logging.exception("Could not sync title for %s", _chat.paper_id)
    st.session_state._startup_synced = True


def _init_state() -> None:
    defaults = {
        "view": "home",  # home | standalone | project
        "active_chat_id": None,
        "active_project_id": None,
        "active_source_paper_id": None,
        "paper_id": None,
        "chat_history": [],
        "digest_md": None,
        "_history_chat_id": None,
        "show_new_project": False,
        "awaiting_standalone_upload": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _select_standalone_chat(chat_id: str) -> None:
    from app.storage import get_chat

    chat = get_chat(chat_id, settings)
    st.session_state.view = "standalone"
    st.session_state.active_project_id = None
    st.session_state.active_chat_id = chat_id
    st.session_state.paper_id = chat.paper_id
    st.session_state.active_source_paper_id = chat.paper_id
    st.session_state.chat_history = load_messages(chat_id, settings)
    st.session_state._history_chat_id = chat_id
    st.session_state.digest_md = None
    st.session_state.awaiting_standalone_upload = False


def _open_project(project_id: str) -> None:
    chat = get_or_create_project_chat(project_id, settings)
    papers = list_papers(project_id, settings)
    st.session_state.view = "project"
    st.session_state.active_project_id = project_id
    st.session_state.active_chat_id = chat.id
    st.session_state.paper_id = papers[0].paper_id if papers else None
    st.session_state.active_source_paper_id = st.session_state.paper_id
    st.session_state.chat_history = load_messages(chat.id, settings)
    st.session_state._history_chat_id = chat.id
    st.session_state.digest_md = None
    st.session_state.awaiting_standalone_upload = False


def _render_digest_body(paper_id: str) -> None:
    if not has_digest(paper_id):
        st.info("Please wait — indexing and digesting this source…")
        return
    from app.summarize import _display_title

    digest = load_digest(paper_id)
    title = _display_title(digest)
    text = render_digest_markdown(digest)
    lines = text.split("\n")
    body_start = 0
    if lines and lines[0].startswith("# "):
        body_start = 2
        if len(lines) > 2 and lines[2].startswith("*"):
            body_start = 4
    body = "\n".join(lines[body_start:]).strip()
    st.markdown(
        f'<p class="digest-title">{html.escape(title)}</p>',
        unsafe_allow_html=True,
    )
    if digest.authors:
        st.caption(", ".join(digest.authors))
    if body:
        st.markdown(f'<div class="digest-panel">\n\n{body}\n</div>', unsafe_allow_html=True)


_init_state()
_inject_layout_css()


def _upload_slot(project_id: str | None) -> str:
    return project_id or "__standalone__"


def _uploader_key(slot: str) -> str:
    version = st.session_state.get(f"uploader_v_{slot}", 0)
    return f"upload_{slot}_{version}"


def _progress_callback(bar, label_el, status_el=None):
    def _cb(pct: int, msg: str) -> None:
        bar.progress(min(pct / 100.0, 1.0))
        label_el.markdown(f"{pct}% — {msg}")
        if status_el is not None:
            status_el.caption(msg)

    return _cb


def _handle_pdf_upload(
    uploaded,
    *,
    project_id: str | None = None,
    standalone: bool = False,
) -> None:
    """Save PDF, optional re-index prompt, then process once (no rerun loops)."""
    slot = _upload_slot(project_id)
    paper_id = make_paper_id(Path(uploaded.name))
    sig = f"{slot}:{paper_id}:{uploaded.size}"
    state_key = f"upload_state_{slot}"
    sig_key = f"upload_sig_{slot}"

    if st.session_state.get(sig_key) == sig and st.session_state.get(state_key) == "done":
        return

    # Recover from refresh mid-upload: resume digest if index exists, else reset.
    if st.session_state.get(state_key) == "processing":
        if paper_is_ready(paper_id, settings):
            st.session_state[state_key] = "done"
            st.session_state[sig_key] = sig
            return
        if is_indexed(paper_id):
            st.info("Index ready — resuming digest…")
            st.session_state[state_key] = "pending"
        else:
            st.warning(
                "Indexing was interrupted. Click reset and upload again, "
                "or wait if your terminal is still running Docling."
            )
            if st.button("Reset upload state", key=f"reset_upload_{slot}"):
                st.session_state.pop(state_key, None)
                st.session_state.pop(sig_key, None)
                st.rerun()
            return

    dest = settings.uploads_dir / uploaded.name
    dest.write_bytes(uploaded.getvalue())
    register_paper(
        paper_id,
        source_file=uploaded.name,
        project_id=project_id,
        settings=settings,
    )

    decision_key = f"reindex_{sig}"
    ready = paper_is_ready(paper_id, settings)

    if ready and st.session_state.get(decision_key) is None:
        st.caption("This PDF is already indexed.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, re-index", key=f"rey_{sig}", use_container_width=True):
                st.session_state[decision_key] = "yes"
                st.session_state[state_key] = "pending"
                st.rerun()
        with c2:
            if st.button("No, use existing", key=f"reno_{sig}", use_container_width=True):
                st.session_state[decision_key] = "no"
                st.session_state[state_key] = "done"
                st.session_state[sig_key] = sig
                st.session_state[f"uploader_v_{slot}"] = (
                    st.session_state.get(f"uploader_v_{slot}", 0) + 1
                )
                if standalone:
                    chats = list_chats(
                        paper_id=paper_id, standalone_only=True, settings=settings
                    )
                    if chats:
                        _select_standalone_chat(chats[0].id)
                    else:
                        chat = create_standalone_chat(
                            paper_id,
                            title=paper_display_title(paper_id, settings),
                            settings=settings,
                        )
                        _select_standalone_chat(chat.id)
                else:
                    st.session_state.active_source_paper_id = paper_id
                    st.session_state.paper_id = paper_id
                st.rerun()
        return

    if ready and st.session_state.get(decision_key) == "no":
        return

    force = st.session_state.get(decision_key) == "yes"
    st.session_state[state_key] = "processing"
    bar = st.progress(0)
    label_el = st.empty()
    status_el = st.empty()
    status_el.caption(
        "Full Docling indexing on CPU can take several minutes — progress will move past 15%."
    )
    try:
        title = process_paper(
            dest,
            paper_id,
            source_file=uploaded.name,
            project_id=project_id,
            force=force,
            settings=settings,
            on_progress=_progress_callback(bar, label_el, status_el),
        )
        bar.progress(1.0)
        label_el.markdown(f"100% — Done: {title}")
        st.session_state[state_key] = "done"
        st.session_state[sig_key] = sig
        st.session_state[decision_key] = "done"
        st.session_state[f"uploader_v_{slot}"] = (
            st.session_state.get(f"uploader_v_{slot}", 0) + 1
        )
        if standalone:
            chat = create_standalone_chat(paper_id, title=title, settings=settings)
            _select_standalone_chat(chat.id)
        else:
            st.session_state.active_source_paper_id = paper_id
            st.session_state.paper_id = paper_id
        st.rerun()
    except Exception as exc:
        st.session_state[state_key] = "failed"
        label_el.empty()
        bar.empty()
        st.error(str(exc))


def _ensure_chat_history(chat_id: str) -> None:
    if st.session_state.get("_history_chat_id") != chat_id:
        st.session_state.chat_history = load_messages(chat_id, settings)
        st.session_state._history_chat_id = chat_id


def _render_chat_tab(
    pid: str,
    chat_id: str,
    *,
    project_id: str | None = None,
    input_placeholder: str = "Ask a question about the paper…",
) -> None:
    _ensure_chat_history(chat_id)

    if not is_indexed(pid):
        st.caption("Please wait — indexing and digesting…")

    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)

    if prompt := st.chat_input(input_placeholder, key=f"chat_input_{chat_id}"):
        prior = list(st.session_state.chat_history)
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer, updated = run_turn(
                        pid,
                        prompt,
                        prior,
                        project_id=project_id,
                        settings=settings,
                    )
                    st.markdown(answer)
                    st.session_state.chat_history = updated
                    save_messages(chat_id, updated, settings)
                except Exception as exc:
                    err = f"⚠️ Error: {exc}"
                    st.error(err)
                    st.session_state.chat_history = prior + [
                        ("user", prompt),
                        ("assistant", err),
                    ]
                    save_messages(chat_id, st.session_state.chat_history, settings)


@st.fragment
def _chat_fragment(
    pid: str,
    chat_id: str,
    *,
    project_id: str | None = None,
    input_placeholder: str = "Ask a question about the paper…",
) -> None:
    _render_chat_tab(
        pid,
        chat_id,
        project_id=project_id,
        input_placeholder=input_placeholder,
    )


@st.fragment
def _project_sources_fragment(proj_id: str, sources: list) -> None:
    st.caption("Add PDFs to this project — each is indexed and digested automatically.")
    uploaded = st.file_uploader(
        "Add source",
        type=["pdf"],
        key=_uploader_key(_upload_slot(proj_id)),
    )
    if uploaded is not None:
        _handle_pdf_upload(uploaded, project_id=proj_id)

    if not sources:
        st.info("No sources yet. Upload a PDF above.")
        return

    for src in sources:
        title = paper_display_title(src.paper_id, settings)
        if st.button(
            title,
            key=f"src_{src.paper_id}",
            use_container_width=True,
            type=(
                "primary"
                if src.paper_id == st.session_state.active_source_paper_id
                else "secondary"
            ),
        ):
            st.session_state.active_source_paper_id = src.paper_id
            st.session_state.paper_id = src.paper_id
            st.session_state.digest_md = None
            st.rerun()

    pid = st.session_state.active_source_paper_id
    if pid:
        st.markdown("---")
        _render_digest_body(pid)


# ── sidebar (ChatGPT-style) ───────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Paper Agent")

    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state.view = "home"
        st.session_state.awaiting_standalone_upload = True
        st.session_state.active_chat_id = None
        st.session_state.active_project_id = None
        st.session_state.paper_id = None
        st.session_state.chat_history = []
        st.session_state.digest_md = None
        st.rerun()

    st.markdown("**Chats**")
    standalone = list_chats(standalone_only=True, settings=settings)
    if not standalone:
        st.caption("Your paper chats appear here.")
    for chat in standalone[:30]:
        if not chat.paper_id:
            continue
        label = paper_display_title(chat.paper_id, settings)
        prefix = "● " if chat.id == st.session_state.active_chat_id else ""
        if st.button(f"{prefix}{label}", key=f"sb_chat_{chat.id}", use_container_width=True):
            _select_standalone_chat(chat.id)
            st.rerun()

    st.markdown("---")
    st.markdown("**Projects**")

    if st.button("＋ New project", use_container_width=True):
        st.session_state.show_new_project = True

    if st.session_state.show_new_project:
        pname = st.text_input("Project name", placeholder="e.g. Vision")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Create", use_container_width=True) and pname.strip():
                proj = create_project(pname.strip(), settings)
                st.session_state.show_new_project = False
                _open_project(proj.id)
                st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.show_new_project = False
                st.rerun()

    for proj in list_projects(settings):
        prefix = "● " if proj.id == st.session_state.active_project_id else ""
        if st.button(
            f"{prefix}{proj.name}",
            key=f"sb_proj_{proj.id}",
            use_container_width=True,
        ):
            _open_project(proj.id)
            st.rerun()

    with st.expander("Danger zone", expanded=False):
        if st.button("Erase all papers & chats", use_container_width=True):
            reset_all_data(settings)
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    if st.session_state.active_chat_id and st.button(
        "🗑️ Delete chat", use_container_width=True
    ):
        delete_chat(st.session_state.active_chat_id, settings)
        st.session_state.view = "home"
        st.session_state.active_chat_id = None
        st.session_state.paper_id = None
        st.session_state.chat_history = []
        st.rerun()


# ── main: home / new standalone chat ─────────────────────────────────────────
if st.session_state.view == "home" or st.session_state.awaiting_standalone_upload:
    st.markdown("### New chat")
    slot = _upload_slot(None)
    uploaded = st.file_uploader(
        "Upload a PDF to start",
        type=["pdf"],
        key=_uploader_key(slot),
    )
    if uploaded is not None:
        _handle_pdf_upload(uploaded, standalone=True)
    else:
        st.caption("Upload a PDF — indexing and digest run automatically.")
    st.stop()


# ── main: standalone paper chat ───────────────────────────────────────────────
if st.session_state.view == "standalone":
    pid = st.session_state.paper_id
    chat_id = st.session_state.active_chat_id
    if not pid or not chat_id:
        st.info("Select a chat from the sidebar or start a new one.")
        st.stop()

    paper = get_paper(pid, settings)
    if paper and paper.index_status == "processing":
        st.info("Please wait — indexing and digesting…")

    tab_chat, tab_digest = st.tabs(["💬 Chat", "📋 Digest"])

    with tab_chat:
        _chat_fragment(pid, chat_id)

    with tab_digest:
        _render_digest_body(pid)
    st.stop()


# ── main: project (one chat + multiple sources) ───────────────────────────────
if st.session_state.view == "project":
    proj_id = st.session_state.active_project_id
    chat_id = st.session_state.active_chat_id
    if not proj_id or not chat_id:
        st.info("Select a project from the sidebar.")
        st.stop()

    proj = next((p for p in list_projects(settings) if p.id == proj_id), None)
    st.markdown(proj.name if proj else "Project")

    sources = list_papers(proj_id, settings)
    tab_chat, tab_sources = st.tabs(["💬 Chat", "📚 Sources"])

    with tab_sources:
        _project_sources_fragment(proj_id, sources)

    with tab_chat:
        pid = st.session_state.active_source_paper_id
        if not pid and sources:
            pid = sources[0].paper_id
            st.session_state.active_source_paper_id = pid
            st.session_state.paper_id = pid
        if not pid:
            st.info("Add a source in the **Sources** tab to start chatting.")
        else:
            st.caption(f"Active source: {paper_display_title(pid, settings)}")
            _chat_fragment(
                pid,
                chat_id,
                project_id=proj_id,
                input_placeholder="Ask about the active source…",
            )
    st.stop()

st.info("Select a chat or project from the sidebar.")
