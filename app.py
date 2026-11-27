"""CUH Mitra — Minimal Gemini-inspired Streamlit RAG application."""

from pathlib import Path
import shutil

import streamlit as st
from dotenv import load_dotenv

from src.data_loader import load_and_split_directory, load_and_split_pdf
from src.rag_pipeline import query_rag
from src.vector_store import (
    INDEX_DIR,
    add_documents_to_index,
    build_vector_store,
    get_index_stats,
    load_vector_store,
)

load_dotenv()

CUH_DOCS_DIR = Path("cuh_docs")

st.set_page_config(
    page_title="CUH Mitra",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Main layout */
    .stApp {
        background-color: #131314;
        color: #E3E3E3;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 820px;
    }

    /* Sidebar typography */
    [data-testid="stSidebar"] {
        background-color: #1E1F20;
        border-right: 1px solid #333537;
    }
    .sidebar-brand {
        color: #E3E3E3;
        font-size: 1.4rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 1rem 0;
        padding: 0.25rem 0.25rem 0 0.25rem;
    }

    /* Pill buttons */
    .stButton > button {
        border-radius: 24px !important;
        border: 1px solid #333537 !important;
        background-color: #282A2C !important;
        color: #E3E3E3 !important;
        padding: 0.45rem 1.1rem !important;
        font-weight: 500 !important;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover {
        background-color: #333537 !important;
        border-color: #8AB4F8 !important;
        color: #FFFFFF !important;
    }

    /* Rounded expanders */
    [data-testid="stExpander"] {
        border-radius: 24px !important;
        border: 1px solid #333537 !important;
        background-color: #1E1F20 !important;
        overflow: hidden;
        margin-bottom: 0.65rem;
    }
    [data-testid="stExpander"] details {
        border: none !important;
        background-color: transparent !important;
    }
    [data-testid="stExpander"] summary {
        border-radius: 24px !important;
        padding: 0.65rem 1rem !important;
        color: #E3E3E3 !important;
    }
    [data-testid="stExpander"] summary:hover {
        background-color: #282A2C !important;
    }

    /* File uploader pill styling */
    [data-testid="stFileUploader"] section {
        border-radius: 24px !important;
        border: 1px dashed #333537 !important;
        background-color: #131314 !important;
        padding: 0.75rem !important;
    }
    [data-testid="stFileUploader"] button {
        border-radius: 24px !important;
        border: 1px solid #333537 !important;
        background-color: #282A2C !important;
        color: #E3E3E3 !important;
    }

    /* Chat input bar pill styling */
    [data-testid="stChatInput"] {
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] > div {
        border-radius: 24px !important;
        border: 1px solid #333537 !important;
        background-color: #1E1F20 !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #E3E3E3 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding-left: 0;
        padding-right: 0;
    }

    /* Empty state greeting */
    .empty-greeting-wrap {
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 46vh;
        text-align: center;
    }
    .empty-greeting {
        font-size: 2.35rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #E3E3E3 0%, #8AB4F8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    /* Source citation cards */
    .source-card {
        border-left: 3px solid #8AB4F8;
        background-color: #131314;
        border-top: 1px solid #333537;
        border-right: 1px solid #333537;
        border-bottom: 1px solid #333537;
        border-radius: 0 16px 16px 0;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
    }
    .source-meta {
        color: #8AB4F8;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .source-excerpt {
        color: #C4C7C5;
        font-size: 0.84rem;
        line-height: 1.5;
        white-space: pre-wrap;
    }

    /* Indexed PDF list */
    .doc-item {
        font-size: 0.82rem;
        color: #C4C7C5;
        padding: 0.3rem 0.25rem;
        border-bottom: 1px solid #282A2C;
        word-break: break-word;
    }
    .doc-item:last-child {
        border-bottom: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_cached_vector_store():
    """Load the persisted FAISS index once per server session."""
    return load_vector_store(INDEX_DIR)


def _init_session_state() -> None:
    """Initialize chat, history, and upload tracking keys in session_state."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "chat_sessions" not in st.session_state:
        st.session_state["chat_sessions"] = []
    if "active_session_idx" not in st.session_state:
        st.session_state["active_session_idx"] = None
    if "uploaded_files" not in st.session_state:
        st.session_state["uploaded_files"] = set()


def _save_current_chat_to_history() -> None:
    """Persist the current non-empty chat into chat_sessions."""
    msgs = st.session_state["messages"]
    if not msgs:
        return
    first_user_msg = next(
        (m["content"] for m in msgs if m["role"] == "user"),
        "Conversation",
    )
    title = first_user_msg[:48] + ("..." if len(first_user_msg) > 48 else "")
    idx = st.session_state.get("active_session_idx")
    entry = {"title": title, "messages": list(msgs)}
    if idx is not None and 0 <= idx < len(st.session_state["chat_sessions"]):
        st.session_state["chat_sessions"][idx] = entry
    else:
        st.session_state["chat_sessions"].append(entry)
        st.session_state["active_session_idx"] = len(st.session_state["chat_sessions"]) - 1


def _render_sources(sources: list[dict]) -> None:
    """Render expandable source citations and matched text excerpts."""
    if not sources:
        return
    with st.expander("Sources & Excerpts", expanded=False):
        for idx, src in enumerate(sources, start=1):
            filename = src.get("filename", "Unknown")
            page = src.get("page", "-")
            score = src.get("score", 0.0)
            excerpt = src.get("excerpt", "")
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">[{idx}] {filename} &middot; Page {page} &middot; Score: {score}</div>
                    <div class="source-excerpt">{excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _handle_pdf_upload(uploaded_file) -> None:
    """Save uploaded PDF to cuh_docs/, embed, merge into FAISS, and rerun."""
    filename = uploaded_file.name
    if filename in st.session_state["uploaded_files"]:
        return

    CUH_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = CUH_DOCS_DIR / filename

    with st.spinner(f"Indexing {filename}..."):
        try:
            target_path.write_bytes(uploaded_file.getbuffer())
            chunks = load_and_split_pdf(target_path)
            if not chunks:
                st.warning(f"No readable text found in {filename}.")
                st.session_state["uploaded_files"].add(filename)
                return

            add_documents_to_index(chunks, index_dir=INDEX_DIR)
            st.session_state["uploaded_files"].add(filename)
            st.cache_resource.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to index {filename}: {exc}")


def main() -> None:
    _init_session_state()
    vector_store = get_cached_vector_store()
    filenames, _ = get_index_stats(vector_store)

    with st.sidebar:
        st.markdown('<div class="sidebar-brand">CUH Mitra</div>', unsafe_allow_html=True)

        if st.button("+ New Chat", use_container_width=True):
            _save_current_chat_to_history()
            st.session_state["messages"] = []
            st.session_state["active_session_idx"] = None
            st.rerun()

        with st.expander("Chat History", expanded=False):
            sessions = st.session_state["chat_sessions"]
            if sessions:
                for i, sess in enumerate(reversed(sessions)):
                    real_idx = len(sessions) - 1 - i
                    if st.button(
                        sess["title"],
                        key=f"hist_{real_idx}",
                        use_container_width=True,
                    ):
                        _save_current_chat_to_history()
                        st.session_state["messages"] = list(sess["messages"])
                        st.session_state["active_session_idx"] = real_idx
                        st.rerun()
                if st.button("Clear", key="clear_history"):
                    st.session_state["chat_sessions"] = []
                    st.session_state["active_session_idx"] = None
                    st.rerun()
            else:
                st.caption("No previous chats yet.")

        with st.expander("Indexed CUH PDFs", expanded=False):
            uploaded_file = st.file_uploader(
                "Upload PDF",
                type=["pdf"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                _handle_pdf_upload(uploaded_file)

            if st.button("Regenerate Indexes", key="regenerate_indexes", use_container_width=True):
                with st.spinner("Regenerating FAISS index from cuh_docs/..."):
                    try:
                        if INDEX_DIR.exists():
                            shutil.rmtree(INDEX_DIR)
                        chunks = load_and_split_directory(CUH_DOCS_DIR)
                        if not chunks:
                            st.warning("No readable PDF chunks found in cuh_docs/.")
                        else:
                            build_vector_store(chunks, index_dir=INDEX_DIR)
                            st.session_state["uploaded_files"] = set()
                            st.cache_resource.clear()
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to regenerate index: {exc}")

            if filenames:
                items_html = "".join(
                    f'<div class="doc-item">{name}</div>' for name in filenames
                )
                st.markdown(items_html, unsafe_allow_html=True)
            else:
                st.caption("No indexed PDFs found.")

    if vector_store is None:
        st.info("No FAISS index found in faiss_index/. Upload a PDF in the sidebar to begin.")
        return

    if not st.session_state["messages"]:
        st.markdown(
            """
            <div class="empty-greeting-wrap">
                <h1 class="empty-greeting">Ask CUH Mitra</h1>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    _render_sources(msg["sources"])

    if prompt := st.chat_input("Ask CUH Mitra..."):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        _save_current_chat_to_history()
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching CUH documents..."):
                try:
                    result = query_rag(prompt, vector_store)
                    answer = result["answer"]
                    sources = result["sources"]
                except Exception as exc:
                    answer = f"Error generating response: {exc}"
                    sources = []

            st.markdown(answer)
            _render_sources(sources)

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        _save_current_chat_to_history()


if __name__ == "__main__":
    main()
