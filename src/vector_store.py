"""FAISS vector store management with rate-limited Gemini embeddings."""

import time
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

EMBEDDING_MODEL = "models/gemini-embedding-001"
INDEX_DIR = Path("faiss_index")
BATCH_SIZE = 15
BATCH_DELAY_SECONDS = 4
MAX_RETRIES = 6

ProgressCallback = Callable[[int, int, str], None]


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize Gemini embeddings using GOOGLE_API_KEY from .env."""
    load_dotenv()
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception indicates a 429 or quota rate limit."""
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg


def _embed_batch_with_retry(
    batch: list[Document],
    embeddings: GoogleGenerativeAIEmbeddings,
    max_retries: int = MAX_RETRIES,
) -> FAISS:
    """Embed a document batch into a FAISS index with exponential backoff on 429."""
    for attempt in range(max_retries):
        try:
            return FAISS.from_documents(batch, embeddings)
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt == max_retries - 1:
                raise
            wait_seconds = min(90, 5 * (2 ** attempt))
            print(
                f"Rate limit (429) hit during embedding. "
                f"Retrying in {wait_seconds}s (attempt {attempt + 1}/{max_retries})..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError("Exceeded maximum retries while embedding batch.")


def _embed_batches(
    documents: list[Document],
    embeddings: GoogleGenerativeAIEmbeddings,
    base_store: FAISS | None = None,
    progress_callback: ProgressCallback | None = None,
) -> FAISS:
    """Embed documents in batches of 50 with pauses and optional progress reporting."""
    total = len(documents)
    if total == 0:
        raise ValueError("No document chunks provided for embedding.")

    vector_store = base_store
    total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)
        batch = documents[start:end]

        status = f"Embedding batch {batch_idx + 1}/{total_batches} ({end}/{total} chunks)"
        print(status)
        if progress_callback:
            progress_callback(start, total, status)

        batch_store = _embed_batch_with_retry(batch, embeddings)
        if vector_store is None:
            vector_store = batch_store
        else:
            vector_store.merge_from(batch_store)

        if progress_callback:
            progress_callback(end, total, status)

        if batch_idx < total_batches - 1:
            time.sleep(BATCH_DELAY_SECONDS)

    assert vector_store is not None
    return vector_store


def build_vector_store(
    documents: list[Document],
    index_dir: str | Path = INDEX_DIR,
    progress_callback: ProgressCallback | None = None,
) -> FAISS:
    """Build a fresh FAISS index from documents and persist it to disk."""
    embeddings = get_embeddings()
    vector_store = _embed_batches(
        documents=documents,
        embeddings=embeddings,
        base_store=None,
        progress_callback=progress_callback,
    )
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_dir))
    print(f"Saved FAISS index ({len(documents)} chunks) to {target_dir}")
    return vector_store


def load_vector_store(index_dir: str | Path = INDEX_DIR) -> FAISS | None:
    """Load an existing FAISS index from disk if available."""
    target_dir = Path(index_dir)
    if not (target_dir / "index.faiss").exists():
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(target_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def add_documents_to_index(
    documents: list[Document],
    index_dir: str | Path = INDEX_DIR,
    progress_callback: ProgressCallback | None = None,
) -> FAISS:
    """Embed new documents, merge into the existing FAISS index, and save."""
    embeddings = get_embeddings()
    existing_store = load_vector_store(index_dir)
    vector_store = _embed_batches(
        documents=documents,
        embeddings=embeddings,
        base_store=existing_store,
        progress_callback=progress_callback,
    )
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_dir))
    print(f"Merged {len(documents)} chunks and saved FAISS index to {target_dir}")
    return vector_store


def get_index_stats(vector_store: FAISS | None) -> tuple[list[str], int]:
    """Return sorted indexed PDF filenames and total chunk count from FAISS docstore."""
    if vector_store is None:
        return [], 0

    docs = list(vector_store.docstore._dict.values())
    filenames = sorted({doc.metadata.get("source", "Unknown") for doc in docs})
    return filenames, len(docs)


if __name__ == "__main__":
    import shutil
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_loader import load_and_split_directory

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    chunks = load_and_split_directory("cuh_docs")
    build_vector_store(chunks, index_dir=INDEX_DIR)
