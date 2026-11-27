"""Hybrid RAG query pipeline (Dense FAISS + Lexical IDF) grounded in CUH documents."""

import math
import re
from collections import Counter
from typing import Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

LLM_MODEL = "gemini-3.5-flash-lite"
TOP_K = 10
MAX_CHUNKS_PER_PDF = 3
FALLBACK_ANSWER = "I could not find this information in the uploaded CUH documents."

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "i", "me", "my", "we", "you", "your", "it", "its", "this", "that",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "many", "much", "can", "could", "should", "would", "will", "shall",
    "to", "for", "of", "in", "on", "at", "by", "with", "from", "as", "into",
    "and", "or", "not", "be", "been", "being", "have", "has", "had", "get",
    "need", "required", "please", "tell", "give", "about", "there", "their",
}

SYSTEM_PROMPT = """You are CUH Mitra, an academic document assistant for the Central University of Haryana (cuh.ac.in).
Answer the user's question ONLY using the provided CUH document context below.

Rules:
1. Rely strictly on facts present in the provided context. Do not use external knowledge or assumptions.
2. Carefully examine all provided context chunks before concluding information is missing. Synthesize details across chunks when needed.
3. If the answer is genuinely not present anywhere in the provided context, reply exactly:
"I could not find this information in the uploaded CUH documents."
4. Keep the answer accurate, clear, and well-structured. Cite the relevant document filename and page number inline where helpful.

Context:
{context}
"""


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with basic plural normalization."""
    cleaned = text.lower().replace("b.tech", "btech").replace("m.tech", "mtech")
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def _keyword_search(query: str, vector_store: FAISS, limit: int = 12) -> list[Document]:
    """Lightweight IDF-weighted keyword search over the in-memory FAISS docstore."""
    doc_dict = getattr(vector_store.docstore, "_dict", {})
    if not doc_dict:
        return []

    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return []

    all_docs: list[Document] = list(doc_dict.values())
    total_docs = len(all_docs)

    doc_freq: Counter[str] = Counter()
    tokenized_docs: list[tuple[Document, set[str], list[str]]] = []

    for doc in all_docs:
        toks = _tokenize(doc.page_content)
        tok_set = set(toks)
        tokenized_docs.append((doc, tok_set, toks))
        for qt in query_tokens:
            if qt in tok_set:
                doc_freq[qt] += 1

    scored: list[tuple[float, Document]] = []
    for doc, tok_set, toks in tokenized_docs:
        matched = query_tokens & tok_set
        if not matched:
            continue
        score = 0.0
        for qt in matched:
            idf = math.log((total_docs + 1) / (doc_freq[qt] + 1)) + 1.0
            tf = 1.0 + math.log(toks.count(qt))
            score += idf * tf
        # Bonus when a single chunk matches a high fraction of query terms
        score *= 1.0 + (len(matched) / len(query_tokens))
        scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


def _extract_text(content: Any) -> str:
    """Normalize LangChain AIMessage content to a plain string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def query_rag(query: str, vector_store: FAISS, k: int = TOP_K) -> dict[str, Any]:
    """Retrieve diverse chunks via Hybrid Search and generate a grounded answer."""
    load_dotenv()
    target_k = max(k, TOP_K)

    dense_results = vector_store.similarity_search_with_score(query, k=15)
    keyword_docs = _keyword_search(query, vector_store, limit=15)

    if not dense_results and not keyword_docs:
        return {"answer": FALLBACK_ANSWER, "sources": []}

    # Interleave keyword + dense candidates while capping chunks per PDF for diversity
    candidates: list[tuple[Document, float]] = []
    max_len = max(len(keyword_docs), len(dense_results))
    for i in range(max_len):
        if i < len(keyword_docs):
            candidates.append((keyword_docs[i], 0.0))
        if i < len(dense_results):
            doc, score = dense_results[i]
            candidates.append((doc, float(score)))

    selected: list[tuple[Document, float]] = []
    seen_keys: set[tuple[Any, Any, str]] = set()
    pdf_counts: Counter[str] = Counter()

    for doc, score in candidates:
        filename = str(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", 1)
        dedup_key = (filename, page, doc.page_content[:100])

        if dedup_key in seen_keys:
            continue
        if pdf_counts[filename] >= MAX_CHUNKS_PER_PDF:
            continue

        seen_keys.add(dedup_key)
        pdf_counts[filename] += 1
        selected.append((doc, score))

        if len(selected) >= target_k:
            break

    context_blocks: list[str] = []
    sources: list[dict[str, Any]] = []

    for idx, (doc, score) in enumerate(selected, start=1):
        filename = str(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", 1)
        excerpt = doc.page_content.strip()

        context_blocks.append(
            f"[Source {idx} | {filename} | Page {page}]\n{excerpt}"
        )
        sources.append(
            {
                "filename": filename,
                "page": page,
                "score": round(score, 4),
                "excerpt": excerpt,
            }
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT.format(context=context_text)),
        HumanMessage(content=query),
    ]
    response = llm.invoke(messages)
    answer = _extract_text(response.content) or FALLBACK_ANSWER

    return {
        "answer": answer,
        "sources": sources,
    }