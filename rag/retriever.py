import chromadb
import os
import re
from typing import Any

from agent.observability import log_event
from database.db_utils import get_db_path
from rag.embeddings import encode_texts, get_embedding_backend_status
from rag.index_utils import collection_name_for_db, get_db_file_signature

PERSIST_PATH = "./chroma_db"
TOKEN_RE = re.compile(r"[a-z0-9_]+")

_client = chromadb.PersistentClient(path=PERSIST_PATH)


def schema_index_exists(db_path: str | None = None) -> bool:
    path = db_path or get_db_path()
    try:
        _client.get_collection(collection_name_for_db(path))
        return True
    except Exception:
        return False


def get_schema_status(db_path: str | None = None) -> dict[str, Any]:
    path = db_path or get_db_path()
    collection_name = collection_name_for_db(path)
    file_signature = get_db_file_signature(path)
    try:
        collection = _client.get_collection(collection_name)
        metadata = collection.metadata or {}
        file_exists = file_signature["db_size_bytes"] is not None
        same_path = metadata.get("db_path") == file_signature["db_path"]
        same_size = metadata.get("db_size_bytes") == file_signature["db_size_bytes"]
        same_mtime = metadata.get("db_mtime_ns") == file_signature["db_mtime_ns"]
        is_stale = file_exists and not (same_path and same_size and same_mtime)
        return {
            "exists": True,
            "collection_name": collection_name,
            "document_count": collection.count(),
            "metadata": metadata,
            "is_stale": is_stale,
            "needs_rebuild": is_stale,
            "reason": "stale" if is_stale else "ready",
        }
    except Exception:
        return {
            "exists": False,
            "collection_name": collection_name,
            "document_count": 0,
            "metadata": {},
            "is_stale": False,
            "needs_rebuild": file_signature["db_size_bytes"] is not None,
            "reason": "missing",
        }


def _lexical_retrieve(question: str, docs: list[str], top_k: int) -> list[str]:
    question_tokens = set(TOKEN_RE.findall(question.lower()))
    scored_docs: list[tuple[int, str]] = []
    for doc in docs:
        doc_tokens = TOKEN_RE.findall(doc.lower())
        overlap = len(question_tokens.intersection(doc_tokens))
        scored_docs.append((overlap, doc))
    scored_docs.sort(key=lambda item: item[0], reverse=True)
    return [doc for score, doc in scored_docs if score > 0][:top_k] or docs[:top_k]


def retrieve_schema(question: str, top_k: int = 6) -> str:
    """Return the top_k most relevant table descriptions for the question."""
    db_path = get_db_path()
    collection_name = collection_name_for_db(db_path)
    try:
        collection = _client.get_collection(collection_name)
    except Exception:
        return (
            f"Schema index not found for '{db_path}'. Run `python rag/schema_indexer.py` "
            "after setting DB_PATH to build the collection."
        )

    all_docs = collection.get(include=["documents"]).get("documents", [])
    metadata = collection.metadata or {}
    backend_status = get_embedding_backend_status()
    can_use_vector_query = metadata.get("embedding_backend") == backend_status["backend"]

    docs: list[str]
    retrieval_mode = "lexical_fallback"
    if can_use_vector_query:
        try:
            embedding = encode_texts([question])
            results = collection.query(query_embeddings=embedding, n_results=top_k)
            docs = results.get("documents", [[]])[0]
            retrieval_mode = "vector"
        except Exception as exc:
            log_event(
                "schema_retrieval_vector_failed",
                db_path=db_path,
                error=str(exc),
                runtime_backend=backend_status["backend"],
                collection_backend=metadata.get("embedding_backend", "unknown"),
            )
            docs = _lexical_retrieve(question, all_docs, top_k)
    else:
        docs = _lexical_retrieve(question, all_docs, top_k)

    joined = "\n".join(docs)
    log_event(
        "schema_retrieved",
        db_path=db_path,
        question=question,
        retrieval_mode=retrieval_mode,
        runtime_backend=backend_status["backend"],
        collection_backend=metadata.get("embedding_backend", "unknown"),
        schema_preview=joined,
    )
    return joined
