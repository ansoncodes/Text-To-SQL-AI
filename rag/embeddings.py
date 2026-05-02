import math
import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
HASH_EMBED_DIM = 256
TOKEN_RE = re.compile(r"[a-z0-9_]+")


@lru_cache(maxsize=1)
def _get_local_model() -> SentenceTransformer | None:
    try:
        return SentenceTransformer(EMBED_MODEL, local_files_only=True)
    except Exception:
        return None


def get_embedding_backend_status() -> dict[str, str]:
    if _get_local_model() is not None:
        return {
            "backend": "sentence_transformer",
            "detail": f"Using cached local embedding model '{EMBED_MODEL}'.",
        }
    return {
        "backend": "hash_fallback",
        "detail": (
            "Cached embedding model not found locally. Using offline token-hash "
            "embeddings instead."
        ),
    }


def _hash_embedding(text: str) -> list[float]:
    vector = [0.0] * HASH_EMBED_DIM
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vector

    for token in tokens:
        index = hash(token) % HASH_EMBED_DIM
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def encode_texts(texts: list[str]) -> list[list[float]]:
    model = _get_local_model()
    if model is not None:
        return model.encode(texts).tolist()
    return [_hash_embedding(text) for text in texts]
