from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import get_settings


@lru_cache
def get_model() -> CrossEncoder:
    return CrossEncoder(get_settings().rerank_model)


def rerank(query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
    """candidates: (chunk_id, content). Returns (chunk_id, score), best first."""
    if not candidates:
        return []
    scores = get_model().predict([[query, content] for _, content in candidates])
    ranked = sorted(zip((cid for cid, _ in candidates), scores, strict=True), key=lambda p: -p[1])
    return [(cid, float(score)) for cid, score in ranked]
