import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class ScoredChunk:
    chunk_id: str
    score: float


def bm25_search(query: str, corpus: list[tuple[str, str]], top_k: int) -> list[ScoredChunk]:
    """corpus: (chunk_id, content) pairs. Returns chunks with a positive score, best first."""
    if not corpus or not query.strip():
        return []
    bm25 = BM25Okapi([_tokenize(content) for _, content in corpus])
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(zip((cid for cid, _ in corpus), scores, strict=True), key=lambda p: -p[1])
    return [ScoredChunk(cid, float(score)) for cid, score in ranked if score > 0][:top_k]
