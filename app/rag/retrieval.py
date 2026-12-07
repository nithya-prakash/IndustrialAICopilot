"""Hybrid retrieval: dense (Qdrant) + BM25, fused with RRF, then a cross-encoder rerank."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import Chunk, Document
from app.rag import qdrant_store
from app.rag.bm25 import bm25_search
from app.rag.embeddings import embed_texts
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.reranker import rerank


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    content: str
    page_number: int | None
    section: str | None
    subsection: str | None
    score: float = 1.0

    @property
    def citation(self) -> str:
        heading = " > ".join(p for p in [self.section, self.subsection] if p)
        parts = [self.filename, heading, f"p.{self.page_number}" if self.page_number else ""]
        return "[" + ", ".join(p for p in parts if p) + "]"


async def load_chunks(db: AsyncSession, document_id: str | None = None) -> list[RetrievedChunk]:
    query = select(Chunk, Document.filename).join(Document, Chunk.document_id == Document.id)
    if document_id:
        query = query.where(Chunk.document_id == document_id)
    rows = (await db.execute(query)).all()
    return [
        RetrievedChunk(c.id, c.document_id, name, c.content, c.page_number, c.section, c.subsection)
        for c, name in rows
    ]


def rank(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    use_dense: bool = True,
    use_bm25: bool = True,
    use_rerank: bool = True,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Ranks the given chunks. The switches exist for the ablation in evaluation/."""
    settings = get_settings()
    by_id = {c.chunk_id: c for c in chunks}
    if not by_id or not query.strip():
        return []

    rankings = []
    if use_dense:
        dense = qdrant_store.search(embed_texts([query])[0], settings.dense_top_k)
        rankings.append([cid for cid in dense if cid in by_id])
    if use_bm25:
        corpus = [(c.chunk_id, c.content) for c in chunks]
        rankings.append([s.chunk_id for s in bm25_search(query, corpus, settings.bm25_top_k)])
    if len(rankings) == 2:
        ids = [cid for cid, _ in reciprocal_rank_fusion(rankings, k=settings.rrf_k)]
    else:
        ids = rankings[0]

    scored = [(cid, 1.0) for cid in ids]
    if use_rerank:
        reranked = rerank(query, [(cid, by_id[cid].content) for cid in ids])
        scored = [(cid, s) for cid, s in reranked if s >= settings.min_relevance_score]

    results = []
    for cid, score in scored[: top_k or settings.rerank_top_k]:
        by_id[cid].score = score
        results.append(by_id[cid])
    return results


async def hybrid_search(db: AsyncSession, query: str, top_k: int | None = None):
    return rank(query, await load_chunks(db), top_k=top_k)


async def get_manual_section(db: AsyncSession, document_id: str, section: str):
    """Direct lookup by section name, for when the agent already knows where to look."""
    needle = section.strip().lower()
    chunks = await load_chunks(db, document_id)
    return [
        c
        for c in chunks
        if needle in (c.section or "").lower() or needle in (c.subsection or "").lower()
    ]
