"""Graph search as retrieval: passages the knowledge graph links to a question, as RetrievedChunks.

The graph only returns passage keys; the passages themselves (and so their citations) come from the
same database as hybrid search, so the diagnosis can cite them like any other search result.
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.graph import passage_key
from app.graph.store import Neo4jGraph
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.retrieval import RetrievedChunk, load_chunks

_graph: Neo4jGraph | None = None


def graph_enabled() -> bool:
    return bool(get_settings().neo4j_uri)


def get_graph() -> Neo4jGraph:
    global _graph
    if _graph is None:
        s = get_settings()
        _graph = Neo4jGraph(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
    return _graph


async def graph_rank(
    question: str, chunks: list[RetrievedChunk], top_k: int
) -> list[RetrievedChunk]:
    s = get_settings()
    by_key = {passage_key(c): c for c in chunks}
    pairs = await get_graph().related_passages(
        question, limit=top_k, seeds=s.graph_seed_entities, hop_weight=s.graph_hop_weight
    )
    return [by_key[key] for key, _ in pairs if key in by_key]


def fuse(*rankings: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion of several rankings of the same chunks."""
    by_id = {c.chunk_id: c for ranking in rankings for c in ranking}
    ids = [[c.chunk_id for c in ranking] for ranking in rankings if ranking]
    fused = reciprocal_rank_fusion(ids, k=get_settings().rrf_k) if ids else []
    return [by_id[cid] for cid, _ in fused[:top_k]]


async def search_across_manuals(db: AsyncSession, question: str, top_k: int = 8):
    return await graph_rank(question, await load_chunks(db), top_k)
