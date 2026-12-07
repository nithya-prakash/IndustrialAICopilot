from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import get_settings


@lru_cache
def get_client() -> QdrantClient:
    settings = get_settings()
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    return QdrantClient(path=settings.qdrant_path)  # embedded; tests use ":memory:"


def upsert(points: list[tuple[str, list[float], dict]]) -> None:
    """points: (chunk_id, vector, payload). The chunk id is the point id."""
    settings, client = get_settings(), get_client()
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            settings.qdrant_collection,
            vectors_config=qm.VectorParams(
                size=settings.embedding_dim, distance=qm.Distance.COSINE
            ),
        )
    client.upsert(
        settings.qdrant_collection,
        points=[
            qm.PointStruct(id=pid, vector=vec, payload=payload) for pid, vec, payload in points
        ],
    )


def search(vector: list[float], top_k: int, document_id: str | None = None) -> list[str]:
    """Chunk ids, best first."""
    settings, client = get_settings(), get_client()
    if not client.collection_exists(settings.qdrant_collection):
        return []
    flt = None
    if document_id:
        flt = qm.Filter(
            must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))]
        )
    hits = client.query_points(
        settings.qdrant_collection, query=vector, query_filter=flt, limit=top_k
    ).points
    return [str(hit.id) for hit in hits]
