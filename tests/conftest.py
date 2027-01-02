import hashlib
import math
import os
import re
import tempfile

import pytest

_tmp = tempfile.mkdtemp()
os.environ.update(
    DATABASE_URL=f"sqlite+aiosqlite:///{_tmp}/test.db",
    QDRANT_PATH=":memory:",
    CHECKPOINT_PATH="",
    UPLOAD_DIR=f"{_tmp}/uploads",
    LLM_API_KEY="",
    NEO4J_URI="",  # the knowledge graph stays off unless a test turns it on
)

from app import db as app_db  # noqa: E402
from app.rag import qdrant_store  # noqa: E402


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Hashed bag of words: texts sharing words get similar unit vectors, no model download."""
    vectors = []
    for text in texts:
        vec = [0.0] * 384
        for token in _tokens(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % 384] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def fake_rerank(query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
    words = set(_tokens(query))
    scored = [(cid, float(len(words & set(_tokens(text))))) for cid, text in candidates]
    return sorted(scored, key=lambda pair: -pair[1])


@pytest.fixture(autouse=True)
def no_models(monkeypatch):
    for module in ("app.rag.retrieval", "app.ingestion.pipeline", "app.incidents"):
        monkeypatch.setattr(f"{module}.embed_texts", fake_embed)
    monkeypatch.setattr("app.rag.retrieval.rerank", fake_rerank)
    qdrant_store.get_client.cache_clear()  # a fresh in-memory Qdrant per test


@pytest.fixture
async def db():
    async with app_db.engine.begin() as conn:
        await conn.run_sync(app_db.Base.metadata.drop_all)
        await conn.run_sync(app_db.Base.metadata.create_all)
    async with app_db.SessionLocal() as session:
        yield session
