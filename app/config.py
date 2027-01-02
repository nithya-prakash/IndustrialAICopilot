from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

OPENAI_COMPATIBLE_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./copilot.db"
    # A path keeps Qdrant embedded in the app process; set QDRANT_URL to use a Qdrant server.
    qdrant_url: str = ""
    qdrant_path: str = "./qdrant_data"
    qdrant_collection: str = "manual_chunks"

    # "anthropic", or any OpenAI-compatible API: "openai" (with LLM_BASE_URL for Ollama), "groq",
    # "gemini".
    llm_provider: str = "anthropic"
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_reasoning_effort: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 5
    # Drops only passages the cross-encoder calls clearly unrelated. It is not an abstention
    # mechanism: no cut-off separated answerable from unanswerable questions (see README).
    min_relevance_score: float = -10.0

    confidence_approval_threshold: float = 0.75
    ocr_page_text_threshold: int = 20
    chunk_target_chars: int = 1000
    chunk_overlap_chars: int = 150
    upload_dir: str = "data/manuals/uploads"
    # Where paused approvals are kept, so they survive a restart. Empty = in memory.
    checkpoint_path: str = "./checkpoints.sqlite"
    # Optional Langfuse tracing (app/tracing.py): off unless both keys are set.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # Optional knowledge graph in Neo4j (app/graph/): off unless NEO4J_URI is set.
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    graph_seed_entities: int = 8  # entities the full-text index may match per question
    graph_hop_weight: float = 0.5  # weight of passages reached through a neighbouring entity

    @property
    def llm_base_url_resolved(self) -> str:
        return self.llm_base_url or OPENAI_COMPATIBLE_BASE_URLS.get(self.llm_provider, "")


@lru_cache
def get_settings() -> Settings:
    return Settings()
