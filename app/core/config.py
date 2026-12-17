"""Core configuration for RAG AI Knowledge Assistant."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "RAG AI Knowledge Assistant"
    app_version: str = "1.0.0"
    environment: Literal["development", "production", "test"] = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    # Google Gemini API (Decoder-Only LLM & Optional Bi-Encoder)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    admin_api_key: str = ""

    # Embedding (Bi-Encoder) configuration
    # auto: uses gemini if gemini_api_key is set & embedding_provider=auto and no local model forced,
    # or local fastembed/huggingface if configured, else lightweight deterministic semantic embedder
    embedding_provider: Literal["auto", "huggingface", "gemini", "local"] = "auto"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Reranker (Cross-Encoder) configuration
    reranker_provider: Literal["auto", "huggingface", "hybrid"] = "auto"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Vector Database (Qdrant Cloud or Local Persistent Qdrant)
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = "./storage/qdrant_data"
    qdrant_collection: str = "rag_knowledge_base"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100

    # Document Chunking & Retrieval Parameters
    chunk_min_words: int = 200
    chunk_target_words: int = 350
    chunk_max_words: int = 500
    chunk_overlap_ratio: float = 0.15
    max_upload_size_bytes: int = Field(default=20 * 1024 * 1024, gt=0)

    top_k_retrieval: int = 15
    default_rerank_threshold: float = 0.65
    top_n_rerank: int = 5

    # File Storage (Local + Optional Supabase Storage)
    upload_dir: str = "./storage/documents"
    metadata_file: str = "./storage/documents_meta.json"
    chat_history_file: str = "./storage/chat_sessions.json"
    supabase_url: str = ""
    supabase_key: str = ""
    supabase_bucket: str = "rag-documents"

    # Query Caching (Fase 5.2)
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_size: int = 128

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @property
    def metadata_path(self) -> Path:
        return Path(self.metadata_file)

    @property
    def chat_history_path(self) -> Path:
        return Path(self.chat_history_file)


@lru_cache
def get_settings() -> Settings:
    return Settings()
