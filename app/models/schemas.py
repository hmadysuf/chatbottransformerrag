"""Pydantic schemas for the RAG AI Knowledge Assistant API."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class DocumentInfo(BaseModel):
    id: str
    name: str
    type: str
    chunks: int
    size: str
    size_bytes: int = 0
    status: str = "Indexed"
    uploaded_at: str
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    storage_backend: str = "local"
    storage_url: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int
    total_vectors: int
    embedding_dim: int
    index_type: str = "Qdrant HNSW O(log N)"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100


class UploadDocumentResponse(BaseModel):
    document: DocumentInfo
    indexing_metrics: dict
    message: str


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
    removed_vectors: int
    message: str


class ChatMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ChatSessionData(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(..., min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., max_length=300)
    time: str = Field(..., max_length=100)
    updated_at: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    active_citations: list[dict[str, Any]] = Field(default_factory=list, alias="activeCitations")
    telemetry: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = "default"
    strict_mode: bool = True
    threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    top_k: int = Field(default=15, ge=1, le=50)
    top_n: int = Field(default=5, ge=1, le=10)
    history: list[ChatMessageInput] = Field(default_factory=list)


class CitationItem(BaseModel):
    id: int
    doc_id: str
    doc_name: str
    page: str
    chunk_id: str
    bi_score: float
    rerank_score: float
    initial_rank: int
    final_rank: int
    excerpt: str
    download_url: Optional[str] = None


class RerankCandidateDebug(BaseModel):
    chunk_id: str
    doc_name: str
    page: str
    bi_score: float
    rerank_score: float
    initial_rank: int
    final_rank: Optional[int] = None
    passed: bool


class TelemetryInfo(BaseModel):
    hnsw_latency_ms: float
    rerank_latency_ms: float
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    top_k: int
    passed: int
    highest_rerank_score: float = 0.0
    cache_hit: bool = False
    embedding_provider: str
    reranker_provider: str
    llm_provider: str
    candidates: list[RerankCandidateDebug] = Field(default_factory=list)
