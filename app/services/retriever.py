"""Stage 1: Dense Retrieval Service via Bi-Encoder + Qdrant HNSW."""

from __future__ import annotations

from app.services.ingestor import BiEncoderService
from app.services.vector_store import RetrievedChunk, VectorStoreService


class DenseRetrieverService:
    """Converts query into semantic vector and retrieves Top-K candidates from HNSW."""

    def __init__(self, embedder: BiEncoderService, vector_store: VectorStoreService) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 15) -> tuple[list[RetrievedChunk], float]:
        query_vector = self.embedder.embed_query(query)
        candidates, hnsw_latency_ms = self.vector_store.search(query_vector=query_vector, top_k=top_k)
        return candidates, hnsw_latency_ms
