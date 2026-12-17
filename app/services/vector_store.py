"""Vector Database service powered by Qdrant (Cloud or Local Persistent HNSW)."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import Settings


@dataclass
class RetrievedChunk:
    doc_id: str
    doc_name: str
    page: str
    chunk_id: str
    text: str
    bi_score: float
    initial_rank: int


class VectorStoreService:
    """Manages Qdrant HNSW collection, upserts, Top-K search, and document deletion."""

    def __init__(self, settings: Settings, vector_dim: Optional[int] = None) -> None:
        self.settings = settings
        self.collection_name = settings.qdrant_collection
        self.vector_dim = vector_dim or settings.embedding_dim

        if settings.qdrant_url:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=30,
            )
            self.backend_mode = "qdrant_cloud"
        elif settings.qdrant_path == ":memory:":
            self.client = QdrantClient(":memory:")
            self.backend_mode = "qdrant_memory"
        else:
            qpath = Path(settings.qdrant_path)
            qpath.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(qpath))
            self.backend_mode = "qdrant_local"

        self.ensure_collection(self.vector_dim)

    def ensure_collection(self, vector_dim: int) -> None:
        """Create Qdrant collection with Cosine distance and HNSW (m=16, ef_construct=100)."""
        self.vector_dim = vector_dim
        collections = self.client.get_collections().collections
        existing = next((c for c in collections if c.name == self.collection_name), None)

        if existing is not None:
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_dim = getattr(vectors_cfg, "size", None)
            if existing_dim and existing_dim != vector_dim:
                # Recreate if embedding model dimension changed while empty, else adapt vector_dim
                point_count = info.points_count or 0
                if point_count == 0:
                    self.client.delete_collection(self.collection_name)
                else:
                    self.vector_dim = existing_dim
                    return
            else:
                return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_dim,
                distance=qmodels.Distance.COSINE,
            ),
            hnsw_config=qmodels.HnswConfigDiff(
                m=self.settings.hnsw_m,
                ef_construct=self.settings.hnsw_ef_construct,
            ),
        )

    @staticmethod
    def _point_id(doc_id: str, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_id}"))

    def upsert_chunks(
        self,
        doc_id: str,
        doc_name: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> int:
        """Upsert chunk vectors and metadata payload into Qdrant HNSW index."""
        if not chunks:
            return 0

        self.ensure_collection(len(vectors[0]))

        points = []
        for chunk, vec in zip(chunks, vectors):
            points.append(
                qmodels.PointStruct(
                    id=self._point_id(doc_id, chunk["chunk_id"]),
                    vector=vec,
                    payload={
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "page": chunk["page"],
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["chunk_index"],
                        "word_count": chunk["word_count"],
                        "text": chunk["text"],
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def search(self, query_vector: list[float], top_k: int = 15) -> tuple[list[RetrievedChunk], float]:
        """Run Cosine Similarity search over Qdrant HNSW index and measure latency in ms."""
        t0 = time.perf_counter()

        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            score = float(hit.score) if hit.score is not None else 0.0
            # Clamp cosine score into [0.0, 1.0] for display consistency
            normalized_score = max(0.0, min(1.0, score))
            results.append(
                RetrievedChunk(
                    doc_id=str(payload.get("doc_id", "")),
                    doc_name=str(payload.get("doc_name", "Unknown")),
                    page=str(payload.get("page", "Hal. 1")),
                    chunk_id=str(payload.get("chunk_id", f"chunk_{rank:03d}")),
                    text=str(payload.get("text", "")),
                    bi_score=round(normalized_score, 4),
                    initial_rank=rank,
                )
            )

        return results, latency_ms

    def delete_document(self, doc_id: str) -> int:
        """Delete all vectors belonging to `doc_id` from Qdrant."""
        doc_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=doc_id),
                )
            ]
        )
        count_res = self.client.count(
            collection_name=self.collection_name,
            count_filter=doc_filter,
            exact=True,
        )
        removed = int(count_res.count or 0)
        if removed > 0:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(filter=doc_filter),
                wait=True,
            )
        return removed

    def total_vectors(self) -> int:
        try:
            info = self.client.get_collection(self.collection_name)
            return int(info.points_count or 0)
        except Exception:
            return 0
