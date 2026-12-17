"""FastAPI Backend Orchestrator for RAG AI Knowledge Assistant."""

from __future__ import annotations

import time
import uuid
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import Settings, get_settings
from app.models.schemas import (
    ChatSessionData,
    ChatRequest,
    DeleteDocumentResponse,
    DocumentListResponse,
    UploadDocumentResponse,
)
from app.services.cache import TTLCache
from app.services.chat_history import ChatHistoryStorageService
from app.services.generator import GeneratorService, format_sse
from app.services.ingestor import BiEncoderService, DocumentIngestor, TextExtractor
from app.services.reranker import CrossEncoderRerankerService
from app.services.retriever import DenseRetrieverService
from app.services.sample_data import SAMPLE_DOCUMENTS
from app.services.storage import DocumentStorageService
from app.services.vector_store import VectorStoreService


class RAGContainer:
    """Holds initialized pipeline services for clean dependency access and testing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cache = TTLCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
            enabled=settings.cache_enabled,
        )
        self.storage = DocumentStorageService(settings)
        self.embedder = BiEncoderService(settings, cache=self.cache)
        self.vector_store = VectorStoreService(settings, vector_dim=self.embedder.dim)
        self.ingestor = DocumentIngestor(
            settings=settings,
            embedder=self.embedder,
            vector_store=self.vector_store,
            storage=self.storage,
        )
        self.retriever = DenseRetrieverService(embedder=self.embedder, vector_store=self.vector_store)
        self.reranker = CrossEncoderRerankerService(settings)
        self.generator = GeneratorService(settings)


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    chat_history = ChatHistoryStorageService(settings.chat_history_path)

    def _get_rag(target_app: FastAPI) -> RAGContainer:
        if getattr(target_app.state, "rag", None) is None:
            target_app.state.rag = RAGContainer(settings)
        return target_app.state.rag

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rag = _get_rag(app)
        yield
        try:
            rag.vector_store.client.close()
        except Exception:
            pass

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Backend FastAPI untuk RAG AI Knowledge Assistant (HNSW + Bi-Encoder + Cross-Encoder + Gemini SSE)",
        lifespan=lifespan,
    )
    app.state.rag = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=settings.cors_origin_list != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health_check() -> dict[str, Any]:
        rag = _get_rag(app)
        docs = rag.storage.list_documents()
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "vector_db": {
                "backend": rag.vector_store.backend_mode,
                "collection": rag.vector_store.collection_name,
                "total_vectors": rag.vector_store.total_vectors(),
                "embedding_dim": rag.embedder.dim,
                "hnsw_m": settings.hnsw_m,
                "hnsw_ef_construct": settings.hnsw_ef_construct,
            },
            "models": {
                "bi_encoder": rag.embedder.model_name,
                "bi_encoder_provider": rag.embedder.provider_name,
                "cross_encoder": rag.reranker.model_name,
                "cross_encoder_provider": rag.reranker.provider_name,
                "llm": settings.gemini_model if settings.gemini_api_key else "local-grounded-synthesizer",
                "llm_provider": rag.generator.provider_name,
            },
            "documents_count": len(docs),
            "cache": rag.cache.stats(),
        }

    @app.get("/api/chat/sessions")
    async def list_chat_sessions(
        x_chat_client_id: str = Header(..., alias="X-Chat-Client-ID"),
    ) -> dict[str, Any]:
        client_id = _validate_chat_client_id(x_chat_client_id)
        return {"sessions": chat_history.list_sessions(client_id)}

    @app.put("/api/chat/sessions/{session_id}")
    async def save_chat_session(
        session_id: str,
        session: ChatSessionData,
        x_chat_client_id: str = Header(..., alias="X-Chat-Client-ID"),
    ) -> dict[str, Any]:
        if session.id != session_id:
            raise HTTPException(status_code=400, detail="ID sesi pada URL dan isi data tidak cocok.")
        client_id = _validate_chat_client_id(x_chat_client_id)
        data = session.model_dump(by_alias=True)
        chat_history.save_session(client_id, data)
        return {"session": data}

    @app.delete("/api/chat/sessions/{session_id}")
    async def delete_chat_session(
        session_id: str,
        x_chat_client_id: str = Header(..., alias="X-Chat-Client-ID"),
    ) -> dict[str, Any]:
        client_id = _validate_chat_client_id(x_chat_client_id)
        return {
            "deleted": chat_history.delete_session(client_id, session_id),
            "session_id": session_id,
        }

    @app.get("/api/documents", response_model=DocumentListResponse)
    async def list_documents() -> DocumentListResponse:
        rag = _get_rag(app)
        docs = rag.storage.list_documents()
        total_vectors = rag.vector_store.total_vectors()
        if total_vectors == 0 and docs:
            total_vectors = sum(d.chunks for d in docs)
        return DocumentListResponse(
            documents=docs,
            total_documents=len(docs),
            total_vectors=total_vectors,
            embedding_dim=rag.embedder.dim,
            index_type="Qdrant HNSW O(log N)",
            hnsw_m=settings.hnsw_m,
            hnsw_ef_construct=settings.hnsw_ef_construct,
        )

    @app.post("/api/documents/upload", response_model=UploadDocumentResponse)
    async def upload_document(
        file: UploadFile = File(...),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> UploadDocumentResponse:
        _require_admin_key(settings, x_admin_key)
        rag = _get_rag(app)
        filename = file.filename or "dokumen.txt"
        content = await file.read(settings.max_upload_size_bytes + 1)
        if len(content) > settings.max_upload_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Ukuran dokumen melebihi batas {settings.max_upload_size_bytes // (1024 * 1024)} MB.",
            )
        if not content:
            raise HTTPException(status_code=400, detail="File yang diunggah kosong.")

        doc_id = f"doc-{uuid.uuid4().hex[:10]}"
        uploaded_at = datetime.now().strftime("%Y-%m-%d %H:%M")

        try:
            doc_info, metrics = rag.ingestor.ingest_bytes(
                doc_id=doc_id,
                filename=filename,
                content=content,
                uploaded_at=uploaded_at,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal memproses dokumen: {exc}") from exc

        rag.cache.clear()
        return UploadDocumentResponse(
            document=doc_info,
            indexing_metrics=metrics,
            message=f'Dokumen "{filename}" berhasil diekstrak dan diindeks ({doc_info.chunks} vektor HNSW).',
        )

    @app.post("/api/documents/seed")
    async def seed_sample_documents(
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> dict[str, Any]:
        _require_admin_key(settings, x_admin_key)
        rag = _get_rag(app)
        existing_names = {d.name for d in rag.storage.list_documents()}
        created = []

        for filename, content in SAMPLE_DOCUMENTS:
            if filename in existing_names:
                continue
            doc_id = f"doc-{uuid.uuid4().hex[:10]}"
            uploaded_at = datetime.now().strftime("%Y-%m-%d %H:%M")
            doc_info, _ = rag.ingestor.ingest_bytes(
                doc_id=doc_id,
                filename=filename,
                content=content,
                uploaded_at=uploaded_at,
            )
            created.append(doc_info)

        if created:
            rag.cache.clear()

        docs = rag.storage.list_documents()
        return {
            "seeded": len(created),
            "total_documents": len(docs),
            "total_vectors": rag.vector_store.total_vectors(),
            "documents": [d.model_dump() for d in created],
            "message": (
                f"{len(created)} dokumen contoh berhasil diindeks ke Qdrant HNSW."
                if created
                else "Seluruh dokumen contoh sudah tersedia di Basis Pengetahuan."
            ),
        }

    @app.post("/api/documents/{doc_id}/reindex")
    async def reindex_document(
        doc_id: str,
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> UploadDocumentResponse:
        _require_admin_key(settings, x_admin_key)
        rag = _get_rag(app)
        existing = rag.storage.get_document(doc_id)
        file_path = rag.storage.get_file_path(doc_id)
        if not existing or not file_path:
            raise HTTPException(status_code=404, detail=f"Dokumen '{doc_id}' tidak ditemukan.")

        content = file_path.read_bytes()
        rag.vector_store.delete_document(doc_id)
        uploaded_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        doc_info, metrics = rag.ingestor.ingest_bytes(
            doc_id=doc_id,
            filename=existing.name,
            content=content,
            uploaded_at=uploaded_at,
        )
        rag.cache.clear()
        return UploadDocumentResponse(
            document=doc_info,
            indexing_metrics=metrics,
            message=f'Indeks HNSW untuk "{existing.name}" berhasil diperbarui ({doc_info.chunks} vektor).',
        )

    @app.get("/api/documents/{doc_id}/download")
    async def download_document(doc_id: str) -> FileResponse:
        rag = _get_rag(app)
        doc = rag.storage.get_document(doc_id)
        file_path = rag.storage.get_file_path(doc_id)
        if not doc or not file_path:
            raise HTTPException(status_code=404, detail=f"Dokumen '{doc_id}' tidak ditemukan.")
        return FileResponse(path=file_path, filename=doc.name, media_type="application/octet-stream")

    @app.get("/api/documents/{doc_id}/preview")
    async def preview_document(doc_id: str) -> JSONResponse:
        rag = _get_rag(app)
        doc = rag.storage.get_document(doc_id)
        file_path = rag.storage.get_file_path(doc_id)
        if not doc or not file_path:
            raise HTTPException(status_code=404, detail=f"Dokumen '{doc_id}' tidak ditemukan.")

        segments = TextExtractor.extract(doc.name, file_path.read_bytes())
        return JSONResponse(
            {
                "document": doc.model_dump(),
                "segments": segments[:15],
                "total_segments": len(segments),
            }
        )

    @app.delete("/api/documents/{doc_id}", response_model=DeleteDocumentResponse)
    async def delete_document(
        doc_id: str,
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> DeleteDocumentResponse:
        _require_admin_key(settings, x_admin_key)
        rag = _get_rag(app)
        removed_vectors = rag.vector_store.delete_document(doc_id)
        deleted = rag.storage.delete_document(doc_id)
        if not deleted and removed_vectors == 0:
            raise HTTPException(status_code=404, detail=f"Dokumen '{doc_id}' tidak ditemukan.")

        rag.cache.clear()
        return DeleteDocumentResponse(
            deleted=True,
            document_id=doc_id,
            removed_vectors=removed_vectors,
            message=f"Dokumen dan {removed_vectors} vektor HNSW terkait berhasil dihapus.",
        )

    @app.post("/api/chat")
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        rag = _get_rag(app)
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

        async def event_stream():
            t_req_start = time.perf_counter()

            # Check response cache for identical query + threshold + strict_mode
            cache_key = TTLCache.make_key(
                "chat",
                query.lower(),
                round(request.threshold, 2),
                request.strict_mode,
                request.top_k,
                request.top_n,
                rag.vector_store.total_vectors(),
            )
            cached_payload = rag.cache.get(cache_key)
            if cached_payload is not None:
                yield format_sse("stage", {"stage": 1, "status": "done", "label": "Bi-Encoder HNSW Search (Cached)"})
                yield format_sse("stage", {"stage": 2, "status": "done", "label": "Cross-Encoder Reranking (Cached)"})
                yield format_sse("stage", {"stage": 3, "status": "active", "label": "Decoder-Only Synthesis"})

                telemetry_dict = dict(cached_payload["telemetry"])
                telemetry_dict["cache_hit"] = True
                telemetry_dict["total_latency_ms"] = round((time.perf_counter() - t_req_start) * 1000.0, 2)

                yield format_sse(
                    "metadata",
                    {
                        "citations": cached_payload["citations"],
                        "telemetry": telemetry_dict,
                        "is_refusal": cached_payload["is_refusal"],
                        "model": rag.generator.provider_name,
                    },
                )
                for chunk_tok in rag.generator._chunk_for_stream(cached_payload["full_text"]):
                    yield format_sse("token", {"text": chunk_tok})
                yield format_sse("stage", {"stage": 3, "status": "done", "label": "Selesai"})
                yield format_sse(
                    "done",
                    {
                        "full_text": cached_payload["full_text"],
                        "total_latency_ms": telemetry_dict["total_latency_ms"],
                        "cache_hit": True,
                    },
                )
                return

            # Stage 1: Dense Retrieval (Bi-Encoder + Qdrant HNSW)
            yield format_sse("stage", {"stage": 1, "status": "active", "label": "1. Bi-Encoder HNSW Search"})
            candidates, hnsw_ms = rag.retriever.retrieve(query=query, top_k=request.top_k)
            yield format_sse(
                "stage",
                {"stage": 1, "status": "done", "label": f"1. Bi-Encoder HNSW Search ({hnsw_ms:.1f} ms)"},
            )

            # Stage 2: Cross-Encoder Reranking
            yield format_sse("stage", {"stage": 2, "status": "active", "label": "2. Cross-Encoder Reranking"})
            passed_chunks, all_ranked, rerank_ms = rag.reranker.rerank(
                query=query,
                candidates=candidates,
                threshold=request.threshold,
                top_n=request.top_n,
            )
            citations = rag.generator.build_citations(passed_chunks)
            yield format_sse(
                "stage",
                {"stage": 2, "status": "done", "label": f"2. Cross-Encoder Reranking ({rerank_ms:.1f} ms)"},
            )

            # Stage 3: Decoder-Only Synthesis & Anti-Hallucination Guardrail
            yield format_sse("stage", {"stage": 3, "status": "active", "label": "3. Decoder-Only Synthesis"})

            total_docs = len(rag.storage.list_documents())
            highest_score = max((c.rerank_score for c in all_ranked), default=0.0)
            is_refusal = bool(request.strict_mode and len(citations) == 0)

            telemetry = rag.generator.build_telemetry(
                hnsw_latency_ms=hnsw_ms,
                rerank_latency_ms=rerank_ms,
                llm_latency_ms=0.0,
                total_latency_ms=round((time.perf_counter() - t_req_start) * 1000.0, 2),
                top_k=request.top_k,
                passed_count=len(citations),
                all_ranked=all_ranked,
                cache_hit=False,
                embedding_provider=rag.embedder.model_name,
                reranker_provider=rag.reranker.model_name,
                llm_provider=rag.generator.provider_name,
            )

            yield format_sse(
                "metadata",
                {
                    "citations": [c.model_dump() for c in citations],
                    "telemetry": telemetry.model_dump(),
                    "is_refusal": is_refusal,
                    "model": rag.generator.provider_name,
                },
            )

            t_llm_start = time.perf_counter()
            collected: list[str] = []

            if is_refusal:
                refusal_text = rag.generator.build_refusal_message(
                    query=query,
                    highest_score=highest_score,
                    threshold=request.threshold,
                    total_docs=total_docs,
                )
                for piece in rag.generator._chunk_for_stream(refusal_text):
                    collected.append(piece)
                    yield format_sse("token", {"text": piece})
            else:
                async for piece in rag.generator.stream_answer(
                    query=query,
                    citations=citations,
                    strict_mode=request.strict_mode,
                    history=request.history,
                ):
                    collected.append(piece)
                    yield format_sse("token", {"text": piece})

            full_text = "".join(collected).strip()
            llm_ms = round((time.perf_counter() - t_llm_start) * 1000.0, 2)
            total_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)

            telemetry_final = telemetry.model_copy(
                update={"llm_latency_ms": llm_ms, "total_latency_ms": total_ms}
            )

            if full_text:
                rag.cache.set(
                    cache_key,
                    {
                        "citations": [c.model_dump() for c in citations],
                        "telemetry": telemetry_final.model_dump(),
                        "is_refusal": is_refusal,
                        "full_text": full_text,
                    },
                )

            yield format_sse("stage", {"stage": 3, "status": "done", "label": "3. Decoder-Only Synthesis"})
            yield format_sse(
                "done",
                {
                    "full_text": full_text,
                    "telemetry": telemetry_final.model_dump(),
                    "total_latency_ms": total_ms,
                    "cache_hit": False,
                },
            )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Serve static frontend SPA if directory exists (for unified local & HF Spaces preview)
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


def _validate_chat_client_id(client_id: str) -> str:
    try:
        return str(uuid.UUID(client_id))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail="ID browser chat tidak valid.") from exc


def _require_admin_key(settings: Settings, candidate: str | None) -> None:
    if not settings.admin_api_key:
        if settings.environment == "production":
            raise HTTPException(status_code=503, detail="ADMIN_API_KEY belum dikonfigurasi.")
        return
    if candidate is None or not secrets.compare_digest(candidate, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Kunci admin tidak valid.")


app = create_app()
