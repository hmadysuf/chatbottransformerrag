"""End-to-end & unit tests for RAG AI Knowledge Assistant (Fase 5.1 & 5.2)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.ingestor import SemanticChunker, TextExtractor


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        gemini_api_key="",
        embedding_provider="local",
        reranker_provider="hybrid",
        qdrant_url="",
        qdrant_path=str(tmp_path / "qdrant"),
        qdrant_collection="test_rag_collection",
        upload_dir=str(tmp_path / "uploads"),
        metadata_file=str(tmp_path / "docs_meta.json"),
        chat_history_file=str(tmp_path / "chat_sessions.json"),
        cache_enabled=True,
    )


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        evt_name = "message"
        data_str = ""
        for line in block.split("\n"):
            if line.startswith("event:"):
                evt_name = line.slice(6).strip() if hasattr(line, "slice") else line[6:].strip()
            elif line.startswith("data:"):
                data_str += line[5:].strip()
        if data_str:
            events.append((evt_name, json.loads(data_str)))
    return events


def test_semantic_chunker_bounds_and_overlap() -> None:
    # Build ~900 words of realistic sentences
    sentence = (
        "Arsitektur Transformer menggunakan mekanisme Multi-Head Attention dan indeks graf HNSW "
        "untuk mempercepat pencarian semantik pada Basis Pengetahuan berskala besar secara akurat. "
    )
    long_text = " ".join([sentence] * 42)
    segments = [
        {"page": "Hal. 1", "text": long_text[: len(long_text) // 2]},
        {"page": "Hal. 2", "text": long_text[len(long_text) // 2 :]},
    ]

    chunker = SemanticChunker(min_words=200, target_words=350, max_words=500, overlap_ratio=0.15)
    chunks = chunker.chunk_segments(segments)

    assert len(chunks) >= 2
    for ch in chunks:
        assert 150 <= ch["word_count"] <= 500
        assert ch["page"]
        assert ch["chunk_id"].startswith("chunk_")


def test_multiformat_docx_and_md_extraction() -> None:
    # 1. DOCX extraction
    doc = DocxDocument()
    doc.add_paragraph("Kebijakan Enkripsi AES-256 wajib diterapkan pada penyimpanan dokumen internal.")
    doc.add_paragraph("Komunikasi antara frontend statis dan backend FastAPI dilindungi oleh TLS 1.3.")
    buf = io.BytesIO()
    doc.save(buf)
    docx_segments = TextExtractor.extract("keamanan.docx", buf.getvalue())
    assert len(docx_segments) == 1
    assert "AES-256" in docx_segments[0]["text"]

    # 2. Markdown extraction with headings
    md_bytes = b"# Bab 1 Pengantar\nTeks pengantar sistem RAG.\n\n## Bab 2 Reranker\nPenjelasan Cross-Encoder."
    md_segments = TextExtractor.extract("catatan.md", md_bytes)
    assert len(md_segments) == 2
    assert "Bab 1" in md_segments[0]["page"]
    assert "Bab 2" in md_segments[1]["page"]


def test_document_upload_list_preview_reindex_and_delete(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    client = TestClient(app)

    # Initial health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Upload a DOCX document
    doc = DocxDocument()
    doc.add_paragraph(
        "Bi-Encoder memproses kueri dan dokumen secara terpisah untuk menghasilkan vektor semantik "
        "pada indeks HNSW sehingga pencarian berlangsung dalam milidetik. " * 12
    )
    buf = io.BytesIO()
    doc.save(buf)

    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("Arsitektur_Uji.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert upload_res.status_code == 200
    uploaded = upload_res.json()["document"]
    doc_id = uploaded["id"]
    assert uploaded["chunks"] >= 1

    # List documents
    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    list_data = list_res.json()
    assert list_data["total_documents"] == 1
    assert list_data["total_vectors"] == uploaded["chunks"]

    # Preview & download
    preview_res = client.get(f"/api/documents/{doc_id}/preview")
    assert preview_res.status_code == 200
    assert len(preview_res.json()["segments"]) >= 1

    dl_res = client.get(f"/api/documents/{doc_id}/download")
    assert dl_res.status_code == 200
    assert len(dl_res.content) > 0

    # Reindex
    reindex_res = client.post(f"/api/documents/{doc_id}/reindex")
    assert reindex_res.status_code == 200
    assert reindex_res.json()["document"]["chunks"] == uploaded["chunks"]

    # Delete and verify vectors removed from Qdrant
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert del_res.json()["removed_vectors"] == uploaded["chunks"]

    list_after = client.get("/api/documents").json()
    assert list_after["total_documents"] == 0
    assert list_after["total_vectors"] == 0


def test_chat_sse_citations_guardrail_and_cache(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    client = TestClient(app)

    # Seed sample documents into real Qdrant HNSW
    seed_res = client.post("/api/documents/seed")
    assert seed_res.status_code == 200
    assert seed_res.json()["seeded"] == 3
    assert seed_res.json()["total_vectors"] >= 3

    # 1. In-domain query -> should pass threshold, cite [1], and return telemetry
    in_domain_query = "Bagaimana perbedaan Bi-Encoder dan Cross-Encoder dalam pipeline RAG?"
    chat_res = client.post(
        "/api/chat",
        json={
            "query": in_domain_query,
            "strict_mode": True,
            "threshold": 0.65,
        },
    )
    assert chat_res.status_code == 200
    events = _parse_sse(chat_res.text)
    event_names = [e[0] for e in events]
    assert "stage" in event_names
    assert "metadata" in event_names
    assert "token" in event_names
    assert "done" in event_names

    meta = next(data for name, data in events if name == "metadata")
    done = next(data for name, data in events if name == "done")
    assert meta["is_refusal"] is False
    assert len(meta["citations"]) >= 1
    assert meta["telemetry"]["hnsw_latency_ms"] >= 0
    assert meta["telemetry"]["rerank_latency_ms"] >= 0
    assert meta["telemetry"]["cache_hit"] is False
    assert "[1]" in done["full_text"]

    # 2. Repeated identical query -> should hit cache
    cached_res = client.post(
        "/api/chat",
        json={
            "query": in_domain_query,
            "strict_mode": True,
            "threshold": 0.65,
        },
    )
    assert cached_res.status_code == 200
    cached_events = _parse_sse(cached_res.text)
    cached_meta = next(data for name, data in cached_events if name == "metadata")
    assert cached_meta["telemetry"]["cache_hit"] is True

    # 3. Second in-domain query (Security policy)
    sec_res = client.post(
        "/api/chat",
        json={
            "query": "Bagaimana prosedur keamanan data dan enkripsi dokumen di sistem ini?",
            "strict_mode": True,
            "threshold": 0.65,
        },
    )
    assert sec_res.status_code == 200
    sec_events = _parse_sse(sec_res.text)
    sec_meta = next(data for name, data in sec_events if name == "metadata")
    assert sec_meta["is_refusal"] is False
    assert any("Kebijakan_Keamanan_Data" in c["doc_name"] for c in sec_meta["citations"])

    # 4. Out-of-domain query -> Strict Context Guardrail must refuse
    ood_res = client.post(
        "/api/chat",
        json={
            "query": "Berapa harga tiket pesawat Jakarta ke Tokyo bulan depan?",
            "strict_mode": True,
            "threshold": 0.65,
        },
    )
    assert ood_res.status_code == 200
    ood_events = _parse_sse(ood_res.text)
    ood_meta = next(data for name, data in ood_events if name == "metadata")
    ood_done = next(data for name, data in ood_events if name == "done")
    assert ood_meta["is_refusal"] is True
    assert ood_meta["citations"] == []
    assert "Strict Context Mode" in ood_done["full_text"]


def test_chat_sessions_persist_across_app_restart_and_can_be_deleted(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    client_id = "123e4567-e89b-12d3-a456-426614174000"
    client_headers = {"X-Chat-Client-ID": client_id}
    session = {
        "id": "session-test_123",
        "title": "Riwayat Uji",
        "time": "Baru saja",
        "updated_at": "2026-12-11T12:00:00.000Z",
        "messages": [
            {"id": "msg-1", "role": "user", "text": "Apa itu RAG?"},
            {"id": "msg-2", "role": "assistant", "text": "Retrieval-Augmented Generation."},
        ],
        "activeCitations": [],
        "telemetry": {},
    }

    first_client = TestClient(create_app(settings))
    save_res = first_client.put(
        f"/api/chat/sessions/{session['id']}",
        json=session,
        headers=client_headers,
    )
    assert save_res.status_code == 200

    restarted_client = TestClient(create_app(settings))
    list_res = restarted_client.get("/api/chat/sessions", headers=client_headers)
    assert list_res.status_code == 200
    assert list_res.json()["sessions"] == [session]

    other_client_headers = {"X-Chat-Client-ID": "123e4567-e89b-12d3-a456-426614174001"}
    assert restarted_client.get("/api/chat/sessions", headers=other_client_headers).json()["sessions"] == []

    delete_res = restarted_client.delete(
        f"/api/chat/sessions/{session['id']}",
        headers=client_headers,
    )
    assert delete_res.status_code == 200
    assert delete_res.json()["deleted"] is True
    assert restarted_client.get("/api/chat/sessions", headers=client_headers).json()["sessions"] == []


def test_chat_session_id_must_match_url(tmp_path: Path) -> None:
    client = TestClient(create_app(_make_test_settings(tmp_path)))
    response = client.put(
        "/api/chat/sessions/session-url",
        json={"id": "session-body", "title": "Mismatch", "time": "Baru saja"},
        headers={"X-Chat-Client-ID": "123e4567-e89b-12d3-a456-426614174000"},
    )
    assert response.status_code == 400


def test_document_mutations_require_admin_key_when_configured(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path).model_copy(update={"admin_api_key": "test-admin-key"})
    client = TestClient(create_app(settings))

    missing_key = client.post(
        "/api/documents/upload",
        files={"file": ("dokumen.txt", b"data", "text/plain")},
    )
    wrong_key = client.post(
        "/api/documents/upload",
        files={"file": ("dokumen.txt", b"data", "text/plain")},
        headers={"X-Admin-Key": "wrong-key"},
    )
    assert missing_key.status_code == 401
    assert wrong_key.status_code == 401

    authorized = client.post(
        "/api/documents/upload",
        files={"file": ("dokumen.txt", b"", "text/plain")},
        headers={"X-Admin-Key": "test-admin-key"},
    )
    assert authorized.status_code == 400
    assert authorized.json()["detail"] == "File yang diunggah kosong."


def test_production_requires_admin_key_configuration(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path).model_copy(update={"environment": "production"})
    client = TestClient(create_app(settings))
    response = client.post(
        "/api/documents/upload",
        files={"file": ("dokumen.txt", b"data", "text/plain")},
    )
    assert response.status_code == 503


def test_document_upload_enforces_configured_size_limit(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path).model_copy(
        update={"admin_api_key": "test-admin-key", "max_upload_size_bytes": 3}
    )
    client = TestClient(create_app(settings))
    response = client.post(
        "/api/documents/upload",
        files={"file": ("dokumen.txt", b"four", "text/plain")},
        headers={"X-Admin-Key": "test-admin-key"},
    )
    assert response.status_code == 413
