"""Stage 3: Decoder-Only LLM Generation & Strict Context Guardrail with SSE Streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

from app.core.config import Settings
from app.models.schemas import (
    ChatMessageInput,
    CitationItem,
    RerankCandidateDebug,
    TelemetryInfo,
)
from app.services.reranker import RerankedChunk

STRICT_SYSTEM_PROMPT = """Anda adalah Asisten Pengetahuan AI berbasis arsitektur RAG (Retrieval-Augmented Generation).
ATURAN KETAT (STRICT CONTEXT MODE):
1. Anda HANYA BOLEH menjawab menggunakan fakta yang tertulis secara eksplisit pada bagian KONTEKS REFERENSI di bawah ini.
2. JANGAN menggunakan pengetahuan umum atau asumsi di luar KONTEKS REFERENSI.
3. Setiap klaim penting WAJIB menyertakan sitasi inline dengan format [1], [2], [3] sesuai nomor referensi yang digunakan.
4. Jika KONTEKS REFERENSI tidak cukup untuk menjawab pertanyaan, katakan dengan jujur bahwa informasi tersebut tidak tersedia di dalam dokumen yang terindeks.
5. Gunakan bahasa Indonesia yang jelas, terstruktur, ringkas, dan akurat."""

FLEXIBLE_SYSTEM_PROMPT = """Anda adalah Asisten Pengetahuan AI berbasis arsitektur RAG.
Prioritaskan fakta dari KONTEKS REFERENSI beserta sitasi inline [1], [2], [3] jika tersedia.
Jika tidak ada konteks dokumen yang relevan, Anda diperbolehkan menjawab menggunakan pengetahuan umum secara jelas dengan memberi catatan bahwa jawaban tidak berasal dari dokumen internal."""


class GeneratorService:
    """Synthesizes grounded answers with inline citations and anti-hallucination guardrails."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._genai_client = None

    @property
    def provider_name(self) -> str:
        return self.settings.gemini_model if self.settings.gemini_api_key else "local-grounded-synthesizer"

    def _get_genai_client(self):
        if self._genai_client is None:
            from google import genai

            self._genai_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._genai_client

    @staticmethod
    def build_citations(passed_chunks: list[RerankedChunk]) -> list[CitationItem]:
        citations: list[CitationItem] = []
        for idx, chunk in enumerate(passed_chunks, start=1):
            citations.append(
                CitationItem(
                    id=idx,
                    doc_id=chunk.doc_id,
                    doc_name=chunk.doc_name,
                    page=chunk.page,
                    chunk_id=chunk.chunk_id,
                    bi_score=round(chunk.bi_score, 4),
                    rerank_score=round(chunk.rerank_score, 4),
                    initial_rank=chunk.initial_rank,
                    final_rank=chunk.final_rank,
                    excerpt=chunk.text,
                    download_url=f"/api/documents/{chunk.doc_id}/download",
                )
            )
        return citations

    @staticmethod
    def build_telemetry(
        hnsw_latency_ms: float,
        rerank_latency_ms: float,
        llm_latency_ms: float,
        total_latency_ms: float,
        top_k: int,
        passed_count: int,
        all_ranked: list[RerankedChunk],
        cache_hit: bool,
        embedding_provider: str,
        reranker_provider: str,
        llm_provider: str,
    ) -> TelemetryInfo:
        highest = max((c.rerank_score for c in all_ranked), default=0.0)
        candidates_debug = [
            RerankCandidateDebug(
                chunk_id=c.chunk_id,
                doc_name=c.doc_name,
                page=c.page,
                bi_score=round(c.bi_score, 4),
                rerank_score=round(c.rerank_score, 4),
                initial_rank=c.initial_rank,
                final_rank=c.final_rank,
                passed=c.passed,
            )
            for c in all_ranked[:10]
        ]
        return TelemetryInfo(
            hnsw_latency_ms=hnsw_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            llm_latency_ms=llm_latency_ms,
            total_latency_ms=total_latency_ms,
            top_k=top_k,
            passed=passed_count,
            highest_rerank_score=round(highest, 4),
            cache_hit=cache_hit,
            embedding_provider=embedding_provider,
            reranker_provider=reranker_provider,
            llm_provider=llm_provider,
            candidates=candidates_debug,
        )

    @staticmethod
    def build_refusal_message(query: str, highest_score: float, threshold: float, total_docs: int) -> str:
        if total_docs == 0:
            return (
                "Basis Pengetahuan saat ini masih kosong (0 dokumen terindeks). "
                "Silakan unggah dokumen referensi (PDF, DOCX, TXT, atau MD) terlebih dahulu "
                "atau klik **Muat Dokumen Contoh** agar sistem dapat mencari jawaban terverifikasi."
            )
        return (
            f'Maaf, informasi mengenai **"{query}"** tidak ditemukan secara relevan di dalam '
            f"Basis Pengetahuan yang terindeks saat ini (skor relevansi tertinggi *Cross-Encoder* "
            f"hanya `{highest_score:.2f}`, di bawah ambang batas `{threshold:.2f}`).\n\n"
            "Karena **Strict Context Mode (Anti-Halusinasi)** sedang aktif, saya tidak menggunakan "
            "pengetahuan umum di luar dokumen Anda. Silakan unggah dokumen yang relevan terlebih "
            "dahulu, turunkan *Threshold*, atau nonaktifkan *Strict Context* untuk jawaban umum."
        )

    @staticmethod
    def _build_context_prompt(
        query: str,
        citations: list[CitationItem],
        history: list[ChatMessageInput],
    ) -> str:
        ctx_blocks = []
        for c in citations:
            ctx_blocks.append(
                f"[{c.id}] Dokumen: {c.doc_name} | Lokasi: {c.page} | Chunk: {c.chunk_id} "
                f"(Skor Reranker: {c.rerank_score:.2f})\nIsi:\n{c.excerpt}"
            )
        context_section = "\n\n---\n\n".join(ctx_blocks) if ctx_blocks else "(Tidak ada konteks lolos ambang batas)"

        history_lines = []
        for msg in history[-4:]:
            speaker = "Pengguna" if msg.role == "user" else "Asisten"
            history_lines.append(f"{speaker}: {msg.text}")
        history_section = "\n".join(history_lines)

        parts = []
        if history_section:
            parts.append(f"RIWAYAT PERCAKAPAN SINGKAT:\n{history_section}")
        parts.append(f"KONTEKS REFERENSI:\n{context_section}")
        parts.append(f"PERTANYAAN PENGGUNA:\n{query}")
        return "\n\n".join(parts)

    async def stream_answer(
        self,
        query: str,
        citations: list[CitationItem],
        strict_mode: bool,
        history: list[ChatMessageInput],
    ) -> AsyncGenerator[str, None]:
        """Yields text chunks from Gemini API or grounded local synthesizer."""
        if self.settings.gemini_api_key:
            candidate_models = [self.settings.gemini_model]
            for fallback_model in ("gemini-3.5-flash-lite", "gemini-3.5-flash"):
                if fallback_model not in candidate_models:
                    candidate_models.append(fallback_model)

            last_exc: Exception | None = None
            for model_id in candidate_models:
                emitted_any = False
                try:
                    async for piece in self._stream_gemini(model_id, query, citations, strict_mode, history):
                        emitted_any = True
                        yield piece
                    return
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Gemini generation failed with model '%s': %s", model_id, exc)
                    if emitted_any:
                        return

            fallback = self._synthesize_local_grounded(
                query,
                citations,
                strict_mode,
                note=f"Gemini fallback ({type(last_exc).__name__}: {str(last_exc)[:160]})",
            )
            for token in self._chunk_for_stream(fallback):
                yield token
                await asyncio.sleep(0.015)
            return

        text = self._synthesize_local_grounded(query, citations, strict_mode)
        for token in self._chunk_for_stream(text):
            yield token
            await asyncio.sleep(0.015)

    async def _stream_gemini(
        self,
        model_id: str,
        query: str,
        citations: list[CitationItem],
        strict_mode: bool,
        history: list[ChatMessageInput],
    ) -> AsyncGenerator[str, None]:
        from google.genai import types

        client = self._get_genai_client()
        sys_instruction = STRICT_SYSTEM_PROMPT if strict_mode else FLEXIBLE_SYSTEM_PROMPT
        prompt = self._build_context_prompt(query, citations, history)

        config = types.GenerateContentConfig(
            system_instruction=sys_instruction,
            temperature=0.15 if strict_mode else 0.5,
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _worker():
            try:
                response_stream = client.models.generate_content_stream(
                    model=model_id,
                    contents=prompt,
                    config=config,
                )
                for chunk in response_stream:
                    txt = getattr(chunk, "text", None)
                    if txt:
                        loop.call_soon_threadsafe(queue.put_nowait, txt)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, _worker)
        while True:
            piece = await queue.get()
            if piece is None:
                break
            yield piece
        await task

    @staticmethod
    def _chunk_for_stream(text: str) -> list[str]:
        tokens = re.findall(r"\S+\s*", text)
        return tokens if tokens else [text]

    @staticmethod
    def _synthesize_local_grounded(
        query: str,
        citations: list[CitationItem],
        strict_mode: bool,
        note: str | None = None,
    ) -> str:
        """
        Extractive grounded synthesizer used when GEMINI_API_KEY is not configured.
        Extracts the most relevant sentences directly from the passed citations and attaches [1], [2], ...
        """
        if not citations:
            return (
                "*(Catatan: Strict Context Mode nonaktif dan belum ada konteks dokumen yang lolos ambang batas "
                "serta `GEMINI_API_KEY` belum dikonfigurasi pada `.env`.)*\n\n"
                f'Pertanyaan Anda mengenai **"{query}"** berada di luar cakupan dokumen Basis Pengetahuan saat ini. '
                "Silakan unggah dokumen yang relevan atau konfigurasi `GEMINI_API_KEY` untuk sintesis generatif penuh."
            )

        q_terms = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower())}
        bullets: list[str] = []

        for cit in citations:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cit.excerpt) if len(s.strip()) > 20]
            if not sentences:
                sentences = [cit.excerpt.strip()]

            # Pick up to 2 sentences from each citation with highest query overlap
            scored_sents = []
            for s in sentences:
                s_terms = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
                overlap = len(q_terms & s_terms)
                scored_sents.append((overlap, s))
            scored_sents.sort(key=lambda x: x[0], reverse=True)
            best_text = " ".join(s for _, s in scored_sents[:2])
            bullets.append(f"- **{cit.doc_name} ({cit.page}):** {best_text} [{cit.id}]")

        header = "Berdasarkan dokumen terindeks yang lolos penyaringan *Cross-Encoder*, berikut ringkasan jawaban terverifikasi:\n\n"
        footer = ""
        if note:
            footer = f"\n\n*(Mode sintesis lokal aktif: {note})*"
        return header + "\n\n".join(bullets) + footer


def format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
