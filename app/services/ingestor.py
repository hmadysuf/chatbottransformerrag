"""Offline Indexing Pipeline: multi-format text extraction, semantic chunking, and Bi-Encoder embedding."""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

import numpy as np
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.core.config import Settings
from app.services.cache import TTLCache


class TextExtractor:
    """Extracts text and page/section metadata from PDF, DOCX, TXT, and MD files."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    @classmethod
    def extract(cls, filename: str, content: bytes) -> list[dict[str, str]]:
        ext = Path(filename).suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Format file '{ext}' tidak didukung. Gunakan: PDF, DOCX, TXT, atau MD."
            )

        if ext == ".pdf":
            return cls._extract_pdf(content)
        if ext == ".docx":
            return cls._extract_docx(content)
        return cls._extract_text(content)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @classmethod
    def _extract_pdf(cls, content: bytes) -> list[dict[str, str]]:
        reader = PdfReader(io.BytesIO(content))
        segments: list[dict[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = cls._clean_text(raw_text)
            if cleaned:
                segments.append({"page": f"Hal. {idx}", "text": cleaned})
        return segments

    @classmethod
    def _extract_docx(cls, content: bytes) -> list[dict[str, str]]:
        doc = DocxDocument(io.BytesIO(content))
        blocks: list[str] = []
        for p in doc.paragraphs:
            t = p.text.strip()
            if t:
                blocks.append(t)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))

        return cls._group_blocks_into_sections(blocks)

    @classmethod
    def _extract_text(cls, content: bytes) -> list[dict[str, str]]:
        decoded = content.decode("utf-8", errors="replace")
        cleaned = cls._clean_text(decoded)
        if not cleaned:
            return []

        # Split Markdown sections by headings if present
        lines = cleaned.split("\n")
        sections: list[dict[str, str]] = []
        current_title = "Bagian 1"
        current_lines: list[str] = []
        section_idx = 1

        for line in lines:
            if re.match(r"^#{1,3}\s+.+", line):
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append({"page": current_title, "text": body})
                    current_lines = []
                heading_text = line.lstrip("#").strip()
                current_title = f"Bagian {section_idx}: {heading_text[:32]}"
                section_idx += 1
                current_lines.append(heading_text)
            else:
                current_lines.append(line)

        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append({"page": current_title, "text": body})

        if len(sections) <= 1 and len(cleaned.split()) > 450:
            return cls._group_blocks_into_sections(cleaned.split("\n\n"))

        return sections

    @staticmethod
    def _group_blocks_into_sections(blocks: list[str], words_per_section: int = 350) -> list[dict[str, str]]:
        segments: list[dict[str, str]] = []
        current: list[str] = []
        current_words = 0
        sec_idx = 1

        for block in blocks:
            w = len(block.split())
            if current and current_words + w > words_per_section:
                segments.append({"page": f"Bagian {sec_idx}", "text": "\n\n".join(current)})
                sec_idx += 1
                current = [block]
                current_words = w
            else:
                current.append(block)
                current_words += w

        if current:
            segments.append({"page": f"Bagian {sec_idx}", "text": "\n\n".join(current)})
        return segments


class SemanticChunker:
    """Recursive/sentence-aware text chunker producing 200-500 word chunks with 15% overlap."""

    def __init__(
        self,
        min_words: int = 200,
        target_words: int = 350,
        max_words: int = 500,
        overlap_ratio: float = 0.15,
    ) -> None:
        self.min_words = min_words
        self.target_words = target_words
        self.max_words = max_words
        self.overlap_ratio = overlap_ratio

    @staticmethod
    def _split_units(text: str) -> list[str]:
        """Split text into paragraph/sentence units without breaking words."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                s = sent.strip()
                if s:
                    units.append(s)
        return units

    def chunk_segments(self, segments: list[dict[str, str]]) -> list[dict[str, Any]]:
        if not segments:
            return []

        # Flatten units while preserving page attribution
        attributed_units: list[tuple[str, str]] = []
        for seg in segments:
            page = seg["page"]
            for unit in self._split_units(seg["text"]):
                words = unit.split()
                if len(words) <= self.max_words:
                    attributed_units.append((page, unit))
                else:
                    # Hard split extraordinarily long single sentence
                    for i in range(0, len(words), self.target_words):
                        attributed_units.append((page, " ".join(words[i : i + self.target_words])))

        if not attributed_units:
            return []

        raw_chunks: list[dict[str, Any]] = []
        cur_words: list[str] = []
        cur_pages: list[str] = []

        for page, unit in attributed_units:
            unit_words = unit.split()
            if cur_words and (len(cur_words) + len(unit_words) > self.target_words):
                # Emit current chunk if it reaches min_words or adding unit would exceed max_words
                if len(cur_words) >= self.min_words or (len(cur_words) + len(unit_words) > self.max_words):
                    raw_chunks.append({"pages": list(dict.fromkeys(cur_pages)), "words": list(cur_words)})
                    overlap_n = max(0, int(round(len(cur_words) * self.overlap_ratio)))
                    # Keep overlap bounded so next unit still fits comfortably
                    overlap_words = cur_words[-overlap_n:] if overlap_n > 0 else []
                    cur_words = overlap_words + unit_words
                    cur_pages = [cur_pages[-1], page] if cur_pages else [page]
                    continue

            cur_words.extend(unit_words)
            cur_pages.append(page)

        if cur_words:
            # Merge tiny trailing chunk into previous chunk if total stays <= max_words
            if (
                raw_chunks
                and len(cur_words) < self.min_words
                and len(raw_chunks[-1]["words"]) + len(cur_words) <= self.max_words
            ):
                # Avoid duplicating the overlap slice when merging
                prev = raw_chunks[-1]
                overlap_n = max(0, int(round(len(prev["words"]) * self.overlap_ratio)))
                tail_new = cur_words[overlap_n:] if overlap_n < len(cur_words) else cur_words
                if len(prev["words"]) + len(tail_new) <= self.max_words:
                    prev["words"].extend(tail_new)
                    for p in cur_pages:
                        if p not in prev["pages"]:
                            prev["pages"].append(p)
                else:
                    raw_chunks.append({"pages": list(dict.fromkeys(cur_pages)), "words": cur_words})
            else:
                raw_chunks.append({"pages": list(dict.fromkeys(cur_pages)), "words": cur_words})

        final_chunks: list[dict[str, Any]] = []
        for idx, rc in enumerate(raw_chunks, start=1):
            pages = rc["pages"]
            page_label = pages[0] if len(pages) == 1 else f"{pages[0]} & {pages[-1]}"
            text = " ".join(rc["words"]).strip()
            final_chunks.append(
                {
                    "chunk_index": idx,
                    "chunk_id": f"chunk_{idx:03d}",
                    "page": page_label,
                    "word_count": len(rc["words"]),
                    "text": text,
                }
            )
        return final_chunks


class BiEncoderService:
    """Encodes document chunks and user queries into dense L2-normalized semantic vectors."""

    def __init__(self, settings: Settings, cache: TTLCache | None = None) -> None:
        self.settings = settings
        self.cache = cache
        self._st_model = None
        self._genai_client = None
        self.provider_name = self._resolve_provider()
        self.model_name, self.dim = self._resolve_model_and_dim()

    def _resolve_provider(self) -> str:
        pref = self.settings.embedding_provider
        if pref == "huggingface":
            if self._can_import_sentence_transformers():
                return "huggingface"
            return "local"
        if pref == "gemini":
            if self.settings.gemini_api_key:
                return "gemini"
            return "local"
        if pref == "local":
            return "local"

        # auto mode
        if self.settings.gemini_api_key:
            return "gemini"
        if self._can_import_sentence_transformers():
            return "huggingface"
        return "local"

    @staticmethod
    def _can_import_sentence_transformers() -> bool:
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _resolve_model_and_dim(self) -> tuple[str, int]:
        if self.provider_name == "gemini":
            return self.settings.gemini_embedding_model, 768
        if self.provider_name == "huggingface":
            return self.settings.embedding_model, self.settings.embedding_dim
        return "local-semantic-ngram-1024", self.settings.embedding_dim

    def _get_st_model(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.settings.embedding_model)
            dim = self._st_model.get_sentence_embedding_dimension()
            if dim:
                self.dim = int(dim)
        return self._st_model

    def _get_genai_client(self):
        if self._genai_client is None:
            from google import genai

            self._genai_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._genai_client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self.provider_name == "huggingface":
            model = self._get_st_model()
            vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return [v.tolist() for v in vecs]

        if self.provider_name == "gemini":
            from google.genai import types

            client = self._get_genai_client()
            candidate_models = [self.settings.gemini_embedding_model]
            if "gemini-embedding-001" not in candidate_models:
                candidate_models.append("gemini-embedding-001")

            for model_id in candidate_models:
                try:
                    vectors: list[list[float]] = []
                    embed_cfg = types.EmbedContentConfig(output_dimensionality=self.dim)
                    # Batch up to 32 items per request
                    for i in range(0, len(texts), 32):
                        batch = texts[i : i + 32]
                        resp = client.models.embed_content(
                            model=model_id,
                            contents=batch,
                            config=embed_cfg,
                        )
                        for emb in resp.embeddings:
                            arr = np.asarray(emb.values, dtype=np.float32)
                            norm = float(np.linalg.norm(arr))
                            if norm > 0:
                                arr = arr / norm
                            vectors.append(arr.tolist())
                    if vectors:
                        self.dim = len(vectors[0])
                        self.model_name = model_id
                    return vectors
                except Exception as exc:
                    logger.warning("Gemini embedding failed with model '%s': %s", model_id, exc)

        return [self._local_semantic_embed(t, self.dim) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        cache_key = TTLCache.make_key("emb", self.provider_name, self.model_name, query)
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
        vec = self.embed_texts([query])[0]
        if self.cache:
            self.cache.set(cache_key, vec)
        return vec

    @staticmethod
    def _local_semantic_embed(text: str, dim: int = 1024) -> list[float]:
        """Deterministic multi-scale feature-hashing embedder (word unigrams, bigrams, char 3-5-grams)."""
        vec = np.zeros(dim, dtype=np.float32)
        normalized = re.sub(r"[^\w\s-]", " ", text.lower())
        tokens = [t for t in normalized.split() if len(t) > 1]
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        # 1. Word unigrams (strongest weight)
        for tok in tokens:
            h = int.from_bytes(hashlib.blake2b(f"w:{tok}".encode(), digest_size=8).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * 2.0

            # Stem-like 4-char prefix for Indonesian/English morphological overlap
            if len(tok) >= 5:
                ph = int.from_bytes(
                    hashlib.blake2b(f"p:{tok[:4]}".encode(), digest_size=8).digest(), "little"
                )
                p_idx = ph % dim
                p_sign = 1.0 if ((ph >> 63) & 1) == 0 else -1.0
                vec[p_idx] += p_sign * 1.1

        # 2. Word bigrams (phrase context)
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}"
            h = int.from_bytes(hashlib.blake2b(f"b:{bg}".encode(), digest_size=8).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * 1.5

        # 3. Character n-grams (3 and 4) for subword similarity
        compact = " ".join(tokens)
        for n in (3, 4):
            for i in range(max(0, len(compact) - n + 1)):
                ng = compact[i : i + n]
                if " " in ng:
                    continue
                h = int.from_bytes(hashlib.blake2b(f"c{n}:{ng}".encode(), digest_size=8).digest(), "little")
                idx = h % dim
                sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                vec[idx] += sign * (0.45 / math.sqrt(max(1, len(tokens))))

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()


class DocumentIngestor:
    """Coordinates text extraction, chunking, embedding, and Qdrant indexing."""

    def __init__(
        self,
        settings: Settings,
        embedder: BiEncoderService,
        vector_store,
        storage,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.storage = storage
        self.chunker = SemanticChunker(
            min_words=settings.chunk_min_words,
            target_words=settings.chunk_target_words,
            max_words=settings.chunk_max_words,
            overlap_ratio=settings.chunk_overlap_ratio,
        )

    def ingest_bytes(
        self,
        doc_id: str,
        filename: str,
        content: bytes,
        uploaded_at: str,
    ) -> tuple[Any, dict[str, Any]]:
        from app.models.schemas import DocumentInfo

        t_start = time.perf_counter()

        # 1. Extract text & metadata
        t0 = time.perf_counter()
        segments = TextExtractor.extract(filename, content)
        if not segments:
            raise ValueError(f"Tidak ada teks yang dapat diekstrak dari '{filename}'.")
        extract_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Chunking (200-500 words, 15% overlap)
        t1 = time.perf_counter()
        chunks = self.chunker.chunk_segments(segments)
        chunk_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        # 3. Bi-Encoder Embedding
        t2 = time.perf_counter()
        vectors = self.embedder.embed_texts([c["text"] for c in chunks])
        embed_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        # 4. Save original file + upsert to Qdrant HNSW
        _, storage_backend, storage_url = self.storage.save_file(doc_id, filename, content)
        t3 = time.perf_counter()
        upserted = self.vector_store.upsert_chunks(
            doc_id=doc_id,
            doc_name=filename,
            chunks=chunks,
            vectors=vectors,
        )
        upsert_ms = round((time.perf_counter() - t3) * 1000.0, 2)

        ext = Path(filename).suffix.lstrip(".").upper() or "TXT"
        doc_info = DocumentInfo(
            id=doc_id,
            name=filename,
            type=ext,
            chunks=upserted,
            size=self.storage.format_size(len(content)),
            size_bytes=len(content),
            status="Indexed",
            uploaded_at=uploaded_at,
            embedding_model=self.embedder.model_name,
            embedding_dim=self.embedder.dim,
            storage_backend=storage_backend,
            storage_url=storage_url,
        )
        self.storage.register_document(doc_info)

        metrics = {
            "extract_ms": extract_ms,
            "chunk_ms": chunk_ms,
            "embed_ms": embed_ms,
            "upsert_ms": upsert_ms,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "segments_count": len(segments),
            "chunks_count": upserted,
            "embedding_dim": self.embedder.dim,
            "embedding_model": self.embedder.model_name,
        }
        return doc_info, metrics
