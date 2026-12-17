"""Stage 2: Cross-Encoder Reranking Service ([CLS] Q [SEP] D [SEP])."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

from app.core.config import Settings
from app.services.vector_store import RetrievedChunk

STOPWORDS = {
    # Indonesian function words
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "atau", "adalah",
    "ini", "itu", "dalam", "sebagai", "oleh", "karena", "agar", "dapat", "bisa",
    "akan", "telah", "sudah", "belum", "tidak", "bukan", "juga", "serta", "antara",
    "bagaimana", "bagaimanakah", "apa", "apakah", "mengapa", "kenapa", "kapan",
    "dimana", "berapa", "siapa", "tersebut", "saat", "tentang", "mengenai",
    "jelaskan", "sebutkan", "tolong", "depan", "bulan", "tahun", "hari",
    # English function words
    "the", "is", "are", "was", "were", "be", "been", "being", "a", "an", "and",
    "or", "of", "to", "in", "on", "for", "with", "as", "by", "at", "from", "how",
    "what", "why", "when", "where", "which", "who", "this", "that", "it", "can",
    "explain", "describe", "tell", "about",
}

QUERY_INTENT_WORDS = {
    "perbedaan", "persamaan", "prosedur", "mekanisme", "pengertian", "fungsi",
    "tujuan", "kelebihan", "kekurangan", "cara", "sistem", "pipeline", "proses",
    "difference", "comparison", "overview", "system",
}


@dataclass
class RerankedChunk:
    doc_id: str
    doc_name: str
    page: str
    chunk_id: str
    text: str
    bi_score: float
    rerank_score: float
    initial_rank: int
    final_rank: int
    passed: bool


class CrossEncoderRerankerService:
    """Scores (query, document) pairs jointly and filters by relevance threshold."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cross_encoder = None
        self.provider_name = self._resolve_provider()
        self.model_name = (
            settings.reranker_model
            if self.provider_name == "huggingface"
            else "hybrid-cross-attention-scorer"
        )

    def _resolve_provider(self) -> str:
        pref = self.settings.reranker_provider
        if pref == "huggingface" and self._can_import_cross_encoder():
            return "huggingface"
        if pref == "hybrid":
            return "hybrid"
        if pref == "auto" and self._can_import_cross_encoder():
            return "huggingface"
        return "hybrid"

    @staticmethod
    def _can_import_cross_encoder() -> bool:
        try:
            from sentence_transformers import CrossEncoder  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_cross_encoder(self):
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.settings.reranker_model)
        return self._cross_encoder

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        exp_x = math.exp(x)
        return exp_x / (1.0 + exp_x)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        threshold: float = 0.65,
        top_n: int = 5,
    ) -> tuple[list[RerankedChunk], list[RerankedChunk], float]:
        """Return (passed_top_n, all_ranked_candidates, rerank_latency_ms)."""
        if not candidates:
            return [], [], 0.0

        t0 = time.perf_counter()

        if self.provider_name == "huggingface":
            model = self._get_cross_encoder()
            pairs = [(query, c.text) for c in candidates]
            raw_scores = model.predict(pairs)
            scores = [
                float(s) if 0.0 <= float(s) <= 1.0 else self._sigmoid(float(s))
                for s in raw_scores
            ]
        else:
            scores = [self._hybrid_cross_score(query, c.text, c.bi_score) for c in candidates]

        rerank_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        paired = sorted(
            zip(candidates, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        all_ranked: list[RerankedChunk] = []
        for final_rank, (cand, r_score) in enumerate(paired, start=1):
            rounded = round(max(0.0, min(1.0, r_score)), 4)
            all_ranked.append(
                RerankedChunk(
                    doc_id=cand.doc_id,
                    doc_name=cand.doc_name,
                    page=cand.page,
                    chunk_id=cand.chunk_id,
                    text=cand.text,
                    bi_score=cand.bi_score,
                    rerank_score=rounded,
                    initial_rank=cand.initial_rank,
                    final_rank=final_rank,
                    passed=rounded >= threshold,
                )
            )

        passed = [item for item in all_ranked if item.passed][:top_n]
        return passed, all_ranked, rerank_latency_ms

    @staticmethod
    def _tokenize(text: str, remove_stopwords: bool = True, drop_intent: bool = False) -> list[str]:
        tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
        if not remove_stopwords:
            return tokens
        filtered = [t for t in tokens if t not in STOPWORDS]
        if drop_intent:
            core = [t for t in filtered if t not in QUERY_INTENT_WORDS]
            if len(core) >= 2:
                return core
        return filtered if filtered else tokens

    @classmethod
    def _hybrid_cross_score(cls, query: str, doc_text: str, bi_score: float) -> float:
        """
        Calibrated cross-token interaction scorer combining:
        - Core query concept coverage (exact + subword prefix match)
        - Best local passage window density (sliding window over sentences)
        - Bigram co-occurrence
        - Dense Bi-Encoder similarity prior
        """
        q_tokens = cls._tokenize(query, remove_stopwords=True, drop_intent=True)
        d_tokens = cls._tokenize(doc_text, remove_stopwords=False)
        if not q_tokens or not d_tokens:
            return 0.0

        d_set = set(d_tokens)
        d_prefixes = {t[:4] for t in d_tokens if len(t) >= 4}
        q_unique = list(dict.fromkeys(q_tokens))

        # 1. Core concept coverage
        matched_weight = 0.0
        matched_terms: set[str] = set()
        for qt in q_unique:
            if qt in d_set:
                matched_weight += 1.0
                matched_terms.add(qt)
            elif len(qt) >= 5 and qt[:4] in d_prefixes:
                matched_weight += 0.78
                matched_terms.add(qt)

        coverage = matched_weight / len(q_unique)

        # Anti-hallucination hard floor when query concepts do not appear in document
        if coverage < 0.25:
            return min(0.32, 0.08 + 0.45 * coverage + 0.15 * max(0.0, bi_score))

        # 2. Local window density (simulates cross-attention within local context window)
        window_size = 45
        best_window_hits = 0
        if len(d_tokens) <= window_size:
            best_window_hits = len(matched_terms)
        else:
            step = 10
            for start in range(0, len(d_tokens) - window_size + 1, step):
                w_slice = set(d_tokens[start : start + window_size])
                w_prefixes = {t[:4] for t in w_slice if len(t) >= 4}
                hits = sum(
                    1 for qt in q_unique
                    if qt in w_slice or (len(qt) >= 5 and qt[:4] in w_prefixes)
                )
                if hits > best_window_hits:
                    best_window_hits = hits
        local_density = best_window_hits / len(q_unique)

        # 3. Bigram co-occurrence
        d_norm = " ".join(d_tokens)
        q_bigrams = [f"{q_unique[i]} {q_unique[i + 1]}" for i in range(len(q_unique) - 1)]
        bigram_hits = sum(1 for bg in q_bigrams if bg in d_norm)
        bigram_score = (bigram_hits / len(q_bigrams)) if q_bigrams else coverage

        # 4. Combine cross-interaction signals with Bi-Encoder prior
        raw_combo = (
            0.48 * coverage
            + 0.26 * local_density
            + 0.12 * bigram_score
            + 0.14 * max(0.0, min(1.0, bi_score))
        )

        # Calibrated logistic mapping so strong in-domain chunks score >= 0.75 and weak < 0.50
        calibrated = 1.0 / (1.0 + math.exp(-7.5 * (raw_combo - 0.36)))
        return max(0.0, min(0.99, calibrated))
