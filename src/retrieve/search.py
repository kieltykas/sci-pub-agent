"""Answer-path search: vectors, title/keyword words, field preference, reranker."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from src.classify.fields import predict_field
from src.config import get_settings
from src.retrieve.index import VectorIndex
from src.retrieve.lexical import fts_match
from src.ingest.store import MetadataStore

CANDIDATES = 24
_RERANK_CHARS = 280


def fuse_ranks(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    payloads: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            doc_id = item["id"]
            scores[doc_id] += 1.0 / (k + rank + 1)
            if doc_id not in payloads or len(item.get("text") or "") > len(payloads[doc_id].get("text") or ""):
                payloads[doc_id] = item
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    out: list[dict] = []
    for doc_id, score in ordered:
        item = dict(payloads[doc_id])
        item["rrf_score"] = score
        out.append(item)
    return out


def order_by_field(hits: list[dict], fields: dict[str, str], wanted: str | None) -> list[dict]:
    """Same field first, unlabeled next, a different field last."""
    if not wanted:
        return hits
    same: list[dict] = []
    blank: list[dict] = []
    other: list[dict] = []
    for hit in hits:
        got = fields.get((hit.get("metadata") or {}).get("object_id"))
        if got == wanted:
            same.append(hit)
        elif not got:
            blank.append(hit)
        else:
            other.append(hit)
    return same + blank + other


def _year_of(where: Optional[dict]) -> Optional[int]:
    if not where:
        return None
    year = where.get("year")
    if isinstance(year, dict):
        year = year.get("$eq")
    if year is None:
        return None
    return int(year)


class SearchRetriever:
    def __init__(
        self,
        vector_index: VectorIndex,
        store: MetadataStore,
        rerank: Callable[[str, list[dict]], list[dict]] | None | str = "auto",
        field_bundle: dict | Callable | None | str = "auto",
        candidates: int = CANDIDATES,
    ):
        self.vector_index = vector_index
        self.store = store
        self.candidates = candidates
        self._rerank = rerank
        self._field_bundle = field_bundle
        self._resolved_bundle: dict | Callable | None | str = "pending"

    def search(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[dict] = None,
        use_field: bool = False,
        embedding: Any = None,
        **_: Any,
    ) -> list[dict]:
        if embedding is None:
            from src.embeddings import embed_texts

            embedding = embed_texts([query])[0]
        vector = np.asarray(embedding, dtype=np.float32)
        pool = max(self.candidates, top_k)
        dense = self.vector_index.query_embedding(vector, top_k=pool, where=where)
        match = fts_match(query)
        sparse = (
            self.store.search_lexical(match, limit=pool, year=_year_of(where))
            if match
            else []
        )
        fused = fuse_ranks([dense, sparse])
        wanted = self._field_for(vector) if use_field else None
        fields: dict[str, str] = {}
        if wanted:
            ids = [(hit.get("metadata") or {}).get("object_id") for hit in fused]
            fields = self.store.fields_for([i for i in ids if i])
            fused = order_by_field(fused, fields, wanted)
        # The fused list is already ordered. Rescoring every candidate on CPU
        # costs more than it changes the top of the list.
        rerank_n = min(len(fused), max(top_k, 8))
        reranked = self._apply_rerank(query, fused[:rerank_n])
        if wanted:
            reranked = order_by_field(reranked, fields, wanted)
        return reranked[:top_k]

    def _field_for(self, vector: np.ndarray) -> str | None:
        bundle = self._bundle()
        if bundle is None:
            return None
        if callable(bundle):
            return bundle(vector)
        return predict_field(bundle, vector)

    def _bundle(self) -> dict | Callable | None:
        if self._field_bundle is None:
            return None
        if self._field_bundle != "auto":
            return self._field_bundle
        if self._resolved_bundle == "pending":
            path = get_settings().data_dir / "processed" / "field_model" / "field_classifier.joblib"
            self._resolved_bundle = _load_bundle(path)
        return None if self._resolved_bundle == "pending" else self._resolved_bundle

    def _apply_rerank(self, query: str, hits: list[dict]) -> list[dict]:
        if not hits:
            return hits
        if self._rerank is None:
            return hits
        if callable(self._rerank):
            return self._rerank(query, hits)
        try:
            return rerank_hits(query, hits)
        except Exception:
            return hits


def _load_bundle(path: Path) -> dict | None:
    if not path.exists():
        return None
    import joblib

    loaded = joblib.load(path)
    if not isinstance(loaded, dict) or "model" not in loaded:
        return None
    return loaded


def rerank_hits(query: str, hits: list[dict]) -> list[dict]:
    model = _reranker()
    pairs = [(query, (hit.get("text") or "")[:_RERANK_CHARS]) for hit in hits]
    scores = np.asarray(model.predict(pairs, show_progress_bar=False), dtype=np.float64)
    order = np.argsort(-scores)
    ranked: list[dict] = []
    for index in order:
        item = dict(hits[int(index)])
        item["rerank_score"] = float(scores[int(index)])
        ranked.append(item)
    return ranked


def _reranker():
    model = getattr(_reranker, "model", None)
    if model is None:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(get_settings().reranker_model, max_length=128)
        _reranker.model = model
    return model
