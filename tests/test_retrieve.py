import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.retrieve import index as index_mod
from src.retrieve.hybrid import HybridRetriever, _rrf, _tokenize
from src.retrieve.index import VectorIndex, VectorRetriever
from src.retrieve.ranking import mrr, ndcg_at_k, recall_at_k


class TestRanking:
    def test_recall(self):
        assert recall_at_k(["a", "x", "b"], ["a", "b"], 2) == 0.5
        assert recall_at_k(["a", "x", "b"], ["a", "b"], 3) == 1.0
        assert recall_at_k(["a"], [], 5) == 0.0

    def test_mrr(self):
        assert mrr(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
        assert mrr(["a"], ["a", "b"]) == 1.0
        assert mrr(["x"], ["a"]) == 0.0
        assert mrr([], ["a"]) == 0.0

    def test_ndcg_perfect_and_empty(self):
        assert ndcg_at_k(["a", "b"], ["a", "b"], 10) == pytest.approx(1.0)
        assert ndcg_at_k(["a"], ["a"], 0) == 0.0
        assert ndcg_at_k(["a"], [], 5) == 0.0
        assert ndcg_at_k(["x", "y"], ["a"], 5) == 0.0

    def test_ndcg_value(self):
        assert ndcg_at_k(["x", "a"], ["a"], 5) == pytest.approx(1 / math.log2(3))

    def test_ndcg_respects_cutoff(self):
        assert ndcg_at_k(["x", "y", "a"], ["a"], 2) == 0.0


class FakeVectorIndex:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def query(self, query, top_k=5, where=None):
        self.calls.append({"query": query, "top_k": top_k, "where": where})
        return list(self.hits)


def _chunk(cid, text, **meta):
    return {"id": cid, "text": text, "metadata": {"object_id": cid, **meta}}


class TestTokenize:
    def test_lowercases_and_keeps_diacritics(self):
        assert _tokenize("Zażółć GĘŚLĄ jaźń, 2010!") == ["zażółć", "gęślą", "jaźń", "2010"]

    def test_greek_letters(self):
        assert _tokenize("α-decay") == ["α", "decay"]


class TestRRF:
    def test_fuses_and_sums_scores(self):
        a = [{"id": "x"}, {"id": "y"}]
        b = [{"id": "y"}, {"id": "z"}]
        fused = _rrf([a, b], k=60)
        assert [item["id"] for item in fused] == ["y", "x", "z"]
        assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
        assert fused[1]["rrf_score"] == pytest.approx(1 / 61)

    def test_does_not_mutate_inputs(self):
        item = {"id": "x"}
        _rrf([[item]])
        assert "rrf_score" not in item

    def test_empty(self):
        assert _rrf([[], []]) == []


class TestHybridRetriever:
    def test_combines_dense_and_sparse(self):
        chunks = [
            _chunk("c1", "neutrino oscillation reactor", year=2000),
            _chunk("c2", "silica sol gel coating", year=2010),
            _chunk("c3", "graph neural network", year=2010),
        ]
        dense = FakeVectorIndex([{"id": "c3", "text": "", "metadata": {}}])
        retriever = HybridRetriever(dense, chunks)
        results = retriever.search("silica coating", top_k=2)
        ids = [r["id"] for r in results]
        assert len(results) == 2
        assert set(ids) <= {"c1", "c2", "c3"}
        assert "c2" in ids
        assert dense.calls[0]["top_k"] == 4
        assert all("rrf_score" in r for r in results)

    def test_where_filter_applies_to_sparse_hits(self):
        chunks = [
            _chunk("c1", "silica silica", year=2000),
            _chunk("c2", "silica coating", year=2010),
        ]
        retriever = HybridRetriever(FakeVectorIndex([]), chunks)
        results = retriever.search("silica", top_k=5, where={"year": {"$eq": 2010}})
        assert [r["id"] for r in results] == ["c2"]
        plain = retriever.search("silica", top_k=5, where={"year": 2000})
        assert [r["id"] for r in plain] == ["c1"]

    def test_empty_corpus_uses_dense_only(self):
        dense = FakeVectorIndex([{"id": "d1", "text": "t", "metadata": {}}])
        retriever = HybridRetriever(dense, [])
        assert retriever.bm25 is None
        assert [r["id"] for r in retriever.search("q")] == ["d1"]


class FakeCollection:
    def __init__(self, name, result=None):
        self.name = name
        self.upserts = []
        self.queries = []
        self.result = result

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)

    def query(self, **kwargs):
        self.queries.append(kwargs)
        return self.result


class FakeClient:
    def __init__(self, path, settings=None):
        self.path = path
        self.collections = {}
        self.deleted = []

    def get_or_create_collection(self, name, metadata=None):
        self.collections.setdefault(name, FakeCollection(name))
        self.metadata = metadata
        return self.collections[name]

    def delete_collection(self, name):
        self.deleted.append(name)
        self.collections.pop(name, None)


@pytest.fixture
def vector_index(tmp_path, monkeypatch):
    monkeypatch.setattr(
        index_mod,
        "chromadb",
        SimpleNamespace(PersistentClient=FakeClient),
    )
    monkeypatch.setattr(
        index_mod,
        "embed_texts",
        lambda texts: np.ones((len(texts), 3), dtype=np.float32),
    )
    return VectorIndex(tmp_path / "chroma", collection_name="pubs")


class TestVectorIndex:
    def test_init_creates_cosine_collection(self, vector_index, tmp_path):
        assert (tmp_path / "chroma").is_dir()
        assert vector_index.collection.name == "pubs"
        assert vector_index.client.metadata == {"hnsw:space": "cosine"}

    def test_reset_recreates_collection(self, vector_index):
        old = vector_index.collection
        vector_index.reset()
        assert vector_index.client.deleted == ["pubs"]
        assert vector_index.collection is not old
        assert vector_index.collection.name == "pubs"

    def test_upsert_chunks_batches_of_64(self, vector_index):
        chunks = [_chunk(f"c{i}", f"text {i}", year=2000) for i in range(130)]
        assert vector_index.upsert_chunks(chunks) == 130
        sizes = [len(call["ids"]) for call in vector_index.collection.upserts]
        assert sizes == [64, 64, 2]
        assert vector_index.collection.upserts[0]["embeddings"][0] == [1.0, 1.0, 1.0]
        assert vector_index.upsert_chunks([]) == 0

    def test_upsert_prepared_accepts_numpy_and_lists(self, vector_index):
        ids = [str(i) for i in range(300)]
        docs = ["d"] * 300
        metas = [{}] * 300
        assert vector_index.upsert_prepared(ids, docs, metas, np.zeros((300, 2))) == 300
        calls = vector_index.collection.upserts
        assert [len(c["ids"]) for c in calls] == [256, 44]
        assert isinstance(calls[0]["embeddings"], list)
        assert vector_index.upsert_prepared([], [], [], []) == 0

    def test_query_parses_chroma_result(self, vector_index):
        vector_index.collection.result = {
            "ids": [["a", "b"]],
            "documents": [["doc a", "doc b"]],
            "metadatas": [[{"year": 1}, {"year": 2}]],
            "distances": [[0.25, 0.5]],
        }
        hits = vector_index.query("q", top_k=2, where={"year": {"$eq": 1}})
        assert [h["id"] for h in hits] == ["a", "b"]
        assert hits[0]["text"] == "doc a"
        assert hits[0]["score"] == pytest.approx(0.75)
        assert hits[1]["metadata"] == {"year": 2}
        sent = vector_index.collection.queries[0]
        assert sent["n_results"] == 2
        assert sent["where"] == {"year": {"$eq": 1}}

    def test_query_without_where_and_empty_result(self, vector_index):
        vector_index.collection.result = {"ids": []}
        assert vector_index.query("q") == []
        assert "where" not in vector_index.collection.queries[0]
        vector_index.collection.result = None
        assert vector_index.query("q") == []

    def test_query_missing_distances(self, vector_index):
        vector_index.collection.result = {
            "ids": [["a"]],
            "documents": None,
            "metadatas": None,
            "distances": None,
        }
        hit = vector_index.query("q")[0]
        assert hit == {"id": "a", "text": "", "metadata": {}, "distance": None, "score": None}


def test_vector_retriever_delegates():
    calls = []

    class Index:
        def query(self, query, top_k=5, where=None):
            calls.append((query, top_k, where))
            return ["hit"]

    retriever = VectorRetriever(Index())
    assert retriever.search("q", top_k=3, where={"y": 1}, ignored=True) == ["hit"]
    assert calls == [("q", 3, {"y": 1})]
