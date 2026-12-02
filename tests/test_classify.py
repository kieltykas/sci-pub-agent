import json
import sqlite3

import joblib
import numpy as np
import pytest

from src.classify import evaluate, topics
from src.classify.metrics import (
    clustering_scores,
    compare_cluster_counts,
    content_terms,
    keyword_matches,
    label_agreement,
    normalize_rows,
)
from src.ingest.store import MetadataStore
from src.schemas import Abstract, KeywordSet, Publication


def _pub(oid, title, keywords=(), text=""):
    return Publication(
        object_id=oid,
        title=title,
        abstracts=[Abstract(content=text)] if text else [],
        keywords=[KeywordSet(keywords=list(keywords))] if keywords else [],
    )


def _two_group_vectors(texts):
    rows = []
    for i, text in enumerate(texts):
        base = [1.0, 0.0, 0.0] if "neutrino" in text.lower() else [0.0, 1.0, 0.0]
        base[2] = 0.01 * i
        rows.append(base)
    return np.asarray(rows, dtype=np.float32)


class TestMetrics:
    def test_normalize_rows_handles_zero_vector(self):
        out = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
        assert out[0].tolist() == pytest.approx([0.6, 0.8])
        assert out[1].tolist() == [0.0, 0.0]

    def test_content_terms_drops_short_and_stopwords(self):
        assert content_terms("  Neutrino   Physics / of / ab / dla ") == ["neutrino physics"]
        assert content_terms("") == []

    def test_keyword_matches_edge_cases(self):
        assert keyword_matches(["  NEUTRINO  physics"], ["neutrino physics"])
        assert not keyword_matches([], ["x"])
        assert not keyword_matches(["x"], [])
        assert not keyword_matches(["", "  "], ["x"])

    def test_clustering_scores_length_mismatch(self):
        with pytest.raises(ValueError):
            clustering_scores(np.ones((3, 2)), np.array([0, 1]))

    def test_clustering_scores_single_cluster(self):
        scores = clustering_scores(np.random.default_rng(1).normal(size=(5, 3)), np.zeros(5))
        assert scores["n_clusters"] == 1
        assert scores["silhouette_cosine"] is None
        assert scores["mean_margin_to_other_centroid"] is None
        assert scores["mean_cosine_to_centroid"] is not None

    def test_clustering_scores_singleton_cluster_skips_sklearn_scores(self):
        vectors = np.array([[1, 0], [1, 0.1], [0, 1]], dtype=float)
        scores = clustering_scores(vectors, np.array([0, 0, 1]))
        assert scores["sizes"] == {0: 2, 1: 1}
        assert scores["davies_bouldin"] is None
        assert scores["mean_margin_to_other_centroid"] > 0

    def test_compare_cluster_counts_skips_invalid_k(self):
        vectors = np.random.default_rng(0).normal(size=(6, 3))
        rows = compare_cluster_counts(vectors, [1, 2, 6, 10], n_init=2)
        assert [r["k"] for r in rows] == [2]
        assert rows[0]["inertia"] >= 0

    def test_label_agreement_empty(self):
        report = label_agreement([], np.array([], dtype=int), {})
        assert report["hit_rate"] is None
        assert report["per_cluster"] == {}


class TestTopics:
    @pytest.mark.parametrize("n,k", [(0, 1), (2, 1), (3, 2), (7, 2), (8, 2), (9, 3), (25, 5), (1000, 6)])
    def test_choose_k(self, n, k):
        assert topics._choose_k(n) == k

    def test_label_from_keywords_ranks_frequent_terms(self):
        pubs = [
            _pub("1", "A", ["neutrino", "detector", "ab", "[PACS] code", "Classification Scheme X"]),
            _pub("2", "B", ["neutrino", "oscillation"]),
        ]
        assert topics._label_from_keywords(pubs, [0, 1]) == "neutrino / detector / oscillation"

    def test_label_from_long_keyword_counts_words(self):
        long_kw = "the quick neutrino with heavy mass from that source makes this test pass"
        label = topics._label_from_keywords([_pub("1", "A", [long_kw])], [0])
        assert "with" not in label.split(" / ")
        assert len(label.split(" / ")) == 3

    def test_label_fallbacks(self):
        assert topics._label_from_keywords([_pub("1", "Title " * 30)], [0]) == ("Title " * 30)[:80]
        assert topics._label_from_keywords([_pub("1", "")], [0]) == "unlabeled"

    def test_weak_label(self):
        assert topics.weak_label_from_keywords(_pub("1", "A", ["[PACS 1] Solid State Physics Of Materials"])) == (
            "solid state physics of"
        )
        assert topics.weak_label_from_keywords(_pub("1", "A")) == "unknown"
        assert topics.weak_label_from_keywords(_pub("1", "A", ["[only code]"])) == "unknown"

    def test_cluster_topics_single_cluster_for_tiny_input(self, monkeypatch):
        monkeypatch.setattr(topics, "embed_texts", lambda texts, model_name=None: _two_group_vectors(texts))
        pubs = [_pub("1", "Neutrino", ["neutrino"]), _pub("2", "Silica", ["silica"])]
        out, info = topics.cluster_topics(pubs)
        assert [p.topic_id for p in out] == [0, 0]
        assert info[0]["size"] == 2
        assert out[0].topic_label == info[0]["label"]
        assert pubs[0].topic_id is None

    def test_cluster_topics_separates_groups(self, monkeypatch):
        seen = {}

        def fake_embed(texts, model_name=None):
            seen["model"] = model_name
            return _two_group_vectors(texts)

        monkeypatch.setattr(topics, "embed_texts", fake_embed)
        pubs = [_pub(str(i), f"Neutrino paper {i}", ["neutrino"]) for i in range(4)] + [
            _pub(str(i + 4), f"Silica paper {i}", ["silica"]) for i in range(4)
        ]
        out, info = topics.cluster_topics(pubs, n_clusters=2, embedding_model="fake")
        assert seen["model"] == "fake"
        neutrino_ids = {p.topic_id for p in out[:4]}
        silica_ids = {p.topic_id for p in out[4:]}
        assert len(neutrino_ids) == 1 and len(silica_ids) == 1
        assert neutrino_ids != silica_ids
        assert info[neutrino_ids.pop()]["label"] == "neutrino"
        assert sorted(v["size"] for v in info.values()) == [4, 4]

    def test_save_topic_artifacts(self, tmp_path):
        topics.save_topic_artifacts(tmp_path / "m", {0: {"label": "x"}}, {"p1": 0})
        assert json.loads((tmp_path / "m" / "topic_labels.json").read_text()) == {"0": {"label": "x"}}
        assert json.loads((tmp_path / "m" / "publication_topics.json").read_text()) == {"p1": 0}

    def test_train_supervised_classifier_tiny_sample(self, tmp_path):
        pubs = [
            _pub("1", "neutrino detector", ["neutrino physics"]),
            _pub("2", "silica coating", ["silica"]),
        ]
        report = topics.train_supervised_classifier(pubs, tmp_path)
        assert report["n"] == 2
        assert report["n_labels"] == 2
        assert "no hold-out" in report["note"]
        assert 0.0 <= report["f1_macro"] <= 1.0
        saved = joblib.load(tmp_path / "supervised_clf.joblib")
        assert saved["pipeline"].predict(["neutrino detector"]).tolist() == [0]
        metrics = json.loads((tmp_path / "supervised_metrics.json").read_text())
        assert "classification_report" not in metrics
        assert (tmp_path / "supervised_report.txt").read_text()

    def test_train_supervised_classifier_holdout(self, tmp_path):
        pubs = [_pub(str(i), f"neutrino detector {i}", ["neutrino"]) for i in range(6)] + [
            _pub(str(i + 6), f"silica coating {i}", ["silica"]) for i in range(6)
        ]
        report = topics.train_supervised_classifier(pubs, tmp_path, test_size=0.5)
        assert "note" not in report
        assert report["labels"] == ["neutrino", "silica"]
        assert report["f1_macro"] == pytest.approx(1.0)


def _write_shard(folder, suffix, ids, vectors):
    np.save(folder / f"vectors_{suffix}.npy", np.asarray(vectors, dtype=np.float32))
    (folder / f"ids_{suffix}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


class TestEvaluate:
    def test_sample_shard_rows(self, tmp_path):
        _write_shard(tmp_path, "0", ["a", "b", "c"], np.eye(3))
        _write_shard(tmp_path, "1", ["d"], [[1, 1, 1]])
        ids, matrix = evaluate.sample_shard_rows(tmp_path, per_shard=2, seed=0)
        assert len(ids) == 3 and matrix.shape == (3, 3)
        assert ids[-1] == "d"
        assert set(ids[:2]) <= {"a", "b", "c"}
        same_ids, _ = evaluate.sample_shard_rows(tmp_path, per_shard=2, seed=0)
        assert same_ids == ids

    def test_sample_shard_rows_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            evaluate.sample_shard_rows(tmp_path, 1, 0)
        _write_shard(tmp_path, "0", ["a"], np.eye(2))
        with pytest.raises(ValueError, match="2 rows"):
            evaluate.sample_shard_rows(tmp_path, 1, 0)

    def test_json_ready_and_num(self):
        value = {1: [np.int64(2), (np.float32(0.5),)], "x": {"y": np.bool_(True)}}
        assert evaluate._json_ready(value) == {"1": [2, [0.5]], "x": {"y": True}}
        assert evaluate._num(0.123456) == "0.1235"
        assert evaluate._num(None) == "None"
        assert evaluate._num(3) == "3"

    def test_examples_limit(self):
        rows = {"a": {"title": "T" * 300, "year": 2000}}
        grouped = evaluate._examples(rows, ["a", "b", "c"], np.array([0, 0, 1]), limit=1)
        assert grouped["0"] == [{"object_id": "a", "year": 2000, "title": "T" * 180}]
        assert grouped["1"] == [{"object_id": "c", "year": None, "title": "c"}]

    def test_read_sample_rows(self, tmp_path):
        store = MetadataStore(tmp_path / "db.sqlite")
        store.upsert_publications([_pub("a", "Title", ["k1", "k2"])])
        store.close()
        rows = evaluate._read_sample_rows(tmp_path / "db.sqlite", ["a", "missing"])
        assert rows == {"a": {"title": "Title", "year": None, "keywords": ["k1", "k2"]}}

    def test_write_topic_evaluation_end_to_end(self, tmp_path):
        emb = tmp_path / "emb"
        models = tmp_path / "models"
        emb.mkdir()
        models.mkdir()
        rng = np.random.default_rng(0)
        ids = [f"p{i}" for i in range(20)]
        vectors = np.vstack([rng.normal(-2, 0.05, (10, 4)), rng.normal(2, 0.05, (10, 4))])
        _write_shard(emb, "0", ids + ["unlabeled"], np.vstack([vectors, np.ones((1, 4))]))
        mapping = {oid: (0 if i < 10 else 1) for i, oid in enumerate(ids)}
        (models / "publication_topics.json").write_text(json.dumps(mapping))
        (models / "topic_labels.json").write_text(
            json.dumps({"0": {"label": "the / neutrino", "size": 100}, "1": {"label": "silica", "size": 50}})
        )
        store = MetadataStore(tmp_path / "db.sqlite")
        store.upsert_publications(
            [_pub(oid, f"Paper {oid}", ["neutrino detectors"] if i < 10 else []) for i, oid in enumerate(ids)]
        )
        store.close()

        payload = evaluate.write_topic_evaluation(
            emb, models, tmp_path / "db.sqlite", per_shard=50, cluster_counts=(2, 3), examples_per_cluster=2
        )
        assert payload["sample_size"] == 20
        assert payload["skipped_without_label"] == 1
        assigned = payload["assigned"]
        assert assigned["silhouette_cosine"] > 0.5
        assert assigned["keyword_hit_rate"] == 1.0
        assert assigned["papers_without_keywords"] == 10
        assert assigned["per_cluster"][0]["label"] == "the / neutrino"
        assert assigned["per_cluster"][0]["full_size"] == 100
        assert assigned["per_cluster"][1]["keyword_hit_rate"] is None
        assert all(len(v) <= 2 for v in assigned["examples"].values())
        assert [row["k"] for row in payload["k_comparison_on_sample"]] == [2, 3]
        report = (models / "clustering_report.txt").read_text(encoding="utf-8")
        assert "k=2" in report and "the / neutrino" in report
        saved = json.loads((models / "clustering_metrics.json").read_text(encoding="utf-8"))
        assert saved["assigned_k"] == 2

    def test_write_topic_evaluation_survives_bad_database(self, tmp_path, monkeypatch):
        emb = tmp_path / "emb"
        models = tmp_path / "models"
        emb.mkdir()
        models.mkdir()
        _write_shard(emb, "0", ["a", "b", "c", "d"], [[1, 0], [1, 0.1], [0, 1], [0.1, 1]])
        (models / "publication_topics.json").write_text(json.dumps({"a": 0, "b": 0, "c": 1, "d": 1}))
        (models / "topic_labels.json").write_text(json.dumps({"0": {"label": "x"}, "1": {"label": "y"}}))

        def broken(*args, **kwargs):
            raise sqlite3.OperationalError("locked")

        monkeypatch.setattr(evaluate, "_read_sample_rows", broken)
        payload = evaluate.write_topic_evaluation(emb, models, tmp_path / "none.db", cluster_counts=())
        assert payload["assigned"]["metadata_error"] == "locked"
        assert payload["assigned"]["papers_without_keywords"] == 4
