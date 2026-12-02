import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import pipeline
from src.agent.orchestrator import AgentResponse
from src.api import main as api
from src.config import Settings
from src.ingest.store import MetadataStore


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "processed" / "pubs.db",
        chroma_path=tmp_path / "data" / "processed" / "chroma",
        models_dir=tmp_path / "models",
    )
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    return settings


class TestChunksAndPaths:
    def test_chunks_from_database(self, store):
        chunks = {c["id"]: c for c in pipeline.chunks_from_database(store)}
        assert set(chunks) == {"p1::0", "p2::0", "p3::0", "p4::0"}
        first = chunks["p1::0"]
        assert first["text"] == (
            "Neutrino oscillations in reactor experiments\n\nReactor neutrino abstract\n\nneutrino | oscillation"
        )
        assert first["metadata"]["doi"] == "10.1/p1"
        assert first["metadata"]["topic_id"] == 0
        assert chunks["p2::0"]["text"] == "Atmospheric neutrino detectors overview"

    def test_chunks_from_database_defaults(self, empty_store):
        from src.schemas import Publication

        empty_store.upsert_publications([Publication(object_id="x", title="T")])
        meta = pipeline.chunks_from_database(empty_store)[0]["metadata"]
        assert meta["year"] == -1 and meta["topic_id"] == -1 and meta["doi"] == ""

    def test_load_chunks(self, tmp_path, tmp_settings):
        assert pipeline.load_chunks(tmp_path / "missing.jsonl") == []
        path = tmp_path / "chunks.jsonl"
        path.write_text('{"id": "a"}\n\n{"id": "b"}\n', encoding="utf-8")
        assert pipeline.load_chunks(path) == [{"id": "a"}, {"id": "b"}]
        assert pipeline.load_chunks() == []

    def test_default_jsonl_path(self, tmp_path, tmp_settings, monkeypatch):
        monkeypatch.setattr(pipeline.Path, "home", classmethod(lambda cls: tmp_path / "home"))
        expected = tmp_settings.data_dir / "raw" / "publications-sample.jsonl"
        assert pipeline.default_jsonl_path() == expected
        downloads = tmp_path / "home" / "Downloads" / "publications-sample.jsonl"
        downloads.parent.mkdir(parents=True)
        downloads.write_text("{}")
        assert pipeline.default_jsonl_path() == downloads
        expected.parent.mkdir(parents=True)
        expected.write_text("{}")
        assert pipeline.default_jsonl_path() == expected


class FakeIndex:
    instances: list = []

    def __init__(self, path):
        self.path = path
        self.reset_called = False
        self.chunks = []
        FakeIndex.instances.append(self)

    def reset(self):
        self.reset_called = True

    def upsert_chunks(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)


def _fake_cluster(pubs, n_clusters=None):
    out = [p.model_copy(update={"topic_id": i % 2, "topic_label": f"topic {i % 2}"}) for i, p in enumerate(pubs)]
    info = {0: {"label": "topic 0", "keywords": "", "size": 1}, 1: {"label": "topic 1", "keywords": "", "size": 1}}
    return out, info


class TestBuildIndex:
    def _source(self, tmp_path):
        src = tmp_path / "input.jsonl"
        src.write_text(
            "\n".join(
                json.dumps({"objectId": f"o{i}", "title": f"Title {i}", "year": 2000 + i}) for i in range(3)
            ),
            encoding="utf-8",
        )
        return src

    def test_missing_file(self, tmp_path, tmp_settings):
        with pytest.raises(FileNotFoundError):
            pipeline.build_index(tmp_path / "nope.jsonl")

    def test_builds_store_chunks_and_summary(self, tmp_path, tmp_settings, monkeypatch):
        FakeIndex.instances = []
        monkeypatch.setattr(pipeline, "cluster_topics", _fake_cluster)
        monkeypatch.setattr(pipeline, "VectorIndex", FakeIndex)
        trained = []
        monkeypatch.setattr(
            pipeline, "train_supervised_classifier", lambda pubs, d: trained.append(len(pubs)) or {"f1_macro": 1.0}
        )

        summary = pipeline.build_index(self._source(tmp_path))

        raw_copy = tmp_settings.data_dir / "raw" / "input.jsonl"
        assert raw_copy.exists()
        assert summary["publications"] == 3
        assert summary["chunks"] == 3
        assert summary["year_span"] == (2000, 2002)
        assert summary["supervised"] == {"f1_macro": 1.0}
        assert trained == [3]
        assert FakeIndex.instances[0].reset_called
        store = MetadataStore(tmp_settings.sqlite_path)
        assert store.count_publications() == 3
        assert store.count_directions() == 2
        store.close()
        processed = tmp_settings.data_dir / "processed"
        assert len(pipeline.load_chunks(processed / "chunks.jsonl")) == 3
        written = json.loads((processed / "build_summary.json").read_text(encoding="utf-8"))
        assert "supervised" not in written
        mapping = json.loads((tmp_settings.models_dir / "publication_topics.json").read_text())
        assert mapping == {"o0": 0, "o1": 1, "o2": 0}

    def test_classifier_failure_is_reported(self, tmp_path, tmp_settings, monkeypatch):
        monkeypatch.setattr(pipeline, "cluster_topics", _fake_cluster)
        monkeypatch.setattr(pipeline, "VectorIndex", FakeIndex)

        def fail(pubs, models_dir):
            raise ValueError("too few labels")

        monkeypatch.setattr(pipeline, "train_supervised_classifier", fail)
        summary = pipeline.build_index(self._source(tmp_path))
        assert summary["supervised"] == {"error": "too few labels"}

    def test_no_reset_and_no_training(self, tmp_path, tmp_settings, monkeypatch):
        FakeIndex.instances = []
        monkeypatch.setattr(pipeline, "cluster_topics", _fake_cluster)
        monkeypatch.setattr(pipeline, "VectorIndex", FakeIndex)
        summary = pipeline.build_index(self._source(tmp_path), reset=False, train_supervised=False)
        assert summary["supervised"] is None
        assert not FakeIndex.instances[0].reset_called


class FakeAgent:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def ask(self, question, top_k=None, year=None, history=None, on_token=None):
        self.calls.append({"question": question, "top_k": top_k, "year": year, "history": history})
        if self.error:
            raise self.error
        if on_token:
            on_token("Od")
            on_token("powiedź")
        return AgentResponse(
            answer="Odpowiedź",
            intent="semantic",
            sources=[{"id": "p1::0"}],
            tool_results={"search_publications": {"n": 1}},
            rewritten_query=question,
        )


class FakeRuntime:
    def __init__(self, store, agent):
        self.store = store
        self.agent = agent


@pytest.fixture
def client(store, monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(api, "_warm_search", lambda: None)
    monkeypatch.setattr(api, "_runtime", FakeRuntime(store, agent))
    return TestClient(api.app), agent


class TestApi:
    def test_health(self, client):
        http, _ = client
        body = http.get("/health").json()
        assert body["status"] == "ok"
        assert body["publications"] == 4
        assert body["year_span"] == [2000, 2916]
        assert body["trend_year_span"] == [2000, 2010]
        assert body["directions"] == 2

    def test_health_degraded(self, client, monkeypatch):
        http, _ = client

        def broken():
            raise RuntimeError("no database")

        monkeypatch.setattr(api, "runtime", broken)
        assert http.get("/health").json() == {"status": "degraded", "error": "no database"}

    def test_ask(self, client):
        http, agent = client
        response = http.post(
            "/ask",
            json={"question": "neutrino", "top_k": 3, "year": 2010, "history": [{"role": "user", "content": "x"}]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body == {
            "answer": "Odpowiedź",
            "intent": "semantic",
            "sources": [{"id": "p1::0"}],
            "tool_results": {"search_publications": {"n": 1}},
            "chart": None,
            "rewritten_query": "neutrino",
        }
        assert agent.calls[0] == {
            "question": "neutrino",
            "top_k": 3,
            "year": 2010,
            "history": [{"role": "user", "content": "x"}],
        }

    def test_ask_validation(self, client):
        http, _ = client
        assert http.post("/ask", json={}).status_code == 422

    def test_ask_stream(self, client):
        http, _ = client
        response = http.post("/ask/stream", json={"question": "neutrino"})
        assert response.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response.text.splitlines() if line]
        assert events[:2] == [{"type": "token", "text": "Od"}, {"type": "token", "text": "powiedź"}]
        assert events[-1]["type"] == "done"
        assert events[-1]["answer"] == "Odpowiedź"

    def test_ask_stream_error(self, client, store, monkeypatch):
        http, _ = client
        monkeypatch.setattr(api, "_runtime", FakeRuntime(store, FakeAgent(error=RuntimeError("boom"))))
        response = http.post("/ask/stream", json={"question": "x"})
        events = [json.loads(line) for line in response.text.splitlines() if line]
        assert events == [{"type": "error", "text": "boom"}]

    def test_ingest_missing_file(self, client, monkeypatch):
        http, _ = client

        def missing(**kwargs):
            raise FileNotFoundError("JSONL not found: x")

        monkeypatch.setattr(api, "build_index", missing)
        response = http.post("/ingest", json={"jsonl_path": "x"})
        assert response.status_code == 404
        assert response.json()["detail"] == "JSONL not found: x"

    def test_ingest_resets_runtime(self, client, monkeypatch):
        http, _ = client
        seen = {}

        def fake_build(**kwargs):
            seen.update(kwargs)
            return {"publications": 1}

        monkeypatch.setattr(api, "build_index", fake_build)
        response = http.post("/ingest", json={"jsonl_path": "/tmp/a.jsonl", "reset": False, "n_clusters": 4})
        assert response.json() == {"status": "ok", "summary": {"publications": 1}}
        assert seen == {"jsonl_path": Path("/tmp/a.jsonl"), "reset": False, "n_clusters": 4}
        assert api._runtime is None

    def test_runtime_is_created_once(self, monkeypatch):
        created = []
        monkeypatch.setattr(api, "_runtime", None)
        monkeypatch.setattr(api, "get_runtime", lambda: created.append(1) or "rt")
        assert api.runtime() == "rt"
        assert api.runtime() == "rt"
        assert created == [1]

    def test_warm_search_swallows_errors(self, monkeypatch):
        def broken():
            raise RuntimeError("no runtime")

        monkeypatch.setattr(api, "runtime", broken)
        assert api._warm_search() is None
