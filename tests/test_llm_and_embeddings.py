import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import embeddings
from src.config import ROOT, Settings, get_settings
from src.llm import client as client_mod
from src.llm.client import LLMClient


def test_settings_defaults_and_cache():
    settings = Settings(_env_file=None)
    assert settings.sqlite_path == ROOT / "data" / "processed" / "publications.db"
    assert settings.retrieval_top_k == 10
    assert settings.chunk_max_chars == 3200
    assert get_settings() is get_settings()


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "3")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "test-model"
    assert settings.retrieval_top_k == 3


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeOpenAI:
    instances: list = []

    def __init__(self, base_url=None, api_key=None, timeout=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.response = None
        self.completions = FakeCompletions(None)
        self.chat = SimpleNamespace(completions=self.completions)
        self.models_ok = True
        self.models = SimpleNamespace(list=self._list_models)
        FakeOpenAI.instances.append(self)

    def _list_models(self):
        if not self.models_ok:
            raise ConnectionError("offline")
        return []


def _message(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _delta(content):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])


@pytest.fixture
def llm(monkeypatch):
    FakeOpenAI.instances = []
    monkeypatch.setattr(client_mod, "OpenAI", FakeOpenAI)
    return LLMClient(base_url="http://x/v1", api_key="k", model="m", temperature=0.5)


class TestLLMClient:
    def test_constructor_uses_arguments(self, llm):
        api = FakeOpenAI.instances[0]
        assert (api.base_url, api.api_key, api.timeout) == ("http://x/v1", "k", 90.0)
        assert llm.model == "m"
        assert llm.temperature == 0.5

    def test_constructor_uses_settings(self, monkeypatch):
        monkeypatch.setattr(client_mod, "OpenAI", FakeOpenAI)
        settings = get_settings()
        default = LLMClient()
        assert default.model == settings.llm_model
        assert default.temperature == settings.llm_temperature
        assert FakeOpenAI.instances[-1].base_url == settings.llm_base_url
        assert LLMClient(temperature=0.0).temperature == 0.0

    def test_chat_request_and_strip(self, llm):
        llm.client.completions.response = _message("  hi  ")
        assert llm.chat([{"role": "user", "content": "x"}]) == "hi"
        call = llm.client.completions.calls[0]
        assert call["model"] == "m"
        assert call["temperature"] == 0.5
        assert call["max_tokens"] is None
        assert call["extra_body"]["options"]["num_predict"] == 160
        assert call["extra_body"]["keep_alive"] == llm.keep_alive
        assert call["extra_body"]["options"]["num_ctx"] == llm.num_ctx

    def test_chat_overrides(self, llm):
        llm.client.completions.response = _message(None)
        assert llm.chat([], temperature=0.0, max_tokens=7) == ""
        call = llm.client.completions.calls[0]
        assert call["temperature"] == 0.0
        assert call["max_tokens"] == 7
        assert call["extra_body"]["options"]["num_predict"] == 7

    def test_extra_body_is_fresh_per_call(self, llm):
        llm.client.completions.response = _message("x")
        llm.chat([], max_tokens=5)
        llm.chat([])
        assert llm.client.completions.calls[1]["extra_body"]["options"]["num_predict"] == 160

    def test_chat_stream_skips_empty_chunks(self, llm):
        llm.client.completions.response = iter(
            [_delta("a"), SimpleNamespace(choices=[]), _delta(None), _delta(""), _delta("b")]
        )
        assert list(llm.chat_stream([], max_tokens=3)) == ["a", "b"]
        call = llm.client.completions.calls[0]
        assert call["stream"] is True
        assert call["extra_body"]["options"]["num_predict"] == 3

    def test_available(self, llm):
        assert llm.available() is True
        llm.client.models_ok = False
        assert llm.available() is False


class FakeModel:
    def __init__(self, name):
        self.name = name
        self.max_seq_length = 512
        self.calls = []

    def encode(self, texts, show_progress_bar=False, normalize_embeddings=False):
        self.calls.append((list(texts), show_progress_bar, normalize_embeddings))
        return [[float(len(t)), 1.0] for t in texts]


class TestEmbeddings:
    def test_get_embedder_sets_long_context_for_bge_m3(self, monkeypatch):
        monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
        embeddings.get_embedder.cache_clear()
        try:
            bge = embeddings.get_embedder("BAAI/bge-m3")
            other = embeddings.get_embedder("other-model")
            assert bge.max_seq_length == 8192
            assert other.max_seq_length == 512
            assert embeddings.get_embedder("BAAI/bge-m3") is bge
        finally:
            embeddings.get_embedder.cache_clear()

    def test_embed_texts_returns_float32_and_normalises(self, monkeypatch):
        model = FakeModel("m")
        monkeypatch.setattr(embeddings, "get_embedder", lambda name=None: model)
        vectors = embeddings.embed_texts(["ab", "abcd"])
        assert vectors.dtype == np.float32
        assert vectors.tolist() == [[2.0, 1.0], [4.0, 1.0]]
        assert model.calls[0][1:] == (False, True)
        embeddings.embed_texts(["x"] * 33)
        assert model.calls[1][1] is True

    def test_save_json(self, tmp_path):
        path = tmp_path / "a" / "b.json"
        embeddings.save_json(path, {"zażółć": 1})
        assert json.loads(path.read_text(encoding="utf-8")) == {"zażółć": 1}
        assert "zażółć" in path.read_text(encoding="utf-8")
