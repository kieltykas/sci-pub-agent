from __future__ import annotations

import sys
import types
import pytest


def _install_stub_modules() -> None:
    try:
        import sentence_transformers
    except ImportError:
        st = types.ModuleType("sentence_transformers")

        class SentenceTransformer:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("sentence-transformers stub: model loading disabled in tests")

        st.SentenceTransformer = SentenceTransformer
        sys.modules["sentence_transformers"] = st

    try:
        import chromadb
        import chromadb.config
    except ImportError:
        chroma = types.ModuleType("chromadb")
        chroma_config = types.ModuleType("chromadb.config")

        class Settings:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        def PersistentClient(*args, **kwargs):
            raise RuntimeError("chromadb stub: patch PersistentClient in the test")

        chroma_config.Settings = Settings
        chroma.config = chroma_config
        chroma.PersistentClient = PersistentClient
        sys.modules["chromadb"] = chroma
        sys.modules["chromadb.config"] = chroma_config


_install_stub_modules()


from src.ingest.store import MetadataStore
from tests.helpers import TOPICS, sample_publications


@pytest.fixture
def store(tmp_path):
    db = MetadataStore(tmp_path / "pubs.db")
    db.upsert_publications(sample_publications())
    db.upsert_topics(TOPICS)
    yield db
    db.close()


@pytest.fixture
def empty_store(tmp_path):
    db = MetadataStore(tmp_path / "empty.db")
    yield db
    db.close()
