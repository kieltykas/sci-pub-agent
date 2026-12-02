import numpy as np

from src.ingest.store import MetadataStore
from src.retrieve.lexical import fts_match
from src.retrieve.search import SearchRetriever, order_by_field
from src.schemas import Publication


def _store(tmp_path) -> MetadataStore:
    store = MetadataStore(tmp_path / "pubs.db")
    medical = Publication(object_id="med", title="Leczenie cukrzycy", year=2020)
    other = Publication(object_id="soc", title="Socjologia edukacji", year=2019)
    store.upsert_publications([medical, other])
    store._conn.execute(
        "UPDATE publications SET keywords = ? WHERE object_id = ?",
        ("cukrzyca | pacjent", "med"),
    )
    store._conn.execute(
        "UPDATE publications SET keywords = ? WHERE object_id = ?",
        ("edukacja | socjologia", "soc"),
    )
    store._conn.commit()
    store.ensure_search_indexes(tmp_path / "missing.jsonl")
    store._conn.executemany(
        "INSERT INTO publication_fields(object_id, field) VALUES (?, ?)",
        [("med", "medyczne"), ("soc", "spoleczne")],
    )
    store._conn.commit()
    return store


def test_fts_finds_a_keyword_and_respects_year(tmp_path):
    store = _store(tmp_path)
    match = fts_match("Leczenie cukrzyca")
    assert match is not None and "cukrzyca" in match
    hits = store.search_lexical(match, limit=5)
    assert [hit["metadata"]["object_id"] for hit in hits] == ["med"]
    assert store.search_lexical(match, limit=5, year=2019) == []


def test_field_puts_the_matching_paper_first():
    hits = [
        {"metadata": {"object_id": "soc"}},
        {"metadata": {"object_id": "blank"}},
        {"metadata": {"object_id": "med"}},
    ]
    ordered = order_by_field(
        hits,
        {"med": "medyczne", "soc": "spoleczne"},
        "medyczne",
    )
    assert [hit["metadata"]["object_id"] for hit in ordered] == ["med", "blank", "soc"]


def test_search_uses_words_field_and_reranker(tmp_path):
    store = _store(tmp_path)

    class FakeIndex:
        def query_embedding(self, embedding, top_k=5, where=None):
            return [
                {
                    "id": "soc::0",
                    "text": "Socjologia edukacji",
                    "metadata": {"object_id": "soc", "title": "Socjologia edukacji", "year": 2019},
                    "score": 0.99,
                    "distance": 0.01,
                },
                {
                    "id": "med::0",
                    "text": "Leczenie cukrzycy",
                    "metadata": {"object_id": "med", "title": "Leczenie cukrzycy", "year": 2020},
                    "score": 0.1,
                    "distance": 0.9,
                },
            ]

    def reverse(_query, hits):
        return list(reversed(hits))

    retriever = SearchRetriever(
        FakeIndex(),
        store,
        rerank=reverse,
        field_bundle=lambda _vector: "medyczne",
    )
    hits = retriever.search(
        "leczenie cukrzycy",
        top_k=2,
        use_field=True,
        embedding=np.zeros(4, dtype=np.float32),
    )
    assert hits[0]["metadata"]["object_id"] == "med"

    plain = SearchRetriever(
        FakeIndex(),
        store,
        rerank=reverse,
        field_bundle=None,
    )
    without = plain.search(
        "leczenie cukrzycy",
        top_k=2,
        use_field=False,
        embedding=np.zeros(4, dtype=np.float32),
    )
    assert without[0]["metadata"]["object_id"] == "soc"
