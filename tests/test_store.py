import sqlite3

from src.ingest.store import MetadataStore
from src.schemas import Author, Publication


def _authorships(store, object_id):
    return [
        (r["author_key"], r["position"])
        for r in store.connection().execute(
            "SELECT author_key, position FROM authorships WHERE object_id = ? ORDER BY position",
            (object_id,),
        )
    ]


def test_schema_and_search_text_column(empty_store):
    conn = empty_store.connection()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"publications", "authors", "authorships", "topics"} <= tables
    columns = {r[1] for r in conn.execute("PRAGMA table_info(publications)")}
    assert "search_text" in columns


def test_old_database_gets_search_text_column(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE publications (object_id TEXT PRIMARY KEY, title TEXT NOT NULL, year INTEGER,"
        " doi TEXT, abstract TEXT, keywords TEXT, topic_id INTEGER, topic_label TEXT)"
    )
    conn.commit()
    conn.close()
    store = MetadataStore(path)
    columns = {r[1] for r in store.connection().execute("PRAGMA table_info(publications)")}
    assert "search_text" in columns
    store.close()
    MetadataStore(path).close()


def test_creates_parent_directory(tmp_path):
    store = MetadataStore(tmp_path / "nested" / "dir" / "x.db")
    assert (tmp_path / "nested" / "dir" / "x.db").exists()
    store.close()


def test_counts_and_spans(store):
    assert store.count_publications() == 4
    assert store.year_span() == (2000, 2916)
    assert store.trend_year_span() == (2000, 2010)
    assert store.trend_year_span(2005, 2020) == (2010, 2010)
    assert store.count_directions() == 2


def test_empty_store_spans(empty_store):
    assert empty_store.count_publications() == 0
    assert empty_store.year_span() == (None, None)
    assert empty_store.count_directions() == 0


def test_upsert_stores_derived_columns(store):
    row = store.fetch_publication("p1")
    assert row["title"] == "Neutrino oscillations in reactor experiments"
    assert row["abstract"] == "Reactor neutrino abstract"
    assert row["keywords"] == "neutrino | oscillation"
    assert row["search_text"].startswith("Neutrino oscillations")
    assert store.fetch_publication("missing") is None


def test_upsert_replaces_authorships_and_updates_fields(store):
    assert _authorships(store, "p2") == [
        ("orcid:0000-0001-0000-0001", 0),
        ("uuid:uu-jan", 1),
        ("name:nowak|anna", 2),
    ]
    changed = Publication(
        object_id="p2",
        title="Renamed",
        year=2011,
        authors=[Author(name="Anna", last_name="Nowak")],
    )
    assert store.upsert_publications([changed]) == 1
    assert store.count_publications() == 4
    assert store.fetch_publication("p2")["title"] == "Renamed"
    assert _authorships(store, "p2") == [("name:nowak|anna", 0)]


def test_duplicate_author_in_one_paper_is_stored_once(empty_store):
    ada = Author(name="Ada", last_name="L", orcid_id="1")
    empty_store.upsert_publications(
        [Publication(object_id="x", title="X", authors=[ada, ada])]
    )
    assert _authorships(empty_store, "x") == [("orcid:1", 0)]


def test_author_upsert_keeps_known_identifiers(empty_store):
    first = Author(object_id="o1", name="Jan", last_name="K", uuid="u1")
    again = Author(name="Janek", last_name="K", uuid="u1")
    empty_store.upsert_publications([Publication(object_id="a", title="A", authors=[first])])
    empty_store.upsert_publications([Publication(object_id="b", title="B", authors=[again])])
    row = empty_store.connection().execute(
        "SELECT * FROM authors WHERE author_key = 'uuid:u1'"
    ).fetchone()
    assert row["name"] == "Janek"
    assert row["object_id"] == "o1"


def test_upsert_topics_insert_and_update(empty_store):
    empty_store.upsert_topics({0: {"label": "a", "keywords": "k"}, 1: {}})
    empty_store.upsert_topics({0: {"label": "b"}})
    rows = {
        r["topic_id"]: (r["label"], r["keywords"])
        for r in empty_store.connection().execute("SELECT * FROM topics")
    }
    assert rows == {0: ("b", ""), 1: ("topic_1", "")}


def test_reset_clears_everything(store):
    store.reset()
    conn = store.connection()
    for table in ("publications", "authors", "authorships", "topics"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


class TestSearchAuthors:
    def test_matches_last_name_first_name_and_full_name(self, store):
        assert [r["last_name"] for r in store.search_authors("lovelace")] == ["Lovelace"]
        assert [r["last_name"] for r in store.search_authors("Ada")] == ["Lovelace"]
        assert [r["last_name"] for r in store.search_authors("Jan Kowalski")] == ["Kowalski"]
        assert [r["last_name"] for r in store.search_authors("Kowalski Jan")] == ["Kowalski"]

    def test_empty_and_unknown(self, store):
        assert store.search_authors("   ") == []
        assert store.search_authors("Nobody") == []

    def test_last_name_hits_rank_first_and_limit(self, empty_store):
        people = [
            Author(name="Nowak", last_name="Zieliński", uuid="1"),
            Author(name="Piotr", last_name="Nowak", uuid="2"),
            Author(name="Adam", last_name="Nowakowski", uuid="3"),
        ]
        empty_store.upsert_publications([Publication(object_id="x", title="X", authors=people)])
        found = empty_store.search_authors("nowak")
        assert [r["last_name"] for r in found] == ["Nowak", "Nowakowski", "Zieliński"]
        assert len(empty_store.search_authors("nowak", limit=1)) == 1

    def test_ignores_diacritics(self, empty_store):
        empty_store.upsert_publications(
            [
                Publication(
                    object_id="x",
                    title="X",
                    authors=[Author(name="Żaneta", last_name="Ćwik", uuid="z")],
                )
            ]
        )
        assert [r["name"] for r in empty_store.search_authors("zaneta cwik")] == ["Żaneta"]
        assert [r["name"] for r in empty_store.search_authors("ĆWIK")] == ["Żaneta"]
