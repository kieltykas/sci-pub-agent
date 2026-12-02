import sqlite3
from pathlib import Path

from src.analytics.corpus_stats import compute_lexical, compute_overview


def _sample_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE publications (
            object_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            year INTEGER,
            doi TEXT,
            abstract TEXT,
            keywords TEXT,
            topic_id INTEGER,
            topic_label TEXT
        );
        CREATE TABLE authors (
            author_key TEXT PRIMARY KEY,
            name TEXT,
            last_name TEXT,
            orcid_id TEXT,
            uuid TEXT,
            object_id TEXT
        );
        CREATE TABLE authorships (
            object_id TEXT NOT NULL,
            author_key TEXT NOT NULL,
            position INTEGER NOT NULL,
            PRIMARY KEY (object_id, author_key)
        );
        """
    )
    conn.executemany(
        "INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "1",
                "The energy of Poland",
                2020,
                "10.1/a",
                "This paper studies energy and children.",
                "Poland | energy",
                0,
                "g",
            ),
            ("2", "", 2019, None, "", "", 0, "g"),
            (
                "3",
                "Machine learning",
                None,
                "10.2/b",
                "Learning machines.",
                "machine learning | Poland",
                1,
                "h",
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO authors VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("orcid:1", "Jan", "Kowalski", "0000-0001", None, None),
            ("name:jan kowalski", "Jan", "Kowalski", None, None, None),
            ("uuid:2", "Anna", "Nowak", None, "u2", None),
        ],
    )
    conn.executemany(
        "INSERT INTO authorships VALUES (?, ?, ?)",
        [("1", "orcid:1", 0), ("1", "uuid:2", 1), ("3", "name:jan kowalski", 0)],
    )
    conn.commit()
    conn.close()


def test_overview_counts_gaps_and_author_keys(tmp_path: Path):
    database = tmp_path / "publications.db"
    _sample_db(database)
    overview = compute_overview(database)
    assert overview["publications"] == 3
    assert overview["missing_title"] == 1
    assert overview["missing_year"] == 1
    assert overview["missing_doi"] == 1
    assert overview["publications_without_authors"] == 1
    assert overview["authors"] == 3
    assert overview["authors_with_orcid"] == 1
    assert overview["author_key_orcid"] == 1
    assert overview["author_key_name"] == 1
    assert overview["names_with_several_keys"] == 1
    assert overview["authorships"] == 3
    assert overview["years"] == [
        {"year": 2019, "publications": 1},
        {"year": 2020, "publications": 1},
    ]


def test_lexical_drops_function_words_and_keeps_keyword_phrases(tmp_path: Path):
    database = tmp_path / "publications.db"
    _sample_db(database)
    lexical = compute_lexical(database, top_n=10)
    content = dict(lexical["title"]["top_content"])
    assert "energy" in content
    assert "poland" in content
    assert "the" not in content
    phrases = dict(lexical["keyword_phrases"])
    assert phrases["poland"] == 2
    assert phrases["machine learning"] == 1
    assert lexical["rows"] == 3
    assert lexical["abstract"]["nonempty"] == 2
    assert lexical["rows"] - lexical["abstract"]["nonempty"] == 1
    assert lexical["rows"] - lexical["keywords"]["nonempty"] == 1
