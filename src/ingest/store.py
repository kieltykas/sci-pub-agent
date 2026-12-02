from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from src.schemas import Publication


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS publications (
    object_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    year INTEGER,
    doi TEXT,
    abstract TEXT,
    keywords TEXT,
    topic_id INTEGER,
    topic_label TEXT
);

CREATE TABLE IF NOT EXISTS authors (
    author_key TEXT PRIMARY KEY,
    name TEXT,
    last_name TEXT,
    orcid_id TEXT,
    uuid TEXT,
    object_id TEXT
);

CREATE TABLE IF NOT EXISTS authorships (
    object_id TEXT NOT NULL,
    author_key TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY (object_id, author_key),
    FOREIGN KEY (object_id) REFERENCES publications(object_id),
    FOREIGN KEY (author_key) REFERENCES authors(author_key)
);

CREATE TABLE IF NOT EXISTS topics (
    topic_id INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    keywords TEXT
);

CREATE INDEX IF NOT EXISTS idx_pubs_year ON publications(year);
CREATE INDEX IF NOT EXISTS idx_pubs_topic ON publications(topic_id);
CREATE INDEX IF NOT EXISTS idx_authorships_author ON authorships(author_key);

CREATE TABLE IF NOT EXISTS publication_fields (
    object_id TEXT PRIMARY KEY,
    field TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fields_field ON publication_fields(field);

CREATE TABLE IF NOT EXISTS search_index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MetadataStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._ensure_search_text_column()
        self._conn.commit()

    def _ensure_search_text_column(self) -> None:
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(publications)")}
        if "search_text" not in columns:
            self._conn.execute("ALTER TABLE publications ADD COLUMN search_text TEXT")

    def close(self) -> None:
        self._conn.close()

    def reset(self) -> None:
        self._conn.executescript(
            """
            DELETE FROM authorships;
            DELETE FROM authors;
            DELETE FROM publications;
            DELETE FROM topics;
            DELETE FROM publication_fields;
            DELETE FROM search_index_meta;
            """
        )
        self._conn.execute("DROP TABLE IF EXISTS publications_fts")
        self._conn.commit()

    def upsert_publications(self, pubs: Iterable[Publication]) -> int:
        count = 0
        for pub in pubs:
            keywords = " | ".join(pub.keyword_list())
            self._conn.execute(
                """
                INSERT INTO publications(
                    object_id, title, year, doi, abstract, keywords, topic_id, topic_label, search_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(object_id) DO UPDATE SET
                    title=excluded.title,
                    year=excluded.year,
                    doi=excluded.doi,
                    abstract=excluded.abstract,
                    keywords=excluded.keywords,
                    topic_id=excluded.topic_id,
                    topic_label=excluded.topic_label,
                    search_text=excluded.search_text
                """,
                (
                    pub.object_id,
                    pub.title,
                    pub.year,
                    pub.doi,
                    pub.primary_abstract(),
                    keywords,
                    pub.topic_id,
                    pub.topic_label,
                    pub.publication_search_text(),
                ),
            )
            self._conn.execute("DELETE FROM authorships WHERE object_id = ?", (pub.object_id,))
            seen_authors: set[str] = set()
            for pos, author in enumerate(pub.authors):
                if author.author_key in seen_authors:
                    continue
                seen_authors.add(author.author_key)
                self._conn.execute(
                    """
                    INSERT INTO authors(author_key, name, last_name, orcid_id, uuid, object_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(author_key) DO UPDATE SET
                        name=excluded.name,
                        last_name=excluded.last_name,
                        orcid_id=COALESCE(excluded.orcid_id, authors.orcid_id),
                        uuid=COALESCE(excluded.uuid, authors.uuid),
                        object_id=COALESCE(excluded.object_id, authors.object_id)
                    """,
                    (
                        author.author_key,
                        author.name,
                        author.last_name,
                        author.orcid_id,
                        author.uuid,
                        author.object_id,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO authorships(object_id, author_key, position)
                    VALUES (?, ?, ?)
                    """,
                    (pub.object_id, author.author_key, pos),
                )
            count += 1
        self._conn.commit()
        return count

    def upsert_topics(self, topics: dict[int, dict]) -> None:
        for topic_id, info in topics.items():
            self._conn.execute(
                """
                INSERT INTO topics(topic_id, label, keywords)
                VALUES (?, ?, ?)
                ON CONFLICT(topic_id) DO UPDATE SET
                    label=excluded.label,
                    keywords=excluded.keywords
                """,
                (topic_id, info.get("label", f"topic_{topic_id}"), info.get("keywords", "")),
            )
        self._conn.commit()

    def count_publications(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM publications").fetchone()
        return int(row["c"])

    def year_span(self) -> tuple[Optional[int], Optional[int]]:
        row = self._conn.execute(
            "SELECT MIN(year) AS mn, MAX(year) AS mx FROM publications WHERE year IS NOT NULL"
        ).fetchone()
        return row["mn"], row["mx"]

    def count_directions(self) -> int:
        if self.has_fields():
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT field) AS c FROM publication_fields"
            ).fetchone()
            return int(row["c"])
        row = self._conn.execute(
            """
            SELECT COUNT(DISTINCT topic_id) AS c
            FROM publications
            WHERE topic_id IS NOT NULL
            """
        ).fetchone()
        return int(row["c"])

    def has_fields(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM publication_fields LIMIT 1"
        ).fetchone()
        return row is not None

    def field_counts(self, year: Optional[int] = None) -> list[tuple[str, int]]:
        if year is None:
            rows = self._conn.execute(
                """
                SELECT field, COUNT(*) AS n
                FROM publication_fields
                GROUP BY field
                ORDER BY n DESC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT f.field AS field, COUNT(*) AS n
                FROM publication_fields f
                JOIN publications p ON p.object_id = f.object_id
                WHERE p.year = ?
                GROUP BY f.field
                ORDER BY n DESC
                """,
                (year,),
            ).fetchall()
        return [(row["field"], int(row["n"])) for row in rows]

    def authors_for(self, object_ids: list[str]) -> dict[str, list[str]]:
        ids = [str(item) for item in object_ids if item]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"""
            SELECT a.object_id, au.name, au.last_name
            FROM authorships a
            JOIN authors au ON au.author_key = a.author_key
            WHERE a.object_id IN ({marks})
            ORDER BY a.object_id, a.position
            """,
            ids,
        ).fetchall()
        found: dict[str, list[str]] = {}
        for row in rows:
            name = f"{row['name']} {row['last_name']}".strip()
            bucket = found.setdefault(row["object_id"], [])
            if name and name not in bucket:
                bucket.append(name)
        return found

    def abstracts_for(
        self, object_ids: list[str], limit: int | None = 500
    ) -> dict[str, str]:
        ids = [str(item) for item in object_ids if item]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        if limit is None:
            column = "abstract"
            params: list = ids
        else:
            column = "substr(abstract, 1, ?)"
            params = [int(limit), *ids]
        rows = self._conn.execute(
            f"""
            SELECT object_id, {column} AS abstract
            FROM publications
            WHERE object_id IN ({marks})
            """,
            params,
        ).fetchall()
        return {
            row["object_id"]: (row["abstract"] or "").strip()
            for row in rows
            if (row["abstract"] or "").strip()
        }

    def unlabeled_publications(self, year: Optional[int] = None) -> int:
        if year is None:
            labeled = self._conn.execute(
                "SELECT COUNT(*) AS n FROM publication_fields"
            ).fetchone()["n"]
            return self.count_publications() - int(labeled)
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM publications p
            LEFT JOIN publication_fields f ON f.object_id = p.object_id
            WHERE f.object_id IS NULL AND p.year = ?
            """,
            (year,),
        ).fetchone()
        return int(row["n"])

    def trend_year_span(
        self, year_min: int = 1900, year_max: int = 2026
    ) -> tuple[Optional[int], Optional[int]]:
        row = self._conn.execute(
            """
            SELECT MIN(year) AS mn, MAX(year) AS mx
            FROM publications
            WHERE year >= ? AND year <= ?
            """,
            (year_min, year_max),
        ).fetchone()
        return row["mn"], row["mx"]

    def fetch_publication(self, object_id: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM publications WHERE object_id = ?", (object_id,)
        ).fetchone()

    def search_authors(self, query: str, limit: int = 10) -> list[sqlite3.Row]:
        import unicodedata

        def fold(s: str) -> str:
            s = unicodedata.normalize("NFKD", s or "")
            return "".join(c for c in s if not unicodedata.combining(c)).lower()

        needle = fold(query.strip())
        if not needle:
            return []
        rows = list(self._conn.execute("SELECT * FROM authors"))
        scored: list[tuple[int, sqlite3.Row]] = []
        for row in rows:
            full = fold(f"{row['name']} {row['last_name']}")
            rev = fold(f"{row['last_name']} {row['name']}")
            last = fold(row["last_name"] or "")
            first = fold(row["name"] or "")
            if needle in full or needle in rev or needle in last or needle in first:
                # Prefer last-name hits
                score = 0 if needle == last or needle in last else 1
                scored.append((score, row))
        scored.sort(key=lambda x: (x[0], fold(x[1]["last_name"] or "")))
        return [r for _, r in scored[:limit]]

    def connection(self) -> sqlite3.Connection:
        return self._conn

    def ensure_search_indexes(self, assignments_path: Optional[Path] = None) -> None:
        """Build the title/keyword index and the field table once.

        The vector collection stays as it is. Later calls return immediately.
        """
        if self._meta("fts_ready") != "1":
            self._build_fts()
            self._set_meta("fts_ready", "1")
        if self._meta("fields_ready") != "1":
            self._load_fields(assignments_path)
            self._set_meta("fields_ready", "1")

    def _meta(self, key: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT value FROM search_index_meta WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row["value"])

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            INSERT INTO search_index_meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        self._conn.commit()

    def _build_fts(self) -> None:
        self._conn.execute("DROP TABLE IF EXISTS publications_fts")
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE publications_fts USING fts5(
                object_id UNINDEXED,
                title,
                keywords,
                tokenize = 'unicode61 remove_diacritics 2'
            )
            """
        )
        cursor = self._conn.execute(
            "SELECT object_id, title, keywords FROM publications"
        )
        pending: list[tuple[str, str, str]] = []
        inserted = 0
        while True:
            rows = cursor.fetchmany(2000)
            if not rows:
                break
            pending.extend(
                (row["object_id"], row["title"] or "", row["keywords"] or "")
                for row in rows
            )
            if len(pending) >= 10000:
                self._conn.executemany(
                    "INSERT INTO publications_fts(object_id, title, keywords) VALUES (?, ?, ?)",
                    pending,
                )
                self._conn.commit()
                inserted += len(pending)
                pending.clear()
                print(f"  indeks słów {inserted}", flush=True)
        if pending:
            self._conn.executemany(
                "INSERT INTO publications_fts(object_id, title, keywords) VALUES (?, ?, ?)",
                pending,
            )
            self._conn.commit()

    def _load_fields(self, assignments_path: Optional[Path]) -> None:
        import json

        path = assignments_path
        if path is None:
            path = (
                self.path.parent / "field_model" / "field_assignments.jsonl"
            )
        self._conn.execute("DELETE FROM publication_fields")
        if not path.exists():
            self._conn.commit()
            return
        pending: list[tuple[str, str]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                field_name = (row.get("field") or "").strip()
                object_id = row.get("object_id")
                if not field_name or not object_id:
                    continue
                pending.append((str(object_id), field_name))
                if len(pending) >= 10000:
                    self._conn.executemany(
                        "INSERT INTO publication_fields(object_id, field) VALUES (?, ?)",
                        pending,
                    )
                    pending.clear()
        if pending:
            self._conn.executemany(
                "INSERT INTO publication_fields(object_id, field) VALUES (?, ?)",
                pending,
            )
        self._conn.commit()

    def fields_for(self, object_ids: list[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        step = 500
        for start in range(0, len(object_ids), step):
            batch = [object_id for object_id in object_ids[start : start + step] if object_id]
            if not batch:
                continue
            marks = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT object_id, field FROM publication_fields WHERE object_id IN ({marks})",
                batch,
            ).fetchall()
            for row in rows:
                found[row["object_id"]] = row["field"]
        return found

    def search_lexical(
        self,
        match: str,
        limit: int = 30,
        year: Optional[int] = None,
    ) -> list[dict]:
        if not match.strip():
            return []
        if year is None:
            rows = self._conn.execute(
                """
                SELECT object_id, bm25(publications_fts) AS score
                FROM publications_fts
                WHERE publications_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (match, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT f.object_id AS object_id, bm25(publications_fts) AS score
                FROM publications_fts AS f
                JOIN publications AS p ON p.object_id = f.object_id
                WHERE publications_fts MATCH ?
                  AND p.year = ?
                ORDER BY score
                LIMIT ?
                """,
                (match, year, limit),
            ).fetchall()
        if not rows:
            return []
        ids = [row["object_id"] for row in rows]
        marks = ",".join("?" for _ in ids)
        details = {
            row["object_id"]: row
            for row in self._conn.execute(
                f"""
                SELECT object_id, title, year, doi, keywords, substr(abstract, 1, 600) AS snippet
                FROM publications
                WHERE object_id IN ({marks})
                """,
                ids,
            ).fetchall()
        }
        hits: list[dict] = []
        for row in rows:
            detail = details.get(row["object_id"])
            if detail is None:
                continue
            text = "\n\n".join(
                part
                for part in (
                    detail["title"] or "",
                    detail["keywords"] or "",
                    detail["snippet"] or "",
                )
                if part
            )
            hits.append(
                {
                    "id": f"{detail['object_id']}::0",
                    "text": text,
                    "metadata": {
                        "object_id": detail["object_id"],
                        "title": detail["title"] or "",
                        "year": detail["year"] if detail["year"] is not None else -1,
                        "doi": detail["doi"] or "",
                        "topic_id": -1,
                        "topic_label": "",
                        "author_keys": "",
                        "author_names": "",
                        "chunk_index": 0,
                    },
                    "distance": None,
                    "score": -float(row["score"]),
                }
            )
        return hits
