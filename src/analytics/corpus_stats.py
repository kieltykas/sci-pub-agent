"""Descriptive statistics of the publication SQLite database.

The notebook and the analyst view both call these functions. They read the
database and do not modify it. A finished overview or word count is also
written next to the database so the analyst view can reopen it quickly.
"""

from __future__ import annotations

import heapq
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from src.config import get_settings

TOKEN_RE = re.compile(r"[0-9A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{2,}")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "we",
    "with", "oraz", "się", "sie", "na", "do", "od", "po", "za", "ze", "że", "ze",
    "jest", "są", "sa", "nie", "jak", "dla", "przez", "przy", "czy", "ale", "lub",
    "albo", "ten", "ta", "to", "te", "ich", "jego", "jej", "oraz", "już", "juz",
    "also", "can", "using", "used", "between", "than", "which", "were", "been",
    "have", "has", "had", "not", "our", "their", "these", "those", "such", "may",
    "more", "most", "other", "into", "over", "under", "about", "after", "before",
}


def connect_readonly(path: Path | None = None) -> sqlite3.Connection:
    database = Path(path or get_settings().sqlite_path)
    if not database.exists():
        raise FileNotFoundError(database)
    uri = database.resolve().as_posix()
    conn = sqlite3.connect(f"file:{uri}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _one(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> sqlite3.Row:
    return conn.execute(sql, params).fetchone()


def _cache_path(database: Path, name: str) -> Path:
    return database.parent / name


def compute_overview(path: Path | None = None) -> dict:
    """Counts, completeness, years, authors and stored group sizes.

    Does not read abstracts. Empty abstracts and word frequencies are counted
    in ``compute_lexical``, which walks the text once.
    """
    conn = connect_readonly(path)
    try:
        publications = _one(
            conn,
            """
            SELECT
                COUNT(*) AS publications,
                SUM(CASE WHEN title IS NULL OR title = '' THEN 1 ELSE 0 END) AS missing_title,
                SUM(CASE WHEN year IS NULL THEN 1 ELSE 0 END) AS missing_year,
                SUM(CASE WHEN doi IS NULL OR doi = '' THEN 1 ELSE 0 END) AS missing_doi,
                SUM(CASE WHEN year IS NOT NULL AND (year < 1900 OR year > 2026) THEN 1 ELSE 0 END) AS year_outside,
                MIN(year) AS min_year,
                MAX(year) AS max_year
            FROM publications
            """,
        )
        authors = _one(
            conn,
            """
            SELECT
                COUNT(*) AS authors,
                SUM(CASE WHEN orcid_id IS NOT NULL AND TRIM(orcid_id) != '' THEN 1 ELSE 0 END) AS with_orcid,
                SUM(CASE WHEN author_key LIKE 'orcid:%' THEN 1 ELSE 0 END) AS key_orcid,
                SUM(CASE WHEN author_key LIKE 'uuid:%' THEN 1 ELSE 0 END) AS key_uuid,
                SUM(CASE WHEN author_key LIKE 'oid:%' THEN 1 ELSE 0 END) AS key_oid,
                SUM(CASE WHEN author_key LIKE 'name:%' THEN 1 ELSE 0 END) AS key_name
            FROM authors
            """,
        )
        authorships = int(_one(conn, "SELECT COUNT(*) AS c FROM authorships")["c"])
        without_authors = int(
            _one(
                conn,
                """
                SELECT COUNT(*) AS c
                FROM publications AS p
                LEFT JOIN authorships AS a ON a.object_id = p.object_id
                WHERE a.object_id IS NULL
                """,
            )["c"]
        )
        same_name = int(
            _one(
                conn,
                """
                SELECT COUNT(*) AS c FROM (
                    SELECT LOWER(COALESCE(name, '')), LOWER(COALESCE(last_name, ''))
                    FROM authors
                    GROUP BY 1, 2
                    HAVING COUNT(DISTINCT author_key) > 1
                )
                """,
            )["c"]
        )
        per_paper, many_authors = collapse_author_histogram(
            [
            {"authors": int(row["n"]), "publications": int(row["c"])}
            for row in conn.execute(
                """
                SELECT n, COUNT(*) AS c FROM (
                    SELECT object_id, COUNT(*) AS n
                    FROM authorships
                    GROUP BY object_id
                )
                GROUP BY n
                ORDER BY n
                """
            )
            ]
        )
        top_authors = [
            {
                "name": f"{row['name'] or ''} {row['last_name'] or ''}".strip(),
                "publications": int(row["c"]),
            }
            for row in conn.execute(
                """
                SELECT a.name, a.last_name, COUNT(*) AS c
                FROM authorships AS s
                JOIN authors AS a ON a.author_key = s.author_key
                GROUP BY s.author_key
                ORDER BY c DESC
                LIMIT 20
                """
            )
        ]
        years = [
            {"year": int(row["year"]), "publications": int(row["c"])}
            for row in conn.execute(
                """
                SELECT year, COUNT(*) AS c
                FROM publications
                WHERE year IS NOT NULL
                GROUP BY year
                ORDER BY year
                """
            )
        ]
        groups = [
            {
                "topic_id": row["topic_id"],
                "label": row["topic_label"] or "",
                "publications": int(row["c"]),
            }
            for row in conn.execute(
                """
                SELECT topic_id, topic_label, COUNT(*) AS c
                FROM publications
                GROUP BY topic_id, topic_label
                ORDER BY c DESC
                """
            )
        ]
    finally:
        conn.close()

    def num(row: sqlite3.Row, key: str) -> int:
        value = row[key]
        return int(value or 0)

    return {
        "publications": num(publications, "publications"),
        "missing_title": num(publications, "missing_title"),
        "missing_year": num(publications, "missing_year"),
        "missing_doi": num(publications, "missing_doi"),
        "year_outside_1900_2026": num(publications, "year_outside"),
        "min_year": publications["min_year"],
        "max_year": publications["max_year"],
        "authors": num(authors, "authors"),
        "authors_with_orcid": num(authors, "with_orcid"),
        "author_key_orcid": num(authors, "key_orcid"),
        "author_key_uuid": num(authors, "key_uuid"),
        "author_key_oid": num(authors, "key_oid"),
        "author_key_name": num(authors, "key_name"),
        "authorships": authorships,
        "publications_without_authors": without_authors,
        "names_with_several_keys": same_name,
        "authors_per_publication": per_paper,
        "publications_with_many_authors": many_authors["publications"],
        "max_authors_on_one_publication": many_authors["max_authors_on_one_publication"],
        "top_authors": top_authors,
        "years": years,
        "groups": groups,
    }


def collapse_author_histogram(rows: list[dict], limit: int = 15) -> tuple[list[dict], dict]:
    """Keep small author counts. The long tail is summarized beside the table."""
    numeric = [row for row in rows if isinstance(row["authors"], int)]
    head = [row for row in numeric if row["authors"] <= limit]
    rest = [row for row in numeric if row["authors"] > limit]
    summary = {
        "publications": sum(row["publications"] for row in rest),
        "max_authors_on_one_publication": max((row["authors"] for row in rest), default=0),
    }
    return head, summary


def _median_from_hist(hist: list[int], total: int) -> int:
    if total <= 0:
        return 0
    goal = (total + 1) // 2
    running = 0
    for length, count in enumerate(hist):
        running += count
        if running >= goal:
            return length
    return len(hist) - 1


def compute_lexical(path: Path | None = None, *, top_n: int = 40) -> dict:
    """Word and keyword frequencies. Reads every publication once."""
    conn = connect_readonly(path)
    raw: dict[str, Counter[str]] = {
        "title": Counter(),
        "abstract": Counter(),
        "keywords": Counter(),
    }
    phrases: Counter[str] = Counter()
    lengths = {name: [0] * 20001 for name in ("title", "abstract", "keywords")}
    nonempty = {name: 0 for name in lengths}
    try:
        cursor = conn.execute(
            "SELECT title, abstract, keywords FROM publications"
        )
        while True:
            batch = cursor.fetchmany(2000)
            if not batch:
                break
            for title, abstract, keywords in batch:
                _accumulate(title or "", raw["title"], lengths["title"], nonempty, "title")
                _accumulate(abstract or "", raw["abstract"], lengths["abstract"], nonempty, "abstract")
                keyword_text = keywords or ""
                _accumulate(keyword_text, raw["keywords"], lengths["keywords"], nonempty, "keywords")
                for phrase in keyword_text.split("|"):
                    cleaned = " ".join(phrase.split()).strip().lower()
                    if cleaned:
                        phrases[cleaned] += 1
    finally:
        conn.close()

    report = {
        "rows": sum(lengths["title"]),
        "keyword_phrases": phrases.most_common(top_n),
    }
    for name, counter in raw.items():
        total_tokens = sum(counter.values())
        report[name] = {
            "nonempty": nonempty[name],
            "tokens": total_tokens,
            "unique": len(counter),
            "mean_chars": round(
                sum(length * count for length, count in enumerate(lengths[name]))
                / max(sum(lengths[name]), 1),
                1,
            ),
            "median_chars": _median_from_hist(lengths[name], sum(lengths[name])),
            "top_raw": counter.most_common(top_n),
            "top_content": _top_content(counter, top_n),
        }
    return report


def save_report(database: Path, kind: str, payload: dict) -> Path:
    target = _cache_path(database, f"corpus_{kind}.json")
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def load_report(database: Path, kind: str) -> dict | None:
    target = _cache_path(database, f"corpus_{kind}.json")
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def _top_content(counter: Counter[str], top_n: int) -> list[tuple[str, int]]:
    best: list[tuple[int, str]] = []
    for token, count in counter.items():
        if token in STOPWORDS:
            continue
        item = (count, token)
        if len(best) < top_n:
            heapq.heappush(best, item)
        elif item > best[0]:
            heapq.heapreplace(best, item)
    return [(token, count) for count, token in sorted(best, reverse=True)]


def _accumulate(
    text: str,
    counter: Counter[str],
    hist: list[int],
    nonempty: dict[str, int],
    field: str,
) -> None:
    length = min(len(text), 20000)
    hist[length] += 1
    if not text.strip():
        return
    nonempty[field] += 1
    counter.update(token.lower() for token in TOKEN_RE.findall(text))
