"""Build the title/keyword index and load field labels. Does not touch vectors."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest.store import MetadataStore
from src.config import get_settings


def main() -> None:
    settings = get_settings()
    store = MetadataStore(settings.sqlite_path)
    print("indeks słów i dziedziny", flush=True)
    store.ensure_search_indexes()
    fts = store.connection().execute("SELECT count(*) AS c FROM publications_fts").fetchone()["c"]
    fields = store.connection().execute("SELECT count(*) AS c FROM publication_fields").fetchone()["c"]
    print(f"słowa {fts}  dziedziny {fields}", flush=True)
    store.close()


if __name__ == "__main__":
    main()
