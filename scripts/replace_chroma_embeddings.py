#!/usr/bin/env python
"""Replace Chroma vectors with a new bge-m3 folder. Keeps SQLite topics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.load_precomputed import _rows_by_id, iter_shards
from src.config import get_settings
from src.ingest.store import MetadataStore
from src.retrieve.index import VectorIndex


def _missing(store: MetadataStore, object_ids: list[str]) -> list[str]:
    found: set[str] = set()
    conn = store.connection()
    step = 500
    for start in range(0, len(object_ids), step):
        batch = object_ids[start : start + step]
        marks = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"SELECT object_id FROM publications WHERE object_id IN ({marks})",
            batch,
        ).fetchall()
        found.update(row["object_id"] for row in rows)
    return [object_id for object_id in object_ids if object_id not in found]


def main() -> None:
    folder = Path.home() / "Downloads" / "results (2)" / "embeddings_bge_m3"
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    expected = int(meta["processed_records"])
    if meta.get("model") != "BAAI/bge-m3":
        raise ValueError(f"Expected BAAI/bge-m3, got {meta.get('model')}")
    if int(meta.get("dimensions", 0)) != 1024:
        raise ValueError(f"Expected 1024 dimensions, got {meta.get('dimensions')}")
    if meta.get("compute_dtype") != "float32" or meta.get("storage_dtype") != "float32":
        raise ValueError(
            f"Expected float32 compute and storage, got {meta.get('compute_dtype')} / {meta.get('storage_dtype')}"
        )

    settings = get_settings()
    store = MetadataStore(settings.sqlite_path)
    print("checking ids against sqlite", flush=True)
    total_ids = 0
    for suffix, ids, vectors in iter_shards(folder):
        if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[1] != 1024:
            raise ValueError(f"{suffix} has dtype {vectors.dtype} shape {vectors.shape}")
        missing = _missing(store, ids)
        if missing:
            raise KeyError(f"{len(missing)} ids from shard {suffix} are not in SQLite, first: {missing[0]}")
        total_ids += len(ids)
        print(f"  checked shard {suffix} {total_ids}", flush=True)
        del vectors
    if total_ids != expected:
        raise ValueError(f"metadata says {expected} records, shards have {total_ids}")

    index = VectorIndex(settings.chroma_path)
    old = index.collection.count()
    print(f"removing chroma collection with {old} vectors", flush=True)
    index.reset()

    print("writing float32 vectors", flush=True)
    written = 0
    for suffix, ids, vectors in iter_shards(folder):
        rows = _rows_by_id(store, ids)
        documents = []
        metadatas = []
        chunk_ids = []
        for object_id in ids:
            row = rows[object_id]
            chunk_ids.append(f"{object_id}::0")
            documents.append(row["text"])
            metadatas.append(
                {
                    "object_id": object_id,
                    "title": row["title"][:500],
                    "year": int(row["year"]),
                    "doi": row["doi"][:200],
                    "topic_id": -1,
                    "topic_label": "",
                    "author_keys": "|".join(row["author_keys"])[:2000],
                    "author_names": "|".join(row["author_names"])[:2000],
                    "chunk_index": 0,
                }
            )
        conn = store.connection()
        step = 500
        labels: dict[str, tuple[int, str]] = {}
        for start in range(0, len(ids), step):
            batch = ids[start : start + step]
            marks = ",".join("?" for _ in batch)
            for record in conn.execute(
                f"SELECT object_id, topic_id, topic_label FROM publications WHERE object_id IN ({marks})",
                batch,
            ):
                topic_id = record["topic_id"] if record["topic_id"] is not None else -1
                labels[record["object_id"]] = (int(topic_id), record["topic_label"] or "")
        for meta_row, object_id in zip(metadatas, ids):
            topic_id, topic_label = labels.get(object_id, (-1, ""))
            meta_row["topic_id"] = topic_id
            meta_row["topic_label"] = topic_label[:200]
        written += index.upsert_prepared(chunk_ids, documents, metadatas, vectors)
        print(f"  chroma shard {suffix} total {written}", flush=True)
        del vectors

    count = index.collection.count()
    if count != expected:
        raise RuntimeError(f"chroma has {count} vectors, expected {expected}")

    summary_path = settings.data_dir / "processed" / "build_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(
        {
            "publications": store.count_publications(),
            "chunks": count,
            "chroma": str(settings.chroma_path),
            "embeddings": str(folder),
            "model": "BAAI/bge-m3",
            "compute_dtype": "float32",
            "storage_dtype": "float32",
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    store.close()
    print(f"done {count} float32 vectors", flush=True)


if __name__ == "__main__":
    main()
