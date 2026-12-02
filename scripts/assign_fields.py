"""Train a field layer on sharp seeds, let only the sure classes teach, assign the rest."""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.load_precomputed import iter_shards
from src.classify.fields import (
    FIELD_LABELS,
    FIELD_ORDER,
    agreement_at_margin,
    seed_field,
)
from src.config import get_settings

CAP = 6000
TARGET = 0.90
EMBEDDINGS = Path.home() / "Downloads" / "results (2)" / "embeddings_bge_m3"


def _l2(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _seeds(db_path: Path) -> dict[str, str]:
    uri = db_path.resolve().as_posix()
    conn = sqlite3.connect(f"file:{uri}?mode=ro", uri=True)
    found: dict[str, str] = {}
    counts: Counter[str] = Counter()
    cursor = conn.execute("SELECT object_id, title, keywords FROM publications")
    seen = 0
    while True:
        batch = cursor.fetchmany(4000)
        if not batch:
            break
        for object_id, title, keywords in batch:
            seen += 1
            label = seed_field(title or "", keywords or "")
            if label is None:
                continue
            found[object_id] = label
            counts[label] += 1
        if seen % 100000 < 4000:
            print(f"  przeczytane {seen} ziarno {len(found)}", flush=True)
    conn.close()
    print("ziarno", dict(counts), "razem", len(found), flush=True)
    return found


def _sample_rows(
    seeds: dict[str, str],
    folder: Path,
) -> dict[str, list[np.ndarray]]:
    rng = random.Random(42)
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in FIELD_ORDER}
    seen: Counter[str] = Counter()
    for suffix, ids, vectors in iter_shards(folder):
        vectors = np.asarray(vectors, dtype=np.float32)
        for index, object_id in enumerate(ids):
            label = seeds.get(object_id)
            if label is None:
                continue
            seen[label] += 1
            bucket = buckets[label]
            row = np.array(vectors[index], dtype=np.float32, copy=True)
            if len(bucket) < CAP:
                bucket.append(row)
            else:
                slot = rng.randrange(seen[label])
                if slot < CAP:
                    bucket[slot] = row
        print(f"  shard {suffix}", flush=True)
        del vectors
    return buckets


def _split(
    buckets: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    train_parts = []
    test_parts = []
    y_train_parts = []
    y_test_parts = []
    local_rng = np.random.default_rng(42)
    kept: dict[str, int] = {}
    for class_index, name in enumerate(FIELD_ORDER):
        rows = buckets[name]
        if len(rows) < 40:
            print(f"  pomijam {name}: ziarno {len(rows)}", flush=True)
            continue
        matrix = _l2(np.vstack(rows))
        perm = local_rng.permutation(len(matrix))
        cut = max(1, int(len(matrix) * 0.8))
        train_parts.append(matrix[perm[:cut]])
        test_parts.append(matrix[perm[cut:]])
        y_train_parts.append(np.full(cut, class_index, dtype=np.int32))
        y_test_parts.append(np.full(len(matrix) - cut, class_index, dtype=np.int32))
        kept[name] = len(matrix)
    train = np.vstack(train_parts)
    test = np.vstack(test_parts)
    y_train = np.concatenate(y_train_parts)
    y_test = np.concatenate(y_test_parts)
    return train, y_train, test, y_test, kept


def _fit(train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(max_iter=400, C=4.0, solver="lbfgs", class_weight="balanced")
    model.fit(train, y_train)
    return model


def _scores(model: LogisticRegression, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proba = model.predict_proba(matrix)
    # Columns follow model.classes_, which may skip an unused field.
    full = np.zeros((len(matrix), len(FIELD_ORDER)), dtype=np.float64)
    for column, class_index in enumerate(model.classes_):
        full[:, int(class_index)] = proba[:, column]
    order = np.argsort(full, axis=1)
    pred = order[:, -1]
    margin = full[np.arange(len(full)), pred] - full[np.arange(len(full)), order[:, -2]]
    return pred, margin, full


def _per_class(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for class_index, name in enumerate(FIELD_ORDER):
        mask = y_true == class_index
        if not np.any(mask):
            continue
        out[name] = float((pred[mask] == class_index).mean())
    return out


def _collect_teachers(
    model: LogisticRegression,
    seeds: dict[str, str],
    folder: Path,
    threshold: float,
    allowed: set[str],
) -> dict[str, list[np.ndarray]]:
    rng = random.Random(7)
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in allowed}
    seen: Counter[str] = Counter()
    for suffix, ids, vectors in iter_shards(folder):
        vectors = _l2(np.asarray(vectors, dtype=np.float32))
        known = np.array([object_id in seeds for object_id in ids])
        if np.any(~known):
            pred, margin, _full = _scores(model, vectors[~known])
            free_ids = [object_id for object_id, is_seed in zip(ids, known) if not is_seed]
            for local, object_id in enumerate(free_ids):
                if float(margin[local]) < threshold:
                    continue
                name = FIELD_ORDER[int(pred[local])]
                if name not in allowed:
                    continue
                seen[name] += 1
                bucket = buckets[name]
                row = np.array(vectors[~known][local], dtype=np.float32, copy=True)
                if len(bucket) < CAP:
                    bucket.append(row)
                else:
                    slot = rng.randrange(seen[name])
                    if slot < CAP:
                        bucket[slot] = row
                del object_id
        print(f"  shard {suffix} nauczyciele {dict(seen)}", flush=True)
        del vectors
    return buckets


def _write_assignments(
    model: LogisticRegression,
    folder: Path,
    threshold: float,
    path: Path,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for suffix, ids, vectors in iter_shards(folder):
            vectors = _l2(np.asarray(vectors, dtype=np.float32))
            pred, margin, full = _scores(model, vectors)
            for index, object_id in enumerate(ids):
                name = FIELD_ORDER[int(pred[index])]
                sure = float(margin[index]) >= threshold
                label = name if sure else ""
                counts[label or "puste"] += 1
                handle.write(
                    json.dumps(
                        {
                            "object_id": object_id,
                            "field": label,
                            "field_label": FIELD_LABELS.get(label, ""),
                            "margin": round(float(margin[index]), 4),
                            "score": round(float(full[index, int(pred[index])]), 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"  zapis {suffix}", flush=True)
            del vectors
    return dict(counts)


def main() -> None:
    out_dir = ROOT / "data" / "processed" / "field_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("ziarno z tytulu i slow kluczowych", flush=True)
    seeds = _seeds(get_settings().sqlite_path)
    print("wektory ziarna", flush=True)
    buckets = _sample_rows(seeds, EMBEDDINGS)
    train, y_train, test, y_test, kept = _split(buckets)
    print("train", len(train), "test", len(test), "klasy", kept, flush=True)

    model = _fit(train, y_train)
    pred, margin, _full = _scores(model, test)
    accuracy = float((pred == y_test).mean())
    macro = float(f1_score(y_test, pred, average="macro", labels=list(range(len(FIELD_ORDER))), zero_division=0))
    cut, kept_agreement = agreement_at_margin(y_test, pred, margin, target=TARGET)
    per_class = _per_class(y_test, pred)
    print(
        f"ziarno: zgodnosc {accuracy:.3f}  macro-F1 {macro:.3f}  "
        f"prog {cut:.3f}  zgodnosc nad progiem {kept_agreement:.3f}",
        flush=True,
    )
    print("klasy", {name: round(value, 3) for name, value in per_class.items()}, flush=True)

    allowed = {
        name
        for name, value in per_class.items()
        if value >= TARGET and name in ("medyczne", "rolnicze", "inzynieryjne", "scisle_przyrodnicze")
    }
    # Humanities and social sciences teach only when they themselves clear the bar.
    for name in ("humanistyczne", "spoleczne"):
        if per_class.get(name, 0.0) >= TARGET:
            allowed.add(name)
    teachers: dict[str, int] = {}
    taught_accuracy = accuracy
    taught_macro = macro
    if allowed and np.isfinite(cut):
        print("nauczyciele z klas", sorted(allowed), flush=True)
        extra = _collect_teachers(model, seeds, EMBEDDINGS, cut, allowed)
        teachers = {name: len(rows) for name, rows in extra.items() if rows}
        parts = [train]
        labels = [y_train]
        for name, rows in extra.items():
            if not rows:
                continue
            parts.append(_l2(np.vstack(rows)))
            labels.append(np.full(len(rows), FIELD_ORDER.index(name), dtype=np.int32))
        taught = _fit(np.vstack(parts), np.concatenate(labels))
        pred_t, margin_t, _full_t = _scores(taught, test)
        taught_accuracy = float((pred_t == y_test).mean())
        taught_macro = float(
            f1_score(y_test, pred_t, average="macro", labels=list(range(len(FIELD_ORDER))), zero_division=0)
        )
        print(
            f"po nauczycielach: zgodnosc {taught_accuracy:.3f}  macro-F1 {taught_macro:.3f}",
            flush=True,
        )
        if taught_macro + 0.01 >= macro:
            model = taught
            pred, margin = pred_t, margin_t
            cut, kept_agreement = agreement_at_margin(y_test, pred, margin, target=TARGET)
            per_class = _per_class(y_test, pred)
        else:
            print("nauczyciele obniżyli sprawdzian, zostawiam model z ziarna", flush=True)
            teachers = {}
            taught_accuracy = accuracy
            taught_macro = macro

    report = {
        "fields": list(FIELD_ORDER),
        "labels": FIELD_LABELS,
        "seed_counts": {name: int(sum(1 for value in seeds.values() if value == name)) for name in FIELD_ORDER},
        "sampled": kept,
        "seed_agreement": round(accuracy, 4),
        "seed_macro_f1": round(macro, 4),
        "teacher_classes": sorted(allowed),
        "teachers_added": teachers,
        "after_teachers_agreement": round(taught_accuracy, 4),
        "after_teachers_macro_f1": round(taught_macro, 4),
        "threshold": None if not np.isfinite(cut) else round(cut, 4),
        "agreement_above_threshold": round(kept_agreement, 4),
        "per_class_holdout": {name: round(value, 4) for name, value in per_class.items()},
        "target": TARGET,
    }
    (out_dir / "field_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "fields": list(FIELD_ORDER), "threshold": cut}, out_dir / "field_classifier.joblib")

    if not np.isfinite(cut):
        print("brak progu 90%, przypisania nie zapisuję", flush=True)
        return
    print("przypisanie calego zbioru", flush=True)
    counts = _write_assignments(model, EMBEDDINGS, cut, out_dir / "field_assignments.jsonl")
    report["assigned"] = counts
    (out_dir / "field_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("zapisane", counts, flush=True)


if __name__ == "__main__":
    main()
