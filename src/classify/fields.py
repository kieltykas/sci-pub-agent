"""Six disciplines. Sharp classes may teach; the sponge class may not, until it earns it."""

from __future__ import annotations

import re
import unicodedata

import numpy as np

# Teacher order: a later class is not allowed to teach until the earlier ones
# have a hold-out that stays at or above the agreement target.
FIELD_ORDER: tuple[str, ...] = (
    "medyczne",
    "rolnicze",
    "inzynieryjne",
    "scisle_przyrodnicze",
    "humanistyczne",
    "spoleczne",
)

FIELD_LABELS: dict[str, str] = {
    "medyczne": "nauki medyczne i o zdrowiu",
    "rolnicze": "nauki rolnicze",
    "inzynieryjne": "nauki inżynieryjno-techniczne",
    "scisle_przyrodnicze": "nauki ścisłe i przyrodnicze",
    "humanistyczne": "nauki humanistyczne",
    "spoleczne": "nauki społeczne",
}

# Folded stems. Matched on title + keywords only, with a letter boundary,
# and only when exactly one field hits. Abstract is left out on purpose:
# it is long and pulls in neighbour fields.
_TERMS: dict[str, tuple[str, ...]] = {
    "medyczne": (
        "medycyn",
        "medicin",
        "medical",
        "kliniczn",
        "clinical",
        "pacjent",
        "patient",
        "chirurg",
        "onkolog",
        "pediatr",
        "farmac",
        "pharmac",
        "pielegniar",
        "nursing",
        "covid-19",
        "sars-cov-2",
        "diagnostyk",
        "leczeni",
        "treatment",
        "chorob",
        "disease",
        "szpital",
        "hospital",
        "psychiatr",
    ),
    "rolnicze": (
        "rolnictw",
        "rolnicz",
        "agricultur",
        "agronom",
        "zootech",
        "lesnictw",
        "forestry",
        "ogrodnictw",
        "uprawa roslin",
        "hodowla zwierz",
        "livestock",
        "gleboznaw",
        "zootechnik",
    ),
    "inzynieryjne": (
        "inzynier",
        "engineering",
        "mechanical properties",
        "mikrostruktur",
        "microstructur",
        "budownictw",
        "elektrotechn",
        "automatyk",
        "gornictw",
        "metalurg",
        "wytrzymalosc material",
        "inzynieria material",
    ),
    "scisle_przyrodnicze": (
        "matematyk",
        "mathematic",
        "fizyka",
        "physics",
        "chemia",
        "chemical",
        "informatyk",
        "computer science",
        "machine learning",
        "uczenie maszyn",
        "biologi",
        "genetyk",
        "ekologi",
        "ecology",
        "geologi",
        "geology",
        "klimat",
        "climate",
        "astronom",
        "astrofizyk",
    ),
    "humanistyczne": (
        "historia",
        "historii",
        "historiograf",
        "filozof",
        "philosoph",
        "literaturoznaw",
        "literary",
        "jezykoznaw",
        "linguist",
        "filolog",
        "archeolog",
        "teolog",
        "theology",
        "religioznaw",
        "kulturoznaw",
    ),
    "spoleczne": (
        "pedagog",
        "edukacj",
        "education",
        "socjolog",
        "sociolog",
        "psycholog",
        "prawo karne",
        "prawo cywilne",
        "sadownictw",
        "jurisprud",
        "zarzadzan",
        "management",
        "ekonom",
        "economic",
        "politolog",
        "political science",
        "kryminolog",
    ),
}

_FOLD = str.maketrans("ąćęłńóśźż", "acelnoszz")


def fold_text(text: str) -> str:
    raw = (text or "").lower().translate(_FOLD)
    stripped = unicodedata.normalize("NFKD", raw)
    return "".join(ch for ch in stripped if not unicodedata.combining(ch))


def _compile(terms: tuple[str, ...]) -> re.Pattern[str]:
    parts = []
    for term in terms:
        body = re.escape(term).replace(r"\ ", r"\s+")
        parts.append(rf"(?<![a-z0-9]){body}")
    return re.compile("|".join(parts))


COMPILED: dict[str, re.Pattern[str]] = {
    name: _compile(terms) for name, terms in _TERMS.items()
}

_JUNK = re.compile(r"(?<![a-z0-9])(?:biofield|trivedi)")


def seed_field(title: str, keywords: str) -> str | None:
    """Strict single-field seed, or None when the paper is mixed, junk, or blank."""
    text = fold_text(f"{title or ''} {keywords or ''}")
    if not text.strip() or _JUNK.search(text):
        return None
    hits = [name for name in FIELD_ORDER if COMPILED[name].search(text)]
    if len(hits) != 1:
        return None
    return hits[0]


def predict_field(bundle: dict, vector: np.ndarray) -> str | None:
    """Field of one normalized vector, or None when the margin is below the cut."""
    model = bundle["model"]
    threshold = float(bundle.get("threshold") or 0.0)
    if not np.isfinite(threshold):
        return None
    row = np.asarray(vector, dtype=np.float64).reshape(1, -1)
    proba = np.asarray(model.predict_proba(row)[0], dtype=np.float64)
    classes = [int(label) for label in model.classes_]
    if len(classes) < 2:
        return None
    order = np.argsort(proba)
    margin = float(proba[order[-1]] - proba[order[-2]])
    if margin < threshold:
        return None
    names = list(bundle.get("fields") or FIELD_ORDER)
    chosen = classes[int(order[-1])]
    if chosen < 0 or chosen >= len(names):
        return None
    return names[chosen]


def agreement_at_margin(
    y_true: np.ndarray,
    pred: np.ndarray,
    margin: np.ndarray,
    *,
    target: float = 0.90,
    min_count: int = 30,
) -> tuple[float, float]:
    """Lowest margin cut whose kept slice still agrees at ``target``.

    Returns ``(threshold, agreement)``. When no slice qualifies, the threshold
    is inf and the agreement is the full-sample agreement.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    margin = np.asarray(margin, dtype=np.float64)
    if len(y_true) == 0:
        return float("inf"), 0.0
    order = np.argsort(-margin)
    correct = (y_true[order] == pred[order]).astype(np.float64)
    prefix = np.cumsum(correct)
    counts = np.arange(1, len(order) + 1)
    ok = (counts >= min_count) & (prefix / counts >= target)
    if not np.any(ok):
        return float("inf"), float(correct.mean())
    last = int(np.max(np.flatnonzero(ok)))
    cut = float(margin[order[last]])
    return cut, float(prefix[last] / counts[last])
