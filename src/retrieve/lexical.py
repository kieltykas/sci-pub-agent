"""Turn a question into an FTS5 query over title and keywords."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9ąćęłńóśźż]{3,}", re.IGNORECASE)
_STOP = frozenset(
    """
    a an and are for from how the this that with what when where who why
    oraz oraz czy jak jakie jaki jaka jakieś jest sa są się sie nie dla albo
    albo ten tej tego tych prac praca publikacji publikacje
    """.split()
)


def fts_match(text: str, limit: int = 8) -> str | None:
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN.findall(text or ""):
        token = raw.lower()
        if token in _STOP or token in seen:
            continue
        seen.add(token)
        tokens.append('"' + token.replace('"', "") + '"')
        if len(tokens) >= limit:
            break
    if not tokens:
        return None
    return " OR ".join(tokens)
