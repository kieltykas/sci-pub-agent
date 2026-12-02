from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from src.analytics.tools import AnalyticsTools
from src.config import get_settings
from src.llm.client import LLMClient
from src.translate import into_question_language


class SupportsSearch(Protocol):
    def search(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[dict] = None,
        **kwargs: Any,
    ) -> list[dict]: ...


SYSTEM_PROMPT = """Jesteś Sci-Pub Agent. Odpowiadasz na pytania o wczytany zbiór publikacji naukowych.

Zasady:
- Odpowiedz na OSTATNIE pytanie. Poprzedni temat zostaw, chyba że użytkownik mówi „ta praca”, „ten autor” albo „to samo”.
- Fakty bierz wyłącznie z listy źródeł i z wyników narzędzi. Nie dopisuj znaczenia, historii ani ocen, których nie ma w źródle.
- Pisz w języku pytania. Najwyżej cztery zdania albo krótka lista tytułów.
- Bez powitania, bez „witaj ponownie” i bez pytania na końcu.
- Cytuj tylko numery z listy, w formie [n] tytuł (rok).
- Gdy pytanie jest o książki, a źródła są artykułami, powiedz to i podaj najbliższe tytuły ze zbioru.
- Gdy tytuły słabo pasują do pytania, napisz to w pierwszym zdaniu. Nie opisuj ich tak, jakby odpowiadały wprost.
- Przy wzorcu rozwoju użyj pola pattern: wzrost, spadek albo podobny poziom. Puste pattern oznacza jeden rok, nie wieloletni trend.
"""

REWRITE_PROMPT = """Na podstawie historii rozmowy i OSTATNIEJ wiadomości użytkownika przygotuj samodzielne zapytanie do systemu publikacji naukowych.

Zwróć WYŁĄCZNIE poprawny JSON (bez markdown):
{"standalone_query": "...", "intent": "semantic|trend|author|coauthor|direction_authors|chitchat|off_topic", "language": "pl|en"}

Reguły intent:
- chitchat — powitanie, small-talk, meta o asystencie bez pytania o dane
- off_topic — pytanie niezwiązane ze zbiorem publikacji
- trend — popularność tematów, trendy w czasie, wzorzec rozwoju, top topics
- author — profil autora LUB lista autorów konkretnej publikacji („kto napisał tę pracę”)
- direction_authors — kto publikuje w danym kierunku
- coauthor — współautorzy / sieć współautorstwa osoby
- semantic — wyszukiwanie / treść / streszczenie publikacji

standalone_query: pełne pytanie bez zaimków.
Jeśli ostatnia wiadomość nazywa nowy temat, zapytanie jest tylko o ten temat. Nie doklejaj poprzedniego.
Poprzedni temat dopisz wyłącznie przy zaimku: ta praca, ten autor, to samo, współautorzy tej osoby.
Zachowaj język użytkownika. Jeśli to tylko powitanie, intent=chitchat i krótkie standalone_query.
"""


@dataclass
class AgentResponse:
    answer: str
    intent: str
    sources: list[dict] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    chart: Optional[dict] = None
    rewritten_query: Optional[str] = None


def classify_intent(question: str) -> str:
    """Fast regex router (also used by tests / eval). Prefer LLM rewrite when history exists."""
    q = question.lower().strip()
    if _looks_like_chitchat(q):
        return "chitchat"
    if _looks_off_topic(q):
        return "off_topic"
    if re.search(
        r"kto\s+publikuje|autorzy\s+kierunku|autorzy\s+tematu|"
        r"who\s+publishes|authors?\s+(?:in|of)\s+(?:the\s+)?(?:direction|topic|field)",
        q,
    ):
        return "direction_authors"
    if re.search(r"wsp[oó][lł]autor(?:zy|ów)?", q) or re.search(
        r"co-?authors?\s+of\b", q
    ):
        return "coauthor"
    if re.search(
        r"autor(?:zy|ów)?\s+(?:tej\s+|tej\s+samej\s+)?(?:pracy|publikacji|paper)|"
        r"authors?\s+of\b|who\s+wrote\b|kto\s+(?:napisa[łl]|jest\s+autorem)",
        q,
    ):
        return "author"
    if re.search(
        r"profil autora|author profile|kto (jest|napisa)|publications by|"
        r"profil\s+autora|\bauthor\b.*\bprofile\b",
        q,
    ):
        return "author"
    if re.search(
        r"trend|popularno[sś][cć]|top topic|najpopular|dominuj[aą]c|kierunk|wzorzec",
        q,
    ):
        return "trend"
    if re.search(r"temat|topic|klasyfik|cluster", q) and re.search(
        r"ile|list|top|najcz[eę]|domin", q
    ):
        return "trend"
    return "semantic"


def _standalone_shift(question: str) -> Optional[str]:
    """A new subject after „a” or „ale”, searched on its own.

    Pronouns and bare follow-ups („a współautorzy?”, „a kto napisał tę pracę?”)
    still go through the rewrite, because they need the previous turn.
    """
    match = re.match(
        r"^(?:a|ale|i|oraz|and|also)\s+(.+)$",
        question.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    rest = match.group(1).strip(" ?.,!")
    if not rest:
        return None
    if re.fullmatch(r"(?:w\s+)?(?:roku\s+)?(?:19|20)\d{2}", rest, flags=re.IGNORECASE):
        return None
    if re.search(
        r"\b("
        r"tej|tego|ten|ta|to|tamten|tamta|tamto|niej|niego|nim|"
        r"on|ona|jego|jej|ich|"
        r"this|that|those|it|same|"
        r"wsp[oó][lł]autor|co-?author|"
        r"autor(?:zy|ów|a)?|"
        r"prac[aęy]|publikacj"
        r")\b",
        rest,
        flags=re.IGNORECASE,
    ):
        return None
    return rest


def _looks_like_followup(question: str) -> bool:
    q = question.lower().strip()
    if re.match(r"^(a |i |and |also |oraz )\b", q):
        return True
    return bool(
        re.search(
            r"\b("
            r"tej\s+pracy|tej\s+publikacji|tego\s+autora|tych\s+autor|"
            r"tamten|tamta|tamto|"
            r"that\s+paper|this\s+paper|that\s+author|those\s+authors|"
            r"the\s+same|that\s+one|this\s+one"
            r")\b",
            q,
        )
    )


def _looks_off_topic(q: str) -> bool:
    """Questions that are not about the publication collection."""
    if re.search(
        r"\b(publikac|paper|papers|autor|author|kierunk|topic|abstrakt|doi|temat)\b",
        q,
    ):
        return False
    return bool(
        re.search(
            r"pogod|przepis na |opowiedz(?: mi)? żart|tell me a joke|"
            r"what'?s the weather|who won the (?:game|match)|"
            r"stolica francji|capital of france|kurs dolara",
            q,
        )
    )


def _looks_like_chitchat(q: str) -> bool:
    return bool(
        re.fullmatch(
            r"(co\s+tam|cze[sś][cć]|hej|haj|siema|siemka|elo|yo|"
            r"dzie[nń]\s*dobry|dobry\s*wiecz[oó]r|hejka|"
            r"hi|hello|hey|howdy|what'?s\s+up|sup|yo|"
            r"jak\s+si[eę]\s+masz|how\s+are\s+you|"
            r"dzi[eę]kuj[eę]|dzi[eę]ki|thanks|thank\s+you|"
            r"ok|okay|jasne|rozumiem|super|fajnie)\s*[!?.…]*",
            q,
        )
    )


def _extract_year(question: str) -> Optional[int]:
    m = re.search(r"\b(19|20)\d{2}\b", question)
    return int(m.group(0)) if m else None


def _trend_window(question: str, end_year: int = 2026) -> tuple[int, int]:
    """Last 10 years, unless the question names another span."""
    span = re.search(
        r"\b((?:19|20)\d{2})\s*[-–—]\s*((?:19|20)\d{2})\b",
        question,
    )
    if span:
        start, stop = int(span.group(1)), int(span.group(2))
        if start > stop:
            start, stop = stop, start
        return start, min(stop, end_year)
    named = re.search(
        r"ostatni(?:ch|e|a)?\s+(\d{1,2})\s+lat",
        question,
        flags=re.IGNORECASE,
    )
    if named:
        years = max(2, min(int(named.group(1)), 40))
        return end_year - years + 1, end_year
    since = re.search(r"\bod\s+((?:19|20)\d{2})\b", question, flags=re.IGNORECASE)
    if since:
        return int(since.group(1)), end_year
    return end_year - 9, end_year


def _count_course(year_from: int, year_to: int, counted: dict[int, int]) -> str:
    """Every year in the window, then the rises and falls. Numbers stay out of the model."""
    years = list(range(year_from, year_to + 1))
    if not years:
        return ""
    pairs = [(year, int(counted.get(year, 0))) for year in years]
    listing = ", ".join(f"{year}: {count}" for year, count in pairs)
    if len(pairs) == 1:
        year, count = pairs[0]
        return f"W {year} jest {count} prac."
    sentence = _course_sentence(pairs)
    return f"Liczba prac rok po roku: {listing}. {sentence}".strip()


def _course_sentence(pairs: list[tuple[int, int]]) -> str:
    if len(pairs) < 2:
        return ""
    runs: list[tuple[tuple[int, int], tuple[int, int], int]] = []
    start = 0
    direction = 0
    for index in range(1, len(pairs)):
        delta = pairs[index][1] - pairs[index - 1][1]
        step = 1 if delta > 0 else (-1 if delta < 0 else 0)
        if index == 1:
            direction = step
            continue
        if step == 0 or step == direction or direction == 0:
            if direction == 0:
                direction = step
            continue
        runs.append((pairs[start], pairs[index - 1], direction))
        start = index - 1
        direction = step
    runs.append((pairs[start], pairs[-1], direction))
    bits = []
    for (year_a, count_a), (year_b, count_b), way in runs:
        if year_a == year_b:
            continue
        if way > 0:
            verb = "rośnie"
        elif way < 0:
            verb = "spada"
        else:
            verb = "trzyma ten sam poziom"
        bits.append(f"od {year_a} ({count_a}) do {year_b} ({count_b}) {verb}")
    if not bits:
        return ""
    sentence = ", ".join(bits)
    return sentence[0].upper() + sentence[1:] + "."


def _extract_author_query(question: str) -> str:
    patterns = [
        r"wsp[oó][lł]autor(?:zy|ów)?(?:\s+dla)?\s+(.+)$",
        r"co-?authors?(?:\s+of)?\s+(.+)$",
        r"profil(?:\s+autora)?\s+(.+)$",
        r"author(?:\s+profile)?\s+(.+)$",
        r"publikacje\s+(.+)$",
        r"publications?\s+by\s+(.+)$",
    ]
    for pat in patterns:
        m = re.search(pat, question, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip(" ?.,")
    tokens = re.findall(r"[A-ZÁĄĆĘŁŃÓŚŹŻ][\wÁĄĆĘŁŃÓŚŹŻáąćęłńóśźż\-]+", question)
    if tokens:
        return " ".join(tokens[-2:])
    return question.strip()


def _extract_direction_query(question: str) -> str:
    patterns = [
        r"(?:w\s+)?kierunku\s+(.+)$",
        r"(?:w\s+)?kierunkiem\s+(.+)$",
        r"(?:of\s+)?(?:the\s+)?direction\s+(.+)$",
        r"(?:in\s+)?(?:the\s+)?(?:topic|field)\s+(.+)$",
        r"(?:w\s+)?temacie\s+(.+)$",
    ]
    for pat in patterns:
        m = re.search(pat, question, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip(" ?.,")
    return question.strip(" ?.,")


def _direction_is_explicit(question: str) -> bool:
    name = _extract_direction_query(question).lower()
    return bool(name) and name not in {"tym", "tego", "tej", "this", "that", "it"}


def _extract_topic_query(question: str) -> str:
    m = re.search(
        r"(?:temat(?:u|cie)?|topic|trend(?:y|zie)?(?:\s+dla)?)\s+(.+)$",
        question,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(" ?.,")
    cleaned = re.sub(
        r"\b(jaki|jakie|jak|jest|są|the|what|are|is|trend|trendy|temat|topic)\b",
        " ",
        question,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" ?.,") or question


def _normalize_history(history: Optional[list[dict]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for turn in history or []:
        role = (turn.get("role") or "").strip()
        content = (turn.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        # Strip UI metadata that may have leaked into older sessions
        content = re.sub(r"\n*_intent:\s*`[^`]+`_\s*$", "", content).strip()
        out.append({"role": role, "content": content[:4000]})
    return out[-40:]


def _parse_rewrite_json(raw: str) -> Optional[dict[str, str]]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    intent = str(data.get("intent") or "semantic").lower().strip()
    if intent not in {
        "semantic",
        "trend",
        "author",
        "coauthor",
        "direction_authors",
        "chitchat",
        "off_topic",
    }:
        intent = "semantic"
    query = str(data.get("standalone_query") or "").strip()
    if not query:
        return None
    return {"standalone_query": query, "intent": intent}


def _off_topic_answer(question: str) -> str:
    english = bool(re.search(r"\b(the|what|who|how|weather|joke|capital)\b", question.lower()))
    if english and not re.search(r"[ąćęłńóśźż]", question.lower()):
        return (
            "That question is outside the loaded publication set. "
            "You can ask, for example:\n"
            "- What are the dominant research directions?\n"
            "- How does the number of papers in a direction change over the years?\n"
            "- Author profile by name"
        )
    return (
        "To pytanie nie dotyczy wczytanego zbioru publikacji. "
        "Mogę pomóc na przykład tak:\n"
        "- Jakie kierunki dominują w zbiorze?\n"
        "- Jak zmienia się liczba prac w wybranym kierunku?\n"
        "- Profil autora po imieniu i nazwisku"
    )


def _slim_tools(tool_results: dict) -> dict:
    """Drop paper lists from the prompt. The numbers and titles stay."""
    slim: dict = {}
    for key, value in tool_results.items():
        if not isinstance(value, dict):
            slim[key] = value
            continue
        copy = {
            item_key: item
            for item_key, item in value.items()
            if item_key not in {"publications"}
        }
        authors = copy.get("authors")
        if isinstance(authors, list):
            copy["authors"] = [
                {
                    "name": person.get("name"),
                    "orcid_id": person.get("orcid_id"),
                    "n_publications": person.get("n_publications"),
                }
                for person in authors[:12]
            ]
        matches = copy.get("matches")
        if isinstance(matches, list):
            copy["matches"] = [
                {
                    "name": person.get("name"),
                    "orcid_id": person.get("orcid_id"),
                    "topics": person.get("topics"),
                    "n_publications": len(person.get("publications") or []),
                }
                for person in matches[:5]
            ]
        series = copy.get("series")
        if isinstance(series, list) and len(series) > 8:
            copy["series"] = [series[0], series[-1]]
        slim[key] = copy
    return slim


def _fold(text: str) -> str:
    return (text or "").lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz"))


def _cites_source(answer: str, sources: list[dict]) -> bool:
    """True when the answer points at a retrieved paper, not a remembered one."""
    if re.search(r"\[\d+\]", answer or ""):
        return True
    folded = _fold(answer)
    for source in sources:
        title = _fold((source.get("metadata") or {}).get("title") or "")
        words = re.findall(r"[a-z0-9]{5,}", title)[:6]
        if len(words) >= 2 and sum(word in folded for word in words[:4]) >= 2:
            return True
    return False


def _answer_tokens(intent: str, sources: list[dict]) -> int:
    """Short on purpose: the 3B model runs on CPU, and a long answer blocks the chat."""
    if intent == "semantic":
        return 80
    return 180


def _closed_sentence(answer: str) -> str:
    """Drop a tail cut off by the token limit."""
    text = (answer or "").strip()
    if text.endswith((".", "!", "?")):
        return text
    end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    if end >= 40:
        return text[: end + 1].strip()
    return text


def _abstract_reason(text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "w zbiorze nie ma abstraktu tej pracy."
    sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    if len(sentence) > 280:
        sentence = sentence[:277].rstrip() + "…"
    return sentence


def _reasons_by_index(text: str) -> dict[int, str]:
    found: dict[int, str] = {}
    for match in re.finditer(
        r"\[(\d+)\]\s*(.+?)(?=\n+\s*\[\d+\]|\Z)",
        text or "",
        flags=re.S,
    ):
        sentence = " ".join(match.group(2).split())
        sentence = re.split(r"(?<=[.!?])\s+", sentence, maxsplit=1)[0]
        lowered = sentence.lower()
        if not sentence or "<" in sentence or "jedno zdanie" in lowered:
            continue
        found[int(match.group(1))] = sentence
    if found:
        return found
    for line in (text or "").splitlines():
        match = re.match(r"\s*(\d+)[.)]\s+(.+)", line)
        if not match:
            continue
        sentence = " ".join(match.group(2).split())
        if sentence and "<" not in sentence:
            found[int(match.group(1))] = sentence
    if found:
        return found
    lines = []
    for line in (text or "").splitlines():
        sentence = " ".join(line.split())
        if not sentence or "<" in sentence or "jedno zdanie" in sentence.lower():
            continue
        sentence = re.split(r"(?<=[.!?])\s+", sentence, maxsplit=1)[0]
        lines.append(sentence)
    return {index: sentence for index, sentence in enumerate(lines, start=1)}


def _link_messages(
    question: str,
    sources: list[dict],
    abstracts: dict[str, str],
) -> list[dict[str, str]]:
    snippets = []
    for index, source in enumerate(sources, start=1):
        meta = source.get("metadata") or {}
        object_id = str(meta.get("object_id") or "")
        abstract = abstracts.get(object_id) or source.get("text") or ""
        snippet = _abstract_reason(abstract)
        if len(snippet) > 160:
            snippet = snippet[:157].rstrip() + "…"
        snippets.append((index, snippet))
    n = len(snippets)
    template = "\n".join(
        f"[{index}] <jedno zdanie: jak abstrakt {index} wiąże się z pytaniem>"
        for index, _snippet in snippets
    )
    listed = "\n".join(f"Abstrakt {index}: {snippet}" for index, snippet in snippets)
    return [
        {
            "role": "system",
            "content": "Pisz po polsku. Trzymaj się podanego formatu i nie dodawaj innych linii.",
        },
        {
            "role": "user",
            "content": (
                f"Wypisz dokładnie {n} linii i nic więcej.\n"
                f"{template}\n\n"
                f"Pytanie: {question}\n\n"
                f"{listed}\n\n"
                "Nie dodawaj chorób ani faktów, których nie ma w abstrakcie. "
                "Nie zaczynaj linii od słowa Abstrakt.\n"
                "Odpowiedź:"
            ),
        },
    ]


def _reader_answer(
    sources: list[dict],
    authors: dict[str, list[str]] | None = None,
    fields: dict[str, str] | None = None,
    abstracts: dict[str, str] | None = None,
    reasons: dict[int, str] | None = None,
) -> str:
    """One block per paper: why it matched, from the abstract, plus the facts a reader needs."""
    from src.classify.fields import FIELD_LABELS

    authors = authors or {}
    fields = fields or {}
    abstracts = abstracts or {}
    if not sources:
        return "Nie znalazłem publikacji pasujących do pytania."
    blocks = []
    for index, source in enumerate(sources, start=1):
        meta = source.get("metadata") or {}
        object_id = str(meta.get("object_id") or "")
        title = meta.get("title") or "bez tytułu"
        year = meta.get("year")
        year_text = str(year) if year not in (None, "", -1) else "brak roku"
        people = authors.get(object_id) or []
        if not people:
            people = [
                part.strip()
                for part in str(meta.get("author_names") or "").split("|")
                if part.strip()
            ]
        if len(people) > 3:
            author_text = ", ".join(people[:3]) + " i inni"
        elif people:
            author_text = ", ".join(people)
        else:
            author_text = "brak autorów w zbiorze"
        field_name = fields.get(object_id) or ""
        field_text = FIELD_LABELS.get(field_name, field_name) or "nieprzypisana"
        abstract = abstracts.get(object_id) or source.get("text") or ""
        abstract_line = " ".join((abstract or "").split())
        if not abstract_line:
            abstract_line = "W zbiorze nie ma abstraktu tej pracy."
        abstract_line = (
            abstract_line.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_")
        )
        safe_title = (
            title.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_")
        )
        blocks.append(
            "\n".join(
                [
                    f"[{index}] **{safe_title}**",
                    f"Rok: {year_text}",
                    f"Autorzy: {author_text}",
                    f"Dziedzina: {field_text}",
                    abstract_line,
                ]
            )
        )
    return "\n\n".join(blocks)


def _grounded_titles(question: str, sources: list[dict]) -> str:
    books = bool(re.search(r"ksi[aą][zż]k|podr[eę]cznik|\bbook", question, re.I))
    lines = [
        "W zbiorze nie ma klasycznych podręczników. Najbliższe publikacje:"
        if books
        else "Najbliższe publikacje:"
    ]
    for i, source in enumerate(sources, start=1):
        meta = source.get("metadata") or {}
        lines.append(f"- [{i}] {meta.get('title')} ({meta.get('year')})")
    return "\n".join(lines)


def _sources_from_papers(papers: list[dict]) -> list[dict]:
    sources = []
    seen: set[str] = set()
    for paper in papers:
        oid = str(paper.get("object_id") or "")
        if oid and oid in seen:
            continue
        if oid:
            seen.add(oid)
        sources.append(
            {
                "id": oid or paper.get("title"),
                "text": "",
                "metadata": {
                    "object_id": oid,
                    "title": paper.get("title"),
                    "year": paper.get("year"),
                    "doi": paper.get("doi") or "",
                    "topic_label": paper.get("topic_label") or "",
                },
            }
        )
    return sources


class AgentOrchestrator:
    def __init__(
        self,
        retriever: SupportsSearch,
        analytics: AnalyticsTools,
        llm: Optional[LLMClient] = None,
    ):
        self.retriever = retriever
        self.analytics = analytics
        self.llm = llm or LLMClient()
        self.settings = get_settings()

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        year: Optional[int] = None,
        history: Optional[list[dict]] = None,
        on_token=None,
    ) -> AgentResponse:
        if not question or not str(question).strip():
            return AgentResponse(
                answer=(
                    "Brakuje treści. Wpisz pytanie o publikacje, kierunki albo autorów."
                ),
                intent="off_topic",
            )
        if _looks_off_topic(question.lower().strip()):
            return AgentResponse(
                answer=_off_topic_answer(question),
                intent="off_topic",
                rewritten_query=question.strip(),
            )

        top_k = top_k or self.settings.retrieval_top_k
        history = _normalize_history(history)
        year = year or _extract_year(question)

        rewritten, intent = self._resolve_turn(question, history)
        year = year or _extract_year(rewritten)

        tool_results: dict[str, Any] = {}
        sources: list[dict] = []
        chart: Optional[dict] = None

        where = None
        if year is not None:
            where = {"year": {"$eq": year}}

        if intent == "chitchat":
            answer = self._chat_reply(question, history, intent="chitchat", on_token=on_token)
            return AgentResponse(
                answer=answer,
                intent=intent,
                rewritten_query=rewritten,
            )

        if intent == "off_topic":
            return AgentResponse(
                answer=_off_topic_answer(question),
                intent=intent,
                rewritten_query=rewritten,
            )

        if intent == "trend":
            if re.search(r"kierunk|direction", rewritten, re.I):
                topic = _extract_direction_query(rewritten)
            else:
                topic = _extract_topic_query(rewritten)
            broad = re.search(r"top|najpopular|dominuj|popular", rewritten, re.I)
            if broad or not topic:
                tool_results["top_topics"] = self.analytics.top_topics(year=year, n=10)
                listed = tool_results["top_topics"]["topics"]
                chart = {
                    "type": "bar",
                    "title": "Dominujące kierunki",
                    "data": [
                        {"label": t["label"], "count": t["count"]} for t in listed
                    ],
                    "total": tool_results["top_topics"].get("total"),
                    "publications": tool_results["top_topics"].get("publications") or [],
                    "pattern": None,
                }
                sources = _sources_from_papers(
                    tool_results["top_topics"].get("publications") or []
                )[:8]
            else:
                year_from, year_to = _trend_window(f"{question}\n{rewritten}")
                tool_results["topic_trend"] = self.analytics.topic_trend(
                    topic, year_from=year_from, year_to=year_to
                )
                trend = tool_results["topic_trend"]
                trend["year_from"] = year_from
                trend["year_to"] = year_to
                chart = {
                    "type": "bar",
                    "title": f"Lata {year_from}–{year_to}",
                    "data": [
                        {"label": str(y), "count": 0}
                        for y in range(year_from, year_to + 1)
                    ],
                    "total": trend.get("total"),
                    "pattern": trend.get("pattern"),
                    "note": trend.get("note"),
                }
                counted = {point["year"]: point["count"] for point in trend.get("series") or []}
                for row in chart["data"]:
                    row["count"] = counted.get(int(row["label"]), 0)
                sources = []

        elif intent == "direction_authors":
            name = _extract_direction_query(rewritten)
            tool_results["direction_authors"] = self.analytics.direction_authors(name)
            sources = _sources_from_papers(
                [
                    paper
                    for person in tool_results["direction_authors"].get("authors") or []
                    for paper in person.get("publications") or []
                ]
            )[:8]

        elif intent == "author":
            name = _extract_author_query(rewritten)
            # "authors of <paper>" follow-ups → resolve via retrieval, not author search
            if re.search(
                r"autor(?:zy|ów)?\s+(?:tej\s+)?(?:pracy|publikacji)|authors?\s+of\b|"
                r"kto\s+(?:napisa|jest\s+autorem)|who\s+wrote\b",
                rewritten,
                re.I,
            ) or (
                re.search(r"\b(autorzy|authors)\b", rewritten, re.I)
                and not re.search(r"profil", rewritten, re.I)
            ):
                sources = self.retriever.search(rewritten, top_k=top_k, where=where)
                ids = [s.get("metadata", {}).get("object_id") for s in sources[:3]]
                tool_results["publication_authors"] = self.analytics.publication_authors(
                    [i for i in ids if i]
                )
            else:
                tool_results["author_profile"] = self.analytics.author_profile(name)
                matches = tool_results["author_profile"].get("matches") or []
                if matches:
                    sources = _sources_from_papers(
                        [
                            paper
                            for person in matches
                            for paper in person.get("publications") or []
                        ]
                    )[:8]
                else:
                    # Fallback: maybe the rewrite still points at a paper title
                    sources = self.retriever.search(rewritten, top_k=top_k, where=where)
                    ids = [s.get("metadata", {}).get("object_id") for s in sources[:3]]
                    tool_results["publication_authors"] = (
                        self.analytics.publication_authors([i for i in ids if i])
                    )

        elif intent == "coauthor":
            name = _extract_author_query(rewritten)
            tool_results["coauthor_graph"] = self.analytics.coauthor_graph(name, depth=1)
            sources = []

        else:
            sources = self.retriever.search(
                rewritten, top_k=top_k, where=where, use_field=True
            )
            tool_results["search_publications"] = {
                "n": len(sources),
                "ids": [s["metadata"].get("object_id") for s in sources],
                "query": rewritten,
            }

        if intent == "semantic":
            answer = self._linked_reader_answer(question, sources, on_token=on_token)
        elif intent == "trend" and "topic_trend" in tool_results:
            answer = self._describe_trend(question, tool_results["topic_trend"])
            if on_token:
                on_token(answer)
        elif intent in {"trend", "author", "direction_authors", "coauthor"}:
            answer = self._fallback_answer(intent, sources, tool_results, error="")
            if on_token:
                on_token(answer)
        elif on_token:
            messages = self._synthesis_messages(
                question, rewritten, intent, sources, tool_results, history
            )
            parts: list[str] = []
            try:
                for tok in self.llm.chat_stream(
                    messages, max_tokens=_answer_tokens(intent, sources)
                ):
                    parts.append(tok)
                    on_token(tok)
                answer = "".join(parts).strip()
            except Exception as exc:
                answer = self._fallback_answer(
                    intent, sources, tool_results, error=str(exc)
                )
                on_token(answer)
        else:
            answer = self._synthesize(
                question, rewritten, intent, sources, tool_results, history
            )
        if (
            intent == "semantic"
            and answer
            and "Autorzy:" not in answer
        ):
            answer = _closed_sentence(answer)
        if intent == "semantic" and sources and not _cites_source(answer, sources):
            answer = _grounded_titles(question, sources)
        return AgentResponse(
            answer=answer,
            intent=intent,
            sources=sources,
            tool_results=tool_results,
            chart=chart,
            rewritten_query=rewritten,
        )

    def _resolve_turn(
        self, question: str, history: list[dict[str, str]]
    ) -> tuple[str, str]:
        prior_user = [t for t in history if t["role"] == "user"]
        # Skip extra LLM rewrite on first question (welcome message is not a real turn)
        # and on standalone queries that already have a clear intent.
        direct = classify_intent(question)
        if direct == "off_topic" or (
            direct == "direction_authors" and _direction_is_explicit(question)
        ):
            return question.strip(), direct
        shifted = _standalone_shift(question)
        if shifted:
            return shifted, classify_intent(shifted)
        if (
            not prior_user
            or _looks_like_chitchat(question.lower().strip())
            or not _looks_like_followup(question)
        ):
            return question.strip(), direct

        # Follow-ups only: one short JSON rewrite before retrieval
        try:
            hist_txt = "\n".join(
                f"{t['role'].upper()}: {t['content'][:600]}" for t in history[-6:]
            )
            raw = self.llm.chat(
                [
                    {"role": "system", "content": REWRITE_PROMPT},
                    {
                        "role": "user",
                        "content": f"HISTORY:\n{hist_txt}\n\nLATEST:\n{question}",
                    },
                ],
                temperature=0.0,
                max_tokens=180,
            )
            parsed = _parse_rewrite_json(raw)
            if parsed:
                q = parsed["standalone_query"]
                intent = parsed["intent"]
                regex_intent = classify_intent(q)
                if intent == "semantic" and regex_intent != "semantic":
                    intent = regex_intent
                elif intent == "semantic" and classify_intent(question) != "semantic":
                    intent = classify_intent(question)
                return q, intent
        except Exception:
            pass

        # Fallback: heuristic follow-up expansion
        intent = classify_intent(question)
        rewritten = question.strip()
        if history and re.search(
            r"\b(a |i |to |ta |ten |tego |tej |tamten|tamta|on|ona|jego|jej|"
            r"the same|that|this|those|him|her|it)\b",
            question.lower(),
        ):
            prev_users = [t["content"] for t in history if t["role"] == "user"]
            if prev_users:
                rewritten = f"{prev_users[-1]} — follow-up: {question}"
                ri = classify_intent(rewritten)
                if intent == "semantic" or ri in {"author", "coauthor", "trend"}:
                    intent = ri if ri != "semantic" else intent
        return rewritten, intent

    def _chat_reply(
        self,
        question: str,
        history: list[dict[str, str]],
        intent: str = "chitchat",
        on_token=None,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "(To small-talk / meta. Nie przeszukuj bazy. "
                    "Odpowiedz naturalnie i zaproponuj 2–3 przykładowe pytania o publikacje.)"
                ),
            }
        )
        try:
            if on_token:
                parts: list[str] = []
                for tok in self.llm.chat_stream(messages, max_tokens=80):
                    parts.append(tok)
                    on_token(tok)
                return "".join(parts).strip()
            return self.llm.chat(messages, max_tokens=80)
        except Exception:
            return (
                "Cześć! Jestem Sci-Pub Agent — mogę szukać publikacji, opisywać tematy, "
                "trendy i współautorstwo.\n\n"
                "Przykłady:\n"
                "- Jakie są najpopularniejsze tematy?\n"
                "- Profil autora Paweł Kulesza\n"
                "- Która publikacja dotyczy neutrin?"
            )

    def _linked_reader_answer(self, question: str, sources: list[dict], on_token=None) -> str:
        ids = [
            str((source.get("metadata") or {}).get("object_id") or "")
            for source in sources
        ]
        ids = [item for item in ids if item]
        store = getattr(self.analytics, "store", None) if self.analytics is not None else None
        authors: dict[str, list[str]] = {}
        fields: dict[str, str] = {}
        abstracts: dict[str, str] = {}
        if store is not None and ids:
            authors = store.authors_for(ids)
            abstracts = {
                object_id: into_question_language(text, question)
                for object_id, text in store.abstracts_for(ids, limit=None).items()
            }
            if store.has_fields():
                fields = store.fields_for(ids)
        answer = _reader_answer(sources, authors, fields, abstracts)
        if on_token:
            on_token(answer)
        return answer

    def _describe_trend(self, question: str, trend: dict) -> str:
        year_from = int(trend.get("year_from") or 0)
        year_to = int(trend.get("year_to") or 0)
        if trend.get("note") and not trend.get("series"):
            return f"Lata {year_from}–{year_to}. {trend['note']}"
        counted = {point["year"]: point["count"] for point in trend.get("series") or []}
        counts = _count_course(year_from, year_to, counted)
        topic = trend.get("topic") or ""
        shift = self.analytics.theme_shift(topic, year_from, year_to)
        early = shift.get("early_papers") or []
        late = shift.get("late_papers") or []
        if not early:
            early = self.analytics.papers_between(
                topic, year_from, min(year_from + 2, year_to), 3, False
            )
        if not late:
            late = self.analytics.papers_between(
                topic, max(year_to - 2, year_from), year_to, 3, True
            )
        early_terms = ", ".join(shift.get("early_terms") or [])
        rising_terms = ", ".join(shift.get("rising") or [])
        parts = []
        if early_terms:
            parts.append(f"Na początku okna najczęstsze słowa kluczowe to: {early_terms}.")
        if rising_terms:
            parts.append(
                f"Pod koniec wyraźnie częstsze niż na początku są: {rising_terms}."
            )
        terms = " ".join(parts)
        seen: set[str] = set()
        early_ids = {str(paper.get("object_id") or "") for paper in early}
        samples = []
        for paper in early + late:
            oid = str(paper.get("object_id") or "")
            if oid and oid in seen:
                continue
            if oid:
                seen.add(oid)
            samples.append(paper)
        abstracts = {}
        store = getattr(self.analytics, "store", None)
        if store is not None and seen:
            abstracts = store.abstracts_for(list(seen))

        def _sample_line(paper: dict) -> str:
            oid = str(paper.get("object_id") or "")
            snippet = _abstract_reason(abstracts.get(oid) or "")
            return f"- {paper.get('year')}: {paper.get('title')}. Abstrakt: {snippet}"

        early_lines = [_sample_line(paper) for paper in samples if str(paper.get("object_id") or "") in early_ids]
        late_lines = [_sample_line(paper) for paper in samples if str(paper.get("object_id") or "") not in early_ids]
        label = trend.get("topic") or "dziedzina"
        from src.analytics.tools import match_field
        from src.classify.fields import FIELD_LABELS

        field = match_field(label)
        if field:
            label = FIELD_LABELS.get(field, label)
        messages = [
            {
                "role": "system",
                "content": (
                    "Pisz po polsku, dwa zdania, od razu od treści. "
                    "Powiedz, jak tematyka z początku okna różni się od tematyki z końca. "
                    "Używaj tylko podanych słów kluczowych i abstraktów. "
                    "Nie podawaj liczby prac i nie wymyślaj tytułów."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Pytanie: {question}\n"
                    f"Dziedzina: {label}. Lata {year_from}–{year_to}.\n"
                    f"{terms}\n\n"
                    "Początek okna:\n"
                    + ("\n".join(early_lines) or "(brak)")
                    + "\n\nKoniec okna:\n"
                    + ("\n".join(late_lines) or "(brak)")
                    + "\n\nZmiana tematyki:"
                ),
            },
        ]
        try:
            text = self.llm.chat(messages, max_tokens=180, temperature=0)
            chunks = [chunk.strip() for chunk in re.split(r"\n+", text) if chunk.strip()]
            if chunks and re.search(r"\boto\b|zdania", chunks[0], re.I):
                chunks = chunks[1:]
            text = _closed_sentence(" ".join(chunks))
        except Exception:
            text = "Nie udało się opisać zmiany tematyki na podstawie abstraktów."
        return f"Lata {year_from}–{year_to}, {label}.\n\n{counts}\n\n{terms}\n\n{text}".strip()

    def _with_reader_facts(self, sources: list[dict]) -> str:
        ids = [
            str((source.get("metadata") or {}).get("object_id") or "")
            for source in sources
        ]
        ids = [item for item in ids if item]
        store = getattr(self.analytics, "store", None) if self.analytics is not None else None
        authors: dict[str, list[str]] = {}
        fields: dict[str, str] = {}
        abstracts: dict[str, str] = {}
        if store is not None and ids:
            authors = store.authors_for(ids)
            abstracts = store.abstracts_for(ids)
            if store.has_fields():
                fields = store.fields_for(ids)
        return _reader_answer(sources, authors, fields, abstracts)

    def _synthesis_messages(
        self,
        question: str,
        rewritten: str,
        intent: str,
        sources: list[dict],
        tool_results: dict[str, Any],
        history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        context_blocks = []
        shown = sources if intent == "semantic" else sources[:8]
        snippet_len = 80 if intent == "semantic" else 280
        for i, source in enumerate(shown, start=1):
            meta = source.get("metadata") or {}
            snippet = (source.get("text") or "").replace("\n", " ")[:snippet_len]
            block = f"[{i}] {meta.get('title')} ({meta.get('year')})"
            if snippet:
                block += f"\n{snippet}"
            context_blocks.append(block)
        context = "\n".join(context_blocks) if context_blocks else "(brak źródeł)"
        if intent == "semantic":
            n = len(shown)
            return [
                {
                    "role": "system",
                    "content": (
                        "Opisujesz publikacje z listy. Pisz po polsku pełnymi zdaniami. "
                        "Nie mów o sobie. Nie zadawaj pytań."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Napisz dwa krótkie zdania po polsku o tych {n} pracach. "
                        f"Użyj numerów od [1] do [{n}]. "
                        "Nie przepisuj tytułów i nie rób listy. "
                        "Nie zadawaj pytań.\n\n"
                        f"Pytanie: {question}\n\n{context}\n\nOdpowiedź:"
                    ),
                },
            ]
        tools_json = json.dumps(_slim_tools(tool_results), ensure_ascii=False)[:1800]
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Ostatnie pytanie: {question}\n"
                    f"Zapytanie do zbioru: {rewritten}\n\n"
                    f"WYNIKI NARZĘDZI:\n{tools_json}\n\n"
                    f"Źródła:\n{context}\n\n"
                    "Odpowiedz tylko na ostatnie pytanie. Bez powitania."
                ),
            },
        ]

    def _synthesize(
        self,
        question: str,
        rewritten: str,
        intent: str,
        sources: list[dict],
        tool_results: dict[str, Any],
        history: list[dict[str, str]],
    ) -> str:
        messages = self._synthesis_messages(
            question, rewritten, intent, sources, tool_results, history
        )
        try:
            return self.llm.chat(
                messages, max_tokens=_answer_tokens(intent, sources)
            )
        except Exception as exc:
            return self._fallback_answer(intent, sources, tool_results, error=str(exc))

    def _fallback_answer(
        self,
        intent: str,
        sources: list[dict],
        tool_results: dict[str, Any],
        error: str = "",
    ) -> str:
        lines = []
        if error:
            lines.append(
                "(LLM niedostępny — odpowiedź z narzędzi i wyszukiwania.)"
            )
            lines.append(f"Powód: {error}")
        if intent == "trend" and "top_topics" in tool_results:
            topics = tool_results["top_topics"].get("topics") or []
            if not topics:
                lines.append("Brak tematów w bazie.")
            else:
                lines.append("Dziedziny:" if tool_results["top_topics"].get("kind") == "fields" else "Najczęstsze tematy:")
                for t in topics:
                    lines.append(f"- {t['label']} (n={t['count']})")
                unlabeled = tool_results["top_topics"].get("unlabeled")
                if unlabeled:
                    lines.append(f"Bez przypisanej dziedziny: {unlabeled}.")
        elif intent == "trend" and "topic_trend" in tool_results:
            tr = tool_results["topic_trend"]
            lines.append(f"Temat: {tr.get('topic')}, łącznie publikacji: {tr.get('total')}")
            pattern = tr.get("pattern")
            if pattern == "wzrost":
                lines.append("Wzorzec rozwoju: liczba prac rośnie.")
            elif pattern == "spadek":
                lines.append("Wzorzec rozwoju: liczba prac maleje.")
            elif pattern == "podobny poziom":
                lines.append("Wzorzec rozwoju: liczba prac pozostaje na podobnym poziomie.")
            elif tr.get("note"):
                lines.append(tr["note"])
            series = tr.get("series") or []
            if len(series) > 8:
                lines.append(
                    f"{series[0]['year']}: {series[0]['count']}; "
                    f"{series[-1]['year']}: {series[-1]['count']}. "
                    "Pozostałe lata są na wykresie."
                )
            else:
                for point in series:
                    lines.append(f"- {point['year']}: {point['count']}")
        elif intent == "author" and "author_profile" in tool_results:
            matches = tool_results["author_profile"].get("matches") or []
            if not matches:
                lines.append("Nie znaleziono autora.")
            else:
                for m in matches:
                    lines.append(f"Autor: {m['name']}")
                    if m.get("orcid_id"):
                        lines.append(f"ORCID: {m['orcid_id']}")
                    lines.append(f"Liczba publikacji: {len(m['publications'])}")
                    if m.get("topics"):
                        lines.append("Kierunki: " + ", ".join(m["topics"]))
                    for p in m["publications"][:8]:
                        lines.append(f"- {p['title']} ({p['year']})")
                    if m.get("coauthors"):
                        lines.append(
                            "Współautorzy: "
                            + ", ".join(c["name"] for c in m["coauthors"][:8])
                        )
        elif intent == "direction_authors" and "direction_authors" in tool_results:
            found = tool_results["direction_authors"]
            people = found.get("authors") or []
            if not people:
                lines.append(found.get("note") or "Nie znaleziono autorów tego kierunku.")
            else:
                lines.append(f"Kierunek: {found.get('query')}")
                for person in people:
                    orcid = f", ORCID {person['orcid_id']}" if person.get("orcid_id") else ""
                    lines.append(
                        f"- {person['name']} ({person.get('n_publications', 0)} prac{orcid})"
                    )
        elif intent == "author" and "publication_authors" in tool_results:
            papers = tool_results["publication_authors"].get("papers") or []
            if not papers:
                lines.append("Nie znaleziono autorów dla wskazanych publikacji.")
            else:
                for p in papers:
                    lines.append(f"{p['title']} ({p['year']}):")
                    lines.append(", ".join(p.get("authors") or []) or "(brak autorów)")
        elif intent == "coauthor" and "coauthor_graph" in tool_results:
            g = tool_results["coauthor_graph"]
            lines.append(
                f"Węzły: {len(g.get('nodes') or [])}, "
                f"krawędzie: {len(g.get('edges') or [])}"
            )
            for n in (g.get("nodes") or [])[:15]:
                lines.append(f"- {n['name']}")
        else:
            if not sources:
                lines.append("Brak trafień w indeksie.")
            else:
                lines.append("Najbliższe publikacje:")
                for s in sources[:5]:
                    meta = s.get("metadata") or {}
                    authors = meta.get("author_names") or ""
                    suffix = f" — {authors.replace('|', ', ')}" if authors else ""
                    lines.append(f"- {meta.get('title')} ({meta.get('year')}){suffix}")
        return "\n".join(lines)
