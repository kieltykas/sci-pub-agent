from __future__ import annotations

from typing import Any, Iterable, Optional

from src.schemas import Abstract, Author, KeywordSet, Publication


class FakeLLM:

    def __init__(
        self,
        reply: str = "",
        stream: Optional[Iterable[str]] = None,
        error: Optional[Exception] = None,
    ):
        self.reply = reply
        self.stream = list(stream) if stream is not None else None
        self.error = error
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    def chat(self, messages, temperature=None, max_tokens=None):
        self.chat_calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        )
        if self.error:
            raise self.error
        return self.reply

    def chat_stream(self, messages, temperature=None, max_tokens=None):
        self.stream_calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        )
        if self.error:
            raise self.error
        for token in self.stream if self.stream is not None else [self.reply]:
            yield token


class FakeRetriever:
    def __init__(self, hits: Optional[list[dict]] = None):
        self.hits = hits or []
        self.calls: list[dict[str, Any]] = []

    def search(self, query, top_k=10, where=None, **kwargs):
        self.calls.append({"query": query, "top_k": top_k, "where": where})
        return list(self.hits)


def make_hit(object_id: str, title: str, year: int, text: str = "", authors: str = "") -> dict:
    return {
        "id": f"{object_id}::0",
        "text": text,
        "metadata": {
            "object_id": object_id,
            "title": title,
            "year": year,
            "author_names": authors,
        },
        "distance": 0.1,
        "score": 0.9,
    }


ADA = Author(object_id="a1", name="Ada", last_name="Lovelace", orcid_id="0000-0001-0000-0001")
JAN = Author(object_id="a2", name="Jan", last_name="Kowalski", uuid="uu-jan")
ANNA = Author(name="Anna", last_name="Nowak")

TOPICS = {
    0: {"label": "neutrino physics", "keywords": "neutrino | oscillation", "size": 2},
    1: {"label": "sol-gel silica", "keywords": "silica | sol-gel", "size": 2},
}


def sample_publications() -> list[Publication]:
    return [
        Publication(
            object_id="p1",
            title="Neutrino oscillations in reactor experiments",
            year=2000,
            doi="10.1/p1",
            abstracts=[Abstract(content="Reactor neutrino abstract")],
            keywords=[KeywordSet(keywords=["neutrino", "oscillation"])],
            topic_id=0,
            topic_label="neutrino physics",
            authors=[ADA, JAN],
        ),
        Publication(
            object_id="p2",
            title="Atmospheric neutrino detectors overview",
            year=2010,
            topic_id=0,
            topic_label="neutrino physics",
            authors=[ADA, JAN, ANNA],
        ),
        Publication(
            object_id="p3",
            title="Sol-gel silica coatings for electrodes",
            year=2010,
            topic_id=1,
            topic_label="sol-gel silica",
            authors=[ANNA],
        ),
        Publication(
            object_id="p4",
            title="Silica record with a broken year",
            year=2916,
            topic_id=1,
            topic_label="sol-gel silica",
            authors=[JAN],
        ),
    ]
