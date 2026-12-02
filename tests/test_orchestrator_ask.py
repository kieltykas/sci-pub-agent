import json

import pytest

from src.agent.orchestrator import AgentOrchestrator, AgentResponse
from src.analytics.tools import AnalyticsTools
from tests.helpers import FakeLLM, FakeRetriever, make_hit

NEUTRINO_HITS = [
    make_hit("p1", "Neutrino oscillations in reactor experiments", 2000, text="abstract one"),
    make_hit("p2", "Atmospheric neutrino detectors overview", 2010, authors="Ada Lovelace|Jan Kowalski"),
]


def boom_llm():
    return FakeLLM(error=RuntimeError("llm down"))


@pytest.fixture
def make_agent(store):
    def factory(llm=None, hits=None):
        retriever = FakeRetriever(hits if hits is not None else NEUTRINO_HITS)
        agent = AgentOrchestrator(retriever, AnalyticsTools(store), llm=llm or boom_llm())
        return agent, retriever

    return factory


class TestShortcuts:
    def test_blank_question(self, make_agent):
        agent, retriever = make_agent()
        for blank in ("", "   ", None):
            result = agent.ask(blank)
            assert isinstance(result, AgentResponse)
            assert result.intent == "off_topic"
            assert "Brakuje treści" in result.answer
        assert retriever.calls == []

    def test_off_topic_polish_and_english(self, make_agent):
        agent, retriever = make_agent()
        pl = agent.ask("Jaka jest pogoda na jutro?")
        assert pl.intent == "off_topic"
        assert pl.answer.startswith("To pytanie")
        assert pl.rewritten_query == "Jaka jest pogoda na jutro?"
        en = agent.ask("Tell me a joke")
        assert en.answer.startswith("That question")
        assert retriever.calls == []


class TestChitchat:
    def test_reply_from_llm(self, make_agent):
        llm = FakeLLM(reply="Hej! Zapytaj o publikacje.")
        agent, retriever = make_agent(llm=llm)
        result = agent.ask("Cześć!")
        assert result.intent == "chitchat"
        assert result.answer == "Hej! Zapytaj o publikacje."
        assert retriever.calls == []
        assert llm.chat_calls[0]["max_tokens"] == 80
        assert llm.chat_calls[0]["messages"][0]["role"] == "system"

    def test_stream(self, make_agent):
        llm = FakeLLM(stream=["He", "j "])
        agent, _ = make_agent(llm=llm)
        tokens = []
        result = agent.ask("hej", on_token=tokens.append)
        assert tokens == ["He", "j "]
        assert result.answer == "Hej"

    def test_fallback_when_llm_fails(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("hello")
        assert "Sci-Pub Agent" in result.answer

    def test_history_is_passed(self, make_agent):
        llm = FakeLLM(reply="ok")
        agent, _ = make_agent(llm=llm)
        history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
        agent.ask("dzięki", history=history)
        messages = llm.chat_calls[0]["messages"]
        assert len(messages) == 1 + 6 + 1
        assert messages[1]["content"] == "q4"


class TestTrend:
    def test_top_topics(self, make_agent):
        agent, retriever = make_agent()
        tokens = []
        result = agent.ask("Najpopularniejsze tematy w zbiorze", on_token=tokens.append)
        assert result.intent == "trend"
        assert "top_topics" in result.tool_results
        assert result.chart["type"] == "bar"
        assert result.chart["total"] == 4
        assert {d["label"] for d in result.chart["data"]} == {"neutrino physics", "sol-gel silica"}
        assert result.answer.startswith("Najczęstsze tematy:")
        assert "- neutrino physics (n=2)" in result.answer
        assert tokens == [result.answer]
        assert 0 < len(result.sources) <= 8
        assert retriever.calls == []

    def test_top_topics_for_year(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("Dominujące tematy w 2000")
        assert result.tool_results["top_topics"]["year"] == 2000
        assert result.chart["data"][0] == {"label": "neutrino physics", "count": 1}

    def test_direction_trend(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("Jak wygląda wzorzec rozwoju kierunku neutrino")
        assert result.intent == "trend"
        trend = result.tool_results["topic_trend"]
        assert trend["topic"] == "neutrino"
        assert result.chart["title"] == "Liczebność: neutrino"
        assert result.chart["data"] == [{"label": "2000", "count": 1}, {"label": "2010", "count": 1}]
        assert result.chart["pattern"] == "podobny poziom"
        assert "Temat: neutrino, łącznie publikacji: 2" in result.answer
        assert "podobnym poziomie" in result.answer
        assert "- 2000: 1" in result.answer
        assert {s["metadata"]["object_id"] for s in result.sources} == {"p1", "p2"}

    def test_single_year_trend_reports_note(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("trend dla silica")
        assert result.tool_results["topic_trend"]["pattern"] is None
        assert "jeden rok" in result.answer


class TestAuthors:
    def test_direction_authors(self, make_agent):
        agent, retriever = make_agent()
        result = agent.ask("Kto publikuje w kierunku neutrino?")
        assert result.intent == "direction_authors"
        assert result.rewritten_query == "Kto publikuje w kierunku neutrino?"
        assert result.answer.splitlines()[0] == "Kierunek: neutrino"
        assert "- Ada Lovelace (2 prac, ORCID 0000-0001-0000-0001)" in result.answer
        assert "- Jan Kowalski (2 prac)" in result.answer
        assert {s["metadata"]["object_id"] for s in result.sources} == {"p1", "p2"}
        assert retriever.calls == []

    def test_unknown_direction(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("Kto publikuje w kierunku astrologia?")
        assert "Nie znaleziono" in result.answer
        assert result.sources == []

    def test_author_profile(self, make_agent):
        agent, retriever = make_agent()
        result = agent.ask("Profil autora Lovelace")
        assert result.intent == "author"
        assert "author_profile" in result.tool_results
        assert "Autor: Ada Lovelace" in result.answer
        assert "ORCID: 0000-0001-0000-0001" in result.answer
        assert "Liczba publikacji: 2" in result.answer
        assert "Współautorzy: Jan Kowalski, Anna Nowak" in result.answer
        assert retriever.calls == []

    def test_unknown_author_falls_back_to_paper_search(self, make_agent):
        agent, retriever = make_agent()
        result = agent.ask("Profil autora Zzyzx")
        assert retriever.calls
        assert "publication_authors" in result.tool_results
        assert result.tool_results["author_profile"]["matches"] == []
        assert result.answer == "Nie znaleziono autora."

    def test_who_wrote_paper(self, make_agent):
        agent, retriever = make_agent()
        result = agent.ask("Who wrote the paper about atmospheric neutrinos?")
        assert result.intent == "author"
        assert retriever.calls[0]["query"] == "Who wrote the paper about atmospheric neutrinos?"
        papers = result.tool_results["publication_authors"]["papers"]
        assert [p["object_id"] for p in papers] == ["p1", "p2"]
        assert "Ada Lovelace, Jan Kowalski, Anna Nowak" in result.answer

    def test_coauthors(self, make_agent):
        agent, retriever = make_agent()
        result = agent.ask("Współautorzy dla Lovelace")
        assert result.intent == "coauthor"
        assert result.sources == []
        assert result.answer.startswith("Węzły: 3, krawędzie: 2")
        assert "- Jan Kowalski" in result.answer
        assert retriever.calls == []


class TestSemantic:
    def test_grounded_llm_answer_is_kept(self, make_agent):
        llm = FakeLLM(reply="- [1] Neutrino oscillations in reactor experiments (2000)")
        agent, retriever = make_agent(llm=llm)
        result = agent.ask("Papers about neutrino oscillations")
        assert result.intent == "semantic"
        assert result.answer == "- [1] Neutrino oscillations in reactor experiments (2000)"
        assert retriever.calls[0]["top_k"] == agent.settings.retrieval_top_k
        assert retriever.calls[0]["where"] is None
        assert result.tool_results["search_publications"] == {
            "n": 2,
            "ids": ["p1", "p2"],
            "query": "Papers about neutrino oscillations",
        }
        prompt = llm.chat_calls[0]["messages"][-1]["content"]
        assert "[1] Neutrino oscillations in reactor experiments (2000)" in prompt
        assert "abstract one" not in prompt

    def test_ungrounded_answer_is_replaced_with_titles(self, make_agent):
        agent, _ = make_agent(llm=FakeLLM(reply="Euclid's Elements is a classic."))
        result = agent.ask("Papers about neutrino oscillations")
        assert result.answer.startswith("Najbliższe publikacje:")
        assert "[1] Neutrino oscillations in reactor experiments (2000)" in result.answer

    def test_llm_failure_uses_fallback_with_authors(self, make_agent):
        agent, _ = make_agent()
        result = agent.ask("Papers about neutrino oscillations")
        assert "LLM niedostępny" in result.answer
        assert "Powód: llm down" in result.answer
        assert "Atmospheric neutrino detectors overview (2010) — Ada Lovelace, Jan Kowalski" in result.answer

    def test_no_hits(self, make_agent):
        agent, _ = make_agent(llm=FakeLLM(reply="Nic nie ma."), hits=[])
        result = agent.ask("Papers about dark matter")
        assert result.sources == []
        assert result.answer == "Nic nie ma."

    def test_streaming(self, make_agent):
        llm = FakeLLM(stream=["Neutrino oscillations ", "in reactor experiments"])
        agent, _ = make_agent(llm=llm)
        tokens = []
        result = agent.ask("Papers about neutrino oscillations", on_token=tokens.append)
        assert tokens == ["Neutrino oscillations ", "in reactor experiments"]
        assert result.answer == "Neutrino oscillations in reactor experiments"
        assert llm.stream_calls[0]["max_tokens"] == 160

    def test_streaming_failure_emits_fallback(self, make_agent):
        agent, _ = make_agent()
        tokens = []
        result = agent.ask("Papers about neutrino oscillations", on_token=tokens.append)
        assert len(tokens) == 1
        assert "LLM niedostępny" in tokens[0]
        assert "LLM niedostępny" in result.answer

    def test_year_filter_and_top_k(self, make_agent):
        agent, retriever = make_agent(llm=FakeLLM(reply="x"))
        agent.ask("Papers about neutrino oscillations in 2010", top_k=3)
        assert retriever.calls[0]["where"] == {"year": {"$eq": 2010}}
        assert retriever.calls[0]["top_k"] == 3
        agent.ask("Papers about neutrinos", year=1999)
        assert retriever.calls[1]["where"] == {"year": {"$eq": 1999}}


class TestResolveTurn:
    HISTORY = [
        {"role": "user", "content": "Papers about neutrino oscillations"},
        {"role": "assistant", "content": "[1] Neutrino oscillations in reactor experiments"},
    ]

    def test_first_question_skips_rewrite(self, make_agent):
        llm = FakeLLM(reply="should not be used")
        agent, _ = make_agent(llm=llm)
        assert agent._resolve_turn("Who wrote that paper?", []) == ("Who wrote that paper?", "author")
        assert llm.chat_calls == []

    def test_llm_rewrite_is_used_for_follow_up(self, make_agent):
        reply = json.dumps(
            {"standalone_query": "authors of Neutrino oscillations in reactor experiments", "intent": "author"}
        )
        llm = FakeLLM(reply=reply)
        agent, _ = make_agent(llm=llm)
        query, intent = agent._resolve_turn("Who wrote that paper?", self.HISTORY)
        assert query == "authors of Neutrino oscillations in reactor experiments"
        assert intent == "author"
        call = llm.chat_calls[0]
        assert call["temperature"] == 0.0
        assert "HISTORY:\nUSER: Papers about neutrino" in call["messages"][1]["content"]
        assert call["messages"][1]["content"].endswith("LATEST:\nWho wrote that paper?")

    def test_semantic_rewrite_is_corrected_by_regex(self, make_agent):
        reply = json.dumps({"standalone_query": "co-authors of Ada Lovelace", "intent": "semantic"})
        agent, _ = make_agent(llm=FakeLLM(reply=reply))
        assert agent._resolve_turn("and that author?", self.HISTORY)[1] == "coauthor"

    def test_bad_rewrite_uses_heuristic(self, make_agent):
        agent, _ = make_agent(llm=FakeLLM(reply="not json"))
        query, intent = agent._resolve_turn("the same for that paper", self.HISTORY)
        assert query == "Papers about neutrino oscillations — follow-up: the same for that paper"
        assert intent == "semantic"

    def test_llm_error_uses_heuristic(self, make_agent):
        agent, _ = make_agent()
        query, intent = agent._resolve_turn("kto jest autorem tej pracy?", self.HISTORY)
        assert "follow-up" in query
        assert intent == "author"

    def test_explicit_direction_question_skips_rewrite(self, make_agent):
        llm = FakeLLM(reply="unused")
        agent, _ = make_agent(llm=llm)
        assert agent._resolve_turn("a kto publikuje w kierunku neutrino?", self.HISTORY) == (
            "a kto publikuje w kierunku neutrino?",
            "direction_authors",
        )
        assert llm.chat_calls == []


class TestSynthesisMessages:
    def test_non_semantic_prompt_includes_tools_and_snippets(self, make_agent):
        agent, _ = make_agent()
        sources = [make_hit("p1", "Title", 2000, text="line one\nline two")]
        messages = agent._synthesis_messages(
            "q", "rq", "author", sources, {"author_profile": {"publications": [1], "x": 1}}, []
        )
        assert messages[0]["role"] == "system"
        body = messages[1]["content"]
        assert "Ostatnie pytanie: q" in body
        assert "Zapytanie do zbioru: rq" in body
        assert '"x": 1' in body
        assert "publications" not in body.split("WYNIKI NARZĘDZI:")[1].split("Źródła:")[0]
        assert "[1] Title (2000)\nline one line two" in body

    def test_no_sources(self, make_agent):
        agent, _ = make_agent()
        messages = agent._synthesis_messages("q", "q", "semantic", [], {}, [])
        assert "(brak źródeł)" in messages[-1]["content"]


class TestFallbackAnswer:
    def test_long_trend_series_is_summarised(self, make_agent):
        agent, _ = make_agent()
        series = [{"year": 2000 + i, "count": i} for i in range(10)]
        text = agent._fallback_answer(
            "trend", [], {"topic_trend": {"topic": "t", "total": 45, "pattern": "wzrost", "series": series}}
        )
        assert "rośnie" in text
        assert "2000: 0; 2009: 9. Pozostałe lata są na wykresie." in text

    def test_spadek_and_empty_topics(self, make_agent):
        agent, _ = make_agent()
        assert "maleje" in agent._fallback_answer(
            "trend", [], {"topic_trend": {"pattern": "spadek", "series": []}}
        )
        assert agent._fallback_answer("trend", [], {"top_topics": {"topics": []}}) == "Brak tematów w bazie."

    def test_publication_authors_variants(self, make_agent):
        agent, _ = make_agent()
        assert (
            agent._fallback_answer("author", [], {"publication_authors": {"papers": []}})
            == "Nie znaleziono autorów dla wskazanych publikacji."
        )
        text = agent._fallback_answer(
            "author", [], {"publication_authors": {"papers": [{"title": "T", "year": 1, "authors": []}]}}
        )
        assert text == "T (1):\n(brak autorów)"

    def test_semantic_without_sources_and_error(self, make_agent):
        agent, _ = make_agent()
        text = agent._fallback_answer("semantic", [], {}, error="timeout")
        assert text.splitlines() == [
            "(LLM niedostępny — odpowiedź z narzędzi i wyszukiwania.)",
            "Powód: timeout",
            "Brak trafień w indeksie.",
        ]


def test_default_llm_client_is_created(store, monkeypatch):
    from src.agent import orchestrator

    created = []

    class StubClient:
        def __init__(self):
            created.append(self)

    monkeypatch.setattr(orchestrator, "LLMClient", StubClient)
    agent = AgentOrchestrator(FakeRetriever(), AnalyticsTools(store))
    assert agent.llm is created[0]
