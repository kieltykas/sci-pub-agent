from src.agent.orchestrator import (
    AgentOrchestrator,
    _cites_source,
    _grounded_titles,
    _reader_answer,
)
from src.analytics.tools import AnalyticsTools, describe_growth
from src.ingest.store import MetadataStore
from src.retrieve.ranking import ndcg_at_k, recall_at_k
from src.schemas import Author, Publication


def test_describe_growth_labels():
    assert describe_growth([]) is None
    assert describe_growth([{"year": 2000, "count": 4}]) is None
    assert describe_growth(
        [{"year": 2000, "count": 10}, {"year": 2010, "count": 20}]
    ) == "wzrost"
    assert describe_growth(
        [{"year": 2000, "count": 20}, {"year": 2010, "count": 10}]
    ) == "spadek"
    assert describe_growth(
        [{"year": 2000, "count": 10}, {"year": 2010, "count": 11}]
    ) == "podobny poziom"


def test_trend_ignores_years_outside_1900_2026(tmp_path):
    store = MetadataStore(tmp_path / "pubs.db")
    author = Author(name="Ada", last_name="Lovelace", orcid_id="0000-0001-0000-0001")
    years = [-1, 2000, 2010, 2010, 2010, 2916]
    pubs = [
        Publication(
            object_id=str(i),
            title=f"Paper {i}",
            year=year,
            topic_id=1,
            topic_label="neutrino",
            authors=[author],
        )
        for i, year in enumerate(years)
    ]
    store.upsert_publications(pubs)
    tools = AnalyticsTools(store)
    trend = tools.topic_trend("neutrino")
    assert [point["year"] for point in trend["series"]] == [2000, 2010]
    assert trend["series"][0]["count"] == 1
    assert trend["series"][1]["count"] == 3
    assert trend["pattern"] == "wzrost"
    assert all(paper["year"] in {2000, 2010} for paper in trend["publications"])

    people = tools.direction_authors("neutrino")
    assert people["authors"][0]["orcid_id"] == "0000-0001-0000-0001"
    assert people["authors"][0]["n_publications"] == 6
    assert people["total_authors"] == 1


def test_single_year_is_not_called_a_trend(tmp_path):
    store = MetadataStore(tmp_path / "one.db")
    pubs = [
        Publication(
            object_id="a",
            title="A",
            year=2000,
            topic_id=1,
            topic_label="silica",
            authors=[],
        ),
        Publication(
            object_id="b",
            title="B",
            year=2916,
            topic_id=1,
            topic_label="silica",
            authors=[],
        ),
    ]
    store.upsert_publications(pubs)
    trend = AnalyticsTools(store).topic_trend("silica")
    assert trend["pattern"] is None
    assert trend["series"] == [{"year": 2000, "count": 1}]
    assert "jeden rok" in trend["note"]


def test_empty_question_does_not_search():
    class Dummy:
        def search(self, *args, **kwargs):
            raise AssertionError("empty input must not search")

    agent = AgentOrchestrator(Dummy(), None, llm=object())
    result = agent.ask("   ")
    assert result.intent == "off_topic"
    assert "Brakuje treści" in result.answer
    assert result.sources == []


def test_new_topic_is_not_glued_to_the_previous_one():
    called = {"n": 0}

    class Boom:
        def chat(self, *args, **kwargs):
            called["n"] += 1
            raise RuntimeError("rewrite should not run for a new topic")

    agent = AgentOrchestrator(object(), None, llm=Boom())
    history = [
        {"role": "user", "content": "daj jakieś znane książki z matematyki"},
        {"role": "assistant", "content": "Znalazłem prace o historii matematyki."},
    ]
    query, intent = agent._resolve_turn("a historia polski?", history)
    assert "matem" not in query.lower()
    assert "historia" in query.lower()
    assert intent == "semantic"
    refined, _ = agent._resolve_turn("ale do nauki matematyki", history)
    assert refined.lower().startswith("do nauki")
    assert called["n"] == 0

    agent._resolve_turn("a kto napisał tę pracę?", history)
    assert called["n"] == 1


def test_reader_answer_uses_the_abstract_and_reader_facts():
    text = _reader_answer(
        [
            {
                "text": "abstrakt 1 o matematyce szkolnej.",
                "metadata": {
                    "object_id": "1",
                    "title": "Tytuł 1",
                    "year": 2001,
                },
            }
        ],
        authors={"1": ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"]},
        fields={"1": "scisle_przyrodnicze"},
        abstracts={"1": "Abstrakt mówi o nauczaniu matematyki."},
    )
    assert "Tytuł 1" in text
    assert "2001" in text
    assert "Ada Lovelace" in text
    assert "i inni" in text
    assert "nauki ścisłe i przyrodnicze" in text
    assert "Abstrakt mówi o nauczaniu matematyki." in text
    assert "doi" not in text.lower()
    assert "Witaj ponownie" not in text


def test_answer_that_ignores_sources_is_replaced_with_titles():
    assert not _cites_source(
        'Co to jest "Euklides" w matematyce?',
        [{"metadata": {"title": "Recepcja polskich szkolnych podręczników do matematyki"}}],
    )
    assert _cites_source(
        "Najbliżej jest Recepcja polskich szkolnych podręczników do matematyki (2017).",
        [{"metadata": {"title": "Recepcja polskich szkolnych podręczników do matematyki"}}],
    )
    listed = _grounded_titles(
        "daj książki z matematyki",
        [{"metadata": {"title": "Recepcja polskich podręczników", "year": 2017}}],
    )
    assert "klasycznych podręczników" in listed
    assert "Recepcja polskich podręczników" in listed


def test_topic_answer_uses_fields_and_drops_old_groups(tmp_path):
    store = MetadataStore(tmp_path / "pubs.db")
    author = Author(name="Ada", last_name="Lovelace")
    pubs = [
        Publication(
            object_id="1",
            title="A",
            year=2020,
            topic_id=1,
            topic_label="Energy / Biofield / Trivedi",
            authors=[author],
        ),
        Publication(
            object_id="2",
            title="B",
            year=2020,
            topic_id=1,
            topic_label="Energy / Biofield / Trivedi",
            authors=[author],
        ),
        Publication(
            object_id="3",
            title="C",
            year=2021,
            topic_id=2,
            topic_label="Poland / the / education",
            authors=[author],
        ),
    ]
    store.upsert_publications(pubs)
    store.connection().executemany(
        "INSERT INTO publication_fields(object_id, field) VALUES (?, ?)",
        [("1", "medyczne"), ("2", "medyczne"), ("3", "spoleczne")],
    )
    store.connection().commit()
    tools = AnalyticsTools(store)
    labels = [item["label"] for item in tools.top_topics()["topics"]]
    assert labels[0] == "nauki medyczne i o zdrowiu"
    assert "nauki społeczne" in labels
    assert all("Biofield" not in label and "Poland" not in label for label in labels)
    trend = tools.topic_trend("nauki medyczne")
    assert trend["total"] == 2
    assert tools.topic_trend("Biofield")["total"] == 0


def test_count_course_walks_the_whole_window():
    from src.agent.orchestrator import _count_course

    text = _count_course(
        2017,
        2020,
        {2017: 10, 2018: 4, 2019: 9, 2020: 9},
    )
    assert "2017: 10, 2018: 4, 2019: 9, 2020: 9" in text
    assert "Od 2017 (10) do 2018 (4) spada" in text
    assert "od 2018 (4) do 2020 (9) rośnie" in text
    assert "1988" not in text


def test_reader_card_keeps_the_abstract_and_the_link():
    text = _reader_answer(
        [
            {
                "metadata": {"object_id": "1", "title": "Cukrzyca", "year": 2020},
            }
        ],
        authors={"1": ["Jan Kowalski"]},
        fields={"1": "medyczne"},
        abstracts={"1": "Badanie dotyczy cukrzycy u dzieci. Druga część opisuje metodę."},
        reasons={1: "Praca odpowiada na pytanie, bo opisuje cukrzycę u dzieci."},
    )
    assert "[1] **Cukrzyca**\nRok: 2020\nAutorzy: Jan Kowalski\n" in text
    assert "\nBadanie dotyczy cukrzycy u dzieci. Druga część opisuje metodę." in text
    assert "Praca odpowiada na pytanie" not in text
    assert "W abstrakcie" not in text
    assert "W związku z pytaniem" not in text
    assert "nauki medyczne i o zdrowiu" in text


def test_trend_window_defaults_to_ten_years_and_honours_the_question():
    from src.agent.orchestrator import _trend_window

    assert _trend_window("Jaki jest trend w naukach medycznych?") == (2017, 2026)
    assert _trend_window("trend ostatnich 5 lat w naukach społecznych") == (2022, 2026)
    assert _trend_window("trend 2018-2021") == (2018, 2021)
    assert _trend_window("trend od 2015") == (2015, 2026)


def test_ndcg_rewards_a_higher_rank():
    relevant = ["a", "b"]
    assert ndcg_at_k(["a", "b"], relevant, 10) > ndcg_at_k(["b", "x", "a"], relevant, 10)
    assert recall_at_k(["a", "b", "c"], relevant, 10) == 1.0
    assert recall_at_k(["c"], relevant, 10) == 0.0
