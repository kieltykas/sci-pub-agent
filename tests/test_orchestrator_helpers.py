import pytest

from src.agent import orchestrator as orch


class TestChitchatAndOffTopic:
    @pytest.mark.parametrize("text", ["hej", "dzień dobry", "thanks!", "ok", "jak się masz?", "what's up"])
    def test_chitchat(self, text):
        assert orch._looks_like_chitchat(text)

    @pytest.mark.parametrize("text", ["hej, pokaż publikacje", "okay show papers", ""])
    def test_not_chitchat(self, text):
        assert not orch._looks_like_chitchat(text)

    @pytest.mark.parametrize(
        "text",
        ["jaka pogoda w krakowie", "tell me a joke", "what's the weather today", "kurs dolara dziś"],
    )
    def test_off_topic(self, text):
        assert orch._looks_off_topic(text)

    def test_domain_words_win_over_off_topic(self):
        assert not orch._looks_off_topic("paper about weather forecast")
        assert not orch._looks_off_topic("publikac o pogodzie")
        assert not orch._looks_off_topic("neutrino oscillations")

    @pytest.mark.parametrize("text", ["publikacje o pogodzie", "pogoda w kierunku neutrino"])
    def test_inflected_domain_words_win_over_off_topic(self, text):
        assert not orch._looks_off_topic(text)


class TestClassifyIntent:
    @pytest.mark.parametrize(
        "question,intent",
        [
            ("Co-authors of Jan Kowalski", "coauthor"),
            ("authors in the field neutrino", "direction_authors"),
            ("autorzy tematu silica", "direction_authors"),
            ("Kto napisał tę pracę?", "author"),
            ("publications by Ada Lovelace", "author"),
            ("trend dla neutrino", "trend"),
            ("Ile tematów jest w bazie?", "trend"),
            ("Popularność tematu sol-gel", "trend"),
            ("sol-gel silica electrodes", "semantic"),
            ("   HELLO  ", "chitchat"),
        ],
    )
    def test_routes(self, question, intent):
        assert orch.classify_intent(question) == intent


class TestStandaloneShift:
    def test_new_subject(self):
        assert orch._standalone_shift("a historia polski?") == "historia polski"
        assert orch._standalone_shift("And quantum optics") == "quantum optics"

    @pytest.mark.parametrize(
        "text",
        [
            "historia polski",
            "a ",
            "a w roku 2010?",
            "a 2005",
            "a kto napisał tę pracę?",
            "a ten autor?",
            "and that paper",
            "a autorzy?",
        ],
    )
    def test_follow_ups_are_not_shifted(self, text):
        assert orch._standalone_shift(text) is None


    @pytest.mark.parametrize("text", ["a współautorzy?", "a współautorów?"])
    def test_inflected_follow_ups_are_not_shifted(self, text):
        assert orch._standalone_shift(text) is None


class TestLooksLikeFollowup:
    @pytest.mark.parametrize(
        "text",
        ["a co z tym?", "i jeszcze raz", "kto jest autorem tej pracy", "who wrote that paper", "the same for 2010"],
    )
    def test_followups(self, text):
        assert orch._looks_like_followup(text)

    @pytest.mark.parametrize("text", ["papers about neutrino", "ankieta", "introduction"])
    def test_standalone(self, text):
        assert not orch._looks_like_followup(text)


class TestExtractors:
    def test_extract_year(self):
        assert orch._extract_year("prace z 2010 roku") == 2010
        assert orch._extract_year("rok 1999 i 2005") == 1999
        assert orch._extract_year("rok 2101 lub 12345") is None
        assert orch._extract_year("bez roku") is None

    @pytest.mark.parametrize(
        "question,expected",
        [
            ("Współautorzy dla Anna Nowak?", "Anna Nowak"),
            ("co-authors of Ada Lovelace", "Ada Lovelace"),
            ("Profil autora Jan Kowalski.", "Jan Kowalski"),
            ("author profile Ada", "Ada"),
            ("publikacje Kowalski", "Kowalski"),
            ("publications by Smith", "Smith"),
            ("Co wiadomo o Jan Maria Rokita", "Maria Rokita"),
            ("xyz?", "xyz?"),
        ],
    )
    def test_extract_author_query(self, question, expected):
        assert orch._extract_author_query(question) == expected

    @pytest.mark.parametrize(
        "question,expected",
        [
            ("Kto publikuje w kierunku neutrino?", "neutrino"),
            ("prace z kierunkiem fizyka", "fizyka"),
            ("authors of the direction machine learning", "machine learning"),
            ("who publishes in the field optics?", "optics"),
            ("autorzy w temacie silica", "silica"),
            ("neutrino?", "neutrino"),
        ],
    )
    def test_extract_direction_query(self, question, expected):
        assert orch._extract_direction_query(question) == expected

    def test_direction_is_explicit(self):
        assert orch._direction_is_explicit("kto publikuje w kierunku neutrino")
        assert not orch._direction_is_explicit("kto publikuje w kierunku tym")
        assert not orch._direction_is_explicit("who publishes in the field this?")
        assert not orch._direction_is_explicit(" ?")

    @pytest.mark.parametrize(
        "question,expected",
        [
            ("trend dla neutrino", "neutrino"),
            ("Jaki jest temat silica?", "silica"),
            ("topic graph networks", "graph networks"),
            ("What is the neutrino popularity", "neutrino popularity"),
            ("trend?", "trend?"),
        ],
    )
    def test_extract_topic_query(self, question, expected):
        assert orch._extract_topic_query(question) == expected


class TestNormalizeHistory:
    def test_filters_and_cleans(self):
        history = [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "  pytanie  "},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "odpowiedź\n\n_intent: `trend`_"},
            {"content": "no role"},
            {"role": "user", "content": "x" * 5000},
        ]
        out = orch._normalize_history(history)
        assert out[0] == {"role": "user", "content": "pytanie"}
        assert out[1] == {"role": "assistant", "content": "odpowiedź"}
        assert len(out[2]["content"]) == 4000
        assert len(out) == 3

    def test_keeps_last_40_and_handles_none(self):
        history = [{"role": "user", "content": str(i)} for i in range(50)]
        out = orch._normalize_history(history)
        assert len(out) == 40
        assert out[0]["content"] == "10"
        assert orch._normalize_history(None) == []


class TestParseRewriteJson:
    def test_plain_json(self):
        raw = '{"standalone_query": " autorzy pracy X ", "intent": "AUTHOR"}'
        assert orch._parse_rewrite_json(raw) == {
            "standalone_query": "autorzy pracy X",
            "intent": "author",
        }

    def test_markdown_fence_and_surrounding_text(self):
        fenced = '```json\n{"standalone_query": "q", "intent": "trend"}\n```'
        assert orch._parse_rewrite_json(fenced)["intent"] == "trend"
        noisy = 'Oto JSON: {"standalone_query": "q", "intent": "coauthor"} koniec'
        assert orch._parse_rewrite_json(noisy)["intent"] == "coauthor"

    def test_unknown_or_missing_intent_becomes_semantic(self):
        assert orch._parse_rewrite_json('{"standalone_query": "q", "intent": "weird"}')["intent"] == "semantic"
        assert orch._parse_rewrite_json('{"standalone_query": "q"}')["intent"] == "semantic"

    @pytest.mark.parametrize(
        "raw",
        ["not json", "{broken", '{"intent": "trend"}', '{"standalone_query": "  "}', "prefix {bad json} suffix"],
    )
    def test_invalid(self, raw):
        assert orch._parse_rewrite_json(raw) is None


class TestOffTopicAnswer:
    def test_english(self):
        assert orch._off_topic_answer("What's the weather?").startswith("That question")

    def test_polish(self):
        assert orch._off_topic_answer("Jaka jest pogoda?").startswith("To pytanie")
        assert orch._off_topic_answer("what is pogoda w Łodzi").startswith("To pytanie")


class TestSlimTools:
    def test_strips_lists_and_shortens(self):
        tools = {
            "scalar": 5,
            "direction_authors": {
                "query": "x",
                "publications": [1, 2],
                "authors": [
                    {"name": f"A{i}", "orcid_id": None, "n_publications": i, "publications": [1]}
                    for i in range(20)
                ],
            },
            "author_profile": {
                "matches": [
                    {"name": "M", "orcid_id": "o", "topics": ["t"], "publications": [1, 2, 3]}
                ]
                * 7
            },
            "topic_trend": {"series": [{"year": y, "count": 1} for y in range(2000, 2010)]},
            "short": {"series": [{"year": 2000, "count": 1}]},
        }
        slim = orch._slim_tools(tools)
        assert slim["scalar"] == 5
        assert "publications" not in slim["direction_authors"]
        assert len(slim["direction_authors"]["authors"]) == 12
        assert slim["direction_authors"]["authors"][3] == {"name": "A3", "orcid_id": None, "n_publications": 3}
        assert len(slim["author_profile"]["matches"]) == 5
        assert slim["author_profile"]["matches"][0]["n_publications"] == 3
        assert [p["year"] for p in slim["topic_trend"]["series"]] == [2000, 2009]
        assert slim["short"]["series"] == [{"year": 2000, "count": 1}]
        assert "publications" in tools["direction_authors"]


class TestGrounding:
    def test_fold(self):
        assert orch._fold("Zażółć GĘŚLĄ") == "zazolc gesla"
        assert orch._fold(None) == ""

    def test_cites_source_needs_two_long_words(self):
        sources = [{"metadata": {"title": "Neutrino oscillations in reactor experiments"}}]
        assert orch._cites_source("See neutrino oscillations.", sources)
        assert not orch._cites_source("Only neutrino here.", sources)
        assert not orch._cites_source("anything", [{"metadata": {"title": "Short one"}}])
        assert not orch._cites_source("anything", [{}])

    def test_cites_source_ignores_diacritics(self):
        sources = [{"metadata": {"title": "Zażółcone powłoki krzemionkowe"}}]
        assert orch._cites_source("praca o zazolcone powloki", sources)

    def test_grounded_titles_limit_and_heading(self):
        sources = [{"metadata": {"title": f"T{i}", "year": 2000 + i}} for i in range(7)]
        text = orch._grounded_titles("prace o neutrinach", sources)
        lines = text.splitlines()
        assert lines[0] == "Najbliższe publikacje:"
        assert lines[1] == "- [1] T0 (2000)"
        assert len(lines) == 6
        assert orch._grounded_titles("any good books?", sources).startswith("W zbiorze nie ma")


def test_sources_from_papers_dedupes_and_fills_defaults():
    papers = [
        {"object_id": "1", "title": "A", "year": 2000, "doi": None},
        {"object_id": "1", "title": "A dup"},
        {"object_id": None, "title": "No id"},
        {"object_id": None, "title": "No id 2", "topic_label": "t"},
    ]
    sources = orch._sources_from_papers(papers)
    assert [s["id"] for s in sources] == ["1", "No id", "No id 2"]
    assert sources[0]["metadata"] == {
        "object_id": "1",
        "title": "A",
        "year": 2000,
        "doi": "",
        "topic_label": "",
    }
    assert sources[0]["text"] == ""
    assert sources[2]["metadata"]["topic_label"] == "t"
