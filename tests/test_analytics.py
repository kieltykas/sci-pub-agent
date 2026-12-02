import pytest

from src.analytics.tools import AnalyticsTools, describe_growth
from src.ingest.store import MetadataStore
from tests.helpers import sample_publications


@pytest.fixture
def tools(store):
    return AnalyticsTools(store)


class TestDescribeGrowth:
    @pytest.mark.parametrize(
        "first,last,expected",
        [
            (10, 12, "wzrost"),
            (10, 11, "podobny poziom"),
            (10, 9, "podobny poziom"),
            (10, 8, "spadek"),
            (0, 5, "wzrost"),
            (0, 0, "podobny poziom"),
        ],
    )
    def test_labels(self, first, last, expected):
        series = [{"year": 2000, "count": first}, {"year": 2001, "count": 99}, {"year": 2002, "count": last}]
        assert describe_growth(series) == expected

    def test_needs_two_points(self):
        assert describe_growth([]) is None
        assert describe_growth([{"year": 2000, "count": 5}]) is None


class TestTopicTrend:
    def test_multi_year_trend(self, tools):
        trend = tools.topic_trend("neutrino")
        assert trend["series"] == [{"year": 2000, "count": 1}, {"year": 2010, "count": 1}]
        assert trend["total"] == 2
        assert trend["pattern"] == "podobny poziom"
        assert trend["note"] is None
        assert trend["year_span"] == [2000, 2010]
        assert {p["object_id"] for p in trend["publications"]} == {"p1", "p2"}

    def test_single_year_gets_note(self, tools):
        trend = tools.topic_trend("silica")
        assert trend["series"] == [{"year": 2010, "count": 1}]
        assert trend["pattern"] is None
        assert "2010" in trend["note"]
        assert [p["object_id"] for p in trend["publications"]] == ["p3"]

    def test_unknown_topic(self, tools):
        trend = tools.topic_trend("astrology")
        assert trend["series"] == []
        assert trend["total"] == 0
        assert "Brak lat" in trend["note"]
        assert trend["publications"] == []

    def test_year_bounds(self, tools):
        assert tools.topic_trend("neutrino", year_from=2005)["series"] == [
            {"year": 2010, "count": 1}
        ]
        assert tools.topic_trend("neutrino", year_to=2005)["series"] == [
            {"year": 2000, "count": 1}
        ]

    def test_match_by_topic_id_and_case(self, tools):
        assert tools.topic_trend("0")["total"] == 2
        assert tools.topic_trend("  NEUTRINO ")["total"] == 2


class TestTopTopics:
    def test_uses_stored_topics(self, tools):
        result = tools.top_topics()
        assert result["year"] is None
        assert [(t["topic_id"], t["count"]) for t in result["topics"]] == [(0, 2), (1, 2)]
        assert result["total"] == 4
        assert len(result["publications"]) == 4

    def test_year_filter_and_limit(self, tools):
        result = tools.top_topics(year=2000, n=1)
        assert result["topics"] == [{"topic_id": 0, "label": "neutrino physics", "count": 1}]
        assert result["total"] == 1
        assert [p["object_id"] for p in result["publications"]] == ["p1"]

    def test_without_topics_table(self, tmp_path):
        store = MetadataStore(tmp_path / "no_topics.db")
        store.upsert_publications(sample_publications())
        tools = AnalyticsTools(store)
        result = tools.top_topics()
        assert {(t["topic_id"], t["count"]) for t in result["topics"]} == {(0, 2), (1, 2)}
        assert result["total"] == 4
        by_year = tools.top_topics(year=2010)
        assert {(t["topic_id"], t["count"]) for t in by_year["topics"]} == {(0, 1), (1, 1)}
        assert by_year["total"] == 2
        assert tools._topic_ids("silica") == [1]
        store.close()

    def test_empty_database(self, empty_store):
        result = AnalyticsTools(empty_store).top_topics()
        assert result["topics"] == []
        assert result["total"] == 0
        assert result["publications"] == []


class TestAuthorProfile:
    def test_profile_with_coauthors(self, tools):
        result = tools.author_profile("Lovelace")
        assert result["query"] == "Lovelace"
        (profile,) = result["matches"]
        assert profile["name"] == "Ada Lovelace"
        assert profile["orcid_id"] == "0000-0001-0000-0001"
        assert [p["object_id"] for p in profile["publications"]] == ["p1", "p2"]
        assert profile["topics"] == ["neutrino physics"]
        assert profile["coauthors"] == [
            {"name": "Jan Kowalski", "collaborations": 2},
            {"name": "Anna Nowak", "collaborations": 1},
        ]

    def test_unknown_author(self, tools):
        result = tools.author_profile("Nobody")
        assert result["matches"] == []
        assert result["note"] == "No author found."


class TestPublicationAuthors:
    def test_ordered_authors_and_skips_unknown(self, tools):
        result = tools.publication_authors(["p2", "missing", ""])
        assert result["object_ids"] == ["p2", "missing", ""]
        (paper,) = result["papers"]
        assert paper["title"] == "Atmospheric neutrino detectors overview"
        assert paper["year"] == 2010
        assert paper["authors"] == ["Ada Lovelace", "Jan Kowalski", "Anna Nowak"]

    def test_empty(self, tools):
        assert tools.publication_authors([])["papers"] == []


class TestDirectionAuthors:
    def test_authors_ranked_by_paper_count(self, tools):
        result = tools.direction_authors("neutrino")
        assert result["note"] is None
        assert result["total_authors"] == 3
        names = [(a["name"], a["n_publications"]) for a in result["authors"]]
        assert names == [("Jan Kowalski", 2), ("Ada Lovelace", 2), ("Anna Nowak", 1)]
        jan = result["authors"][0]
        assert jan["topics"] == ["neutrino physics"]
        assert [p["object_id"] for p in jan["publications"]] == ["p1", "p2"]

    def test_limits(self, tools):
        result = tools.direction_authors("neutrino", limit_authors=1, limit_papers=1)
        assert len(result["authors"]) == 1
        assert len(result["authors"][0]["publications"]) == 1
        assert result["total_authors"] == 3

    def test_counts_papers_outside_trend_years(self, tools):
        result = tools.direction_authors("silica")
        assert {(a["name"], a["n_publications"]) for a in result["authors"]} == {
            ("Anna Nowak", 1),
            ("Jan Kowalski", 1),
        }

    def test_unknown_direction(self, tools):
        result = tools.direction_authors("astrology")
        assert result["authors"] == []
        assert result["total_authors"] == 0
        assert "Nie znaleziono" in result["note"]

    def test_topic_without_papers(self, empty_store):
        empty_store.upsert_topics({7: {"label": "empty direction"}})
        result = AnalyticsTools(empty_store).direction_authors("empty")
        assert result["authors"] == []
        assert "Nie znaleziono" in result["note"]


class TestTopicIds:
    def test_matching(self, tools):
        assert tools._topic_ids("") == []
        assert tools._topic_ids("   ") == []
        assert tools._topic_ids(None) == []
        assert tools._topic_ids("1") == [1]
        assert sorted(tools._topic_ids("i")) == [0, 1]

    def test_topic_clause(self, tools):
        assert tools._topic_clause([1, 2]) == ("topic_id IN (?,?)", [1, 2])


class TestCoauthorGraph:
    def test_depth_one(self, tools):
        graph = tools.coauthor_graph("Lovelace")
        assert graph["seed"] == "orcid:0000-0001-0000-0001"
        assert graph["depth"] == 1
        assert {n["name"] for n in graph["nodes"]} == {"Ada Lovelace", "Jan Kowalski", "Anna Nowak"}
        edges = {(e["source"], e["target"]): e["weight"] for e in graph["edges"]}
        assert edges == {
            ("orcid:0000-0001-0000-0001", "uuid:uu-jan"): 2,
            ("name:nowak|anna", "orcid:0000-0001-0000-0001"): 1,
        }

    def test_depth_two_and_clamping(self, tools):
        graph = tools.coauthor_graph("Lovelace", depth=10)
        assert graph["depth"] == 2
        pairs = {(e["source"], e["target"]) for e in graph["edges"]}
        assert ("name:nowak|anna", "uuid:uu-jan") in pairs
        assert len(pairs) == 3
        assert tools.coauthor_graph("Lovelace", depth=0)["depth"] == 1

    def test_unknown_author(self, tools):
        graph = tools.coauthor_graph("Nobody")
        assert graph["nodes"] == [] and graph["edges"] == []
        assert graph["note"] == "No author found."
