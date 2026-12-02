from src.schemas import Abstract, Author, KeywordSet, Publication


class TestAuthor:
    def test_full_name_strips_missing_parts(self):
        assert Author(name="Ada", last_name="Lovelace").full_name == "Ada Lovelace"
        assert Author(name="", last_name="Lovelace").full_name == "Lovelace"
        assert Author().full_name == ""

    def test_author_key_priority(self):
        full = Author(object_id="o", uuid="u", orcid_id="0000", name="A", last_name="B")
        assert full.author_key == "orcid:0000"
        assert Author(object_id="o", uuid="u").author_key == "uuid:u"
        assert Author(object_id="o").author_key == "oid:o"

    def test_author_key_falls_back_to_lowercase_name(self):
        assert Author(name="Ada", last_name="LOVELACE").author_key == "name:lovelace|ada"


class TestPublication:
    def test_primary_abstract_prefers_language(self):
        pub = Publication(
            object_id="1",
            title="T",
            abstracts=[
                Abstract(language_code="pol", content="polski"),
                Abstract(language_code="eng", content="  english  "),
            ],
        )
        assert pub.primary_abstract() == "english"
        assert pub.primary_abstract(prefer="pol") == "polski"

    def test_primary_abstract_skips_empty_preferred(self):
        pub = Publication(
            object_id="1",
            title="T",
            abstracts=[
                Abstract(language_code="eng", content="   "),
                Abstract(language_code="pol", content="polski"),
            ],
        )
        assert pub.primary_abstract() == "polski"

    def test_primary_abstract_empty(self):
        assert Publication(object_id="1", title="T").primary_abstract() == ""
        pub = Publication(object_id="1", title="T", abstracts=[Abstract(content=" ")])
        assert pub.primary_abstract() == ""

    def test_keyword_list_prefers_language_and_copies(self):
        source = ["alpha", "beta"]
        pub = Publication(
            object_id="1",
            title="T",
            keywords=[
                KeywordSet(language_code="pol", keywords=["gamma"]),
                KeywordSet(language_code="eng", keywords=source),
            ],
        )
        result = pub.keyword_list()
        assert result == ["alpha", "beta"]
        result.append("mutated")
        assert pub.keyword_list() == ["alpha", "beta"]
        assert pub.keyword_list(prefer="pol") == ["gamma"]

    def test_keyword_list_falls_back_to_any_language(self):
        pub = Publication(
            object_id="1",
            title="T",
            keywords=[
                KeywordSet(language_code="eng", keywords=[]),
                KeywordSet(language_code="pol", keywords=["gamma"]),
            ],
        )
        assert pub.keyword_list() == ["gamma"]
        assert Publication(object_id="1", title="T").keyword_list() == []

    def test_search_text_normalises_whitespace_and_joins_parts(self):
        pub = Publication(
            object_id="1",
            title="  A   title ",
            abstracts=[Abstract(content="first\n\nabstract"), Abstract(content="  ")],
            keywords=[KeywordSet(keywords=["k1", "  k  2 ", ""])],
        )
        assert pub.publication_search_text() == "A title\n\nfirst abstract\n\nk1 k 2"

    def test_search_text_cut_and_searchable_text_unlimited(self):
        pub = Publication(object_id="1", title="x" * 50, abstracts=[Abstract(content="y" * 50)])
        assert len(pub.publication_search_text(max_chars=20)) == 20
        assert len(pub.searchable_text()) == 50 + 2 + 50

    def test_search_text_empty_publication(self):
        assert Publication(object_id="1", title="").publication_search_text() == ""
