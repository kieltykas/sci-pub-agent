import json

import pytest

from src.ingest.chunking import chunk_publication
from src.ingest.load_jsonl import (
    _split_keyword_blob,
    clean_text,
    iter_jsonl,
    load_jsonl,
    parse_raw_record,
)
from src.schemas import Abstract, Author, Publication


class TestCleanText:
    def test_collapses_whitespace(self):
        assert clean_text("  a \n\t b  ") == "a b"

    def test_empty_values(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""


class TestSplitKeywordBlob:
    def test_splits_on_separators(self):
        assert _split_keyword_blob("alpha; beta | gamma / delta") == [
            "alpha",
            "beta",
            "gamma",
            "delta",
        ]

    def test_keeps_short_phrases(self):
        assert _split_keyword_blob("sol gel silica") == ["sol gel silica"]

    def test_long_blob_is_split_into_words(self):
        blob = " ".join(f"w{i}" for i in range(13))
        assert _split_keyword_blob(blob) == [f"w{i}" for i in range(13)]

    def test_nested_lists_and_empty(self):
        assert _split_keyword_blob(["a;b", ["c"]]) == ["a", "b", "c"]
        assert _split_keyword_blob("   ") == []
        assert _split_keyword_blob(";;") == []


class TestParseRawRecord:
    def test_full_record(self):
        pub = parse_raw_record(
            {
                "objectId": 123,
                "title": "  Some   title ",
                "year": 2005,
                "doi": "10.1/x",
                "abstracts": [{"languageCode": None, "content": " text\n here "}],
                "keywords": [{"languageCode": "pol", "keywords": ["a; b", "c"]}],
                "authors": [
                    {
                        "objectId": "o1",
                        "name": " Jan ",
                        "lastName": "Kowalski",
                        "uuid": "u1",
                        "documentHash": "h",
                    }
                ],
            }
        )
        assert pub.object_id == "123"
        assert pub.title == "Some title"
        assert pub.year == 2005
        assert pub.doi == "10.1/x"
        assert pub.abstracts[0].language_code == "eng"
        assert pub.abstracts[0].content == "text here"
        assert pub.keywords[0].language_code == "pol"
        assert pub.keywords[0].keywords == ["a", "b", "c"]
        author = pub.authors[0]
        assert author.full_name == "Jan Kowalski"
        assert author.author_key == "uuid:u1"
        assert author.document_hash == "h"

    def test_minimal_record(self):
        pub = parse_raw_record({"objectId": "m"})
        assert pub.title == ""
        assert pub.year is None
        assert pub.abstracts == [] and pub.keywords == [] and pub.authors == []

    def test_missing_object_id_raises(self):
        with pytest.raises(KeyError):
            parse_raw_record({"title": "no id"})


class TestLoadJsonl:
    def test_ndjson(self, tmp_path):
        path = tmp_path / "pubs.jsonl"
        path.write_text(
            "\n".join(json.dumps({"objectId": str(i), "title": f"T{i}"}) for i in range(3)) + "\n",
            encoding="utf-8",
        )
        pubs = load_jsonl(path)
        assert [p.object_id for p in pubs] == ["0", "1", "2"]
        assert [p.object_id for p in iter_jsonl(str(path))] == ["0", "1", "2"]

    def test_concatenated_pretty_json(self, tmp_path):
        path = tmp_path / "pretty.jsonl"
        path.write_text(
            json.dumps({"objectId": "a", "title": "Ł"}, indent=2, ensure_ascii=False)
            + "\n\n"
            + json.dumps({"objectId": "b"}, indent=4),
            encoding="utf-8",
        )
        pubs = load_jsonl(path)
        assert [p.object_id for p in pubs] == ["a", "b"]
        assert pubs[0].title == "Ł"

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("  \n", encoding="utf-8")
        assert load_jsonl(path) == []

    def test_invalid_json_reports_offset(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"objectId": "a"}\n{broken', encoding="utf-8")
        with pytest.raises(ValueError, match="offset 18"):
            load_jsonl(path)

    def test_bundled_sample_loads(self):
        from src.config import ROOT

        sample = ROOT / "data" / "raw" / "publications-sample.jsonl"
        if not sample.exists():
            pytest.skip("sample data not present")
        pubs = load_jsonl(sample)
        assert pubs
        assert all(p.object_id for p in pubs)


class TestChunkPublication:
    def _pub(self, text_len: int, **kwargs) -> Publication:
        return Publication(
            object_id="p",
            title="T",
            abstracts=[Abstract(content="x" * text_len)] if text_len else [],
            **kwargs,
        )

    def test_metadata_defaults(self):
        chunk = chunk_publication(self._pub(5))[0]
        meta = chunk["metadata"]
        assert chunk["id"] == "p::0"
        assert meta["year"] == -1
        assert meta["topic_id"] == -1
        assert meta["doi"] == ""
        assert meta["topic_label"] == ""
        assert meta["author_keys"] == ""
        assert meta["chunk_index"] == 0

    def test_metadata_authors_and_values(self):
        pub = self._pub(
            5,
            year=2001,
            doi="d",
            topic_id=3,
            topic_label="lab",
            authors=[Author(name="A", last_name="B", orcid_id="1"), Author(uuid="u")],
        )
        meta = chunk_publication(pub)[0]["metadata"]
        assert meta["year"] == 2001
        assert meta["topic_id"] == 3
        assert meta["author_keys"] == "orcid:1|uuid:u"
        assert meta["author_names"] == "A B|"

    def test_empty_text_falls_back_to_object_id(self):
        pub = Publication(object_id="only-id", title="")
        chunks = chunk_publication(pub)
        assert chunks[0]["text"] == "only-id"

    def test_long_text_is_split_with_overlap(self):
        pub = self._pub(250)
        chunks = chunk_publication(pub, max_chars=100, overlap=20)
        text = pub.searchable_text()
        assert [c["id"] for c in chunks] == ["p::0", "p::1", "p::2"]
        assert [c["metadata"]["chunk_index"] for c in chunks] == [0, 1, 2]
        assert chunks[0]["text"] == text[0:100].strip()
        assert chunks[1]["text"] == text[80:180]
        assert chunks[2]["text"] == text[160:253]
        assert all(len(c["text"]) <= 100 for c in chunks)

    def test_text_at_limit_is_single_chunk(self):
        pub = self._pub(97)
        assert len(chunk_publication(pub, max_chars=100)) == 1
