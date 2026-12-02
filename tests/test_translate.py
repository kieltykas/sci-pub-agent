from src.translate import into_question_language, question_language, text_language


def test_question_language_follows_polish_even_without_diacritics():
    assert question_language("Jakie publikacje dotycza cukrzycy u dzieci?") == "pl"
    assert question_language("Which papers discuss solar energy?") == "en"


def test_abstract_language_uses_the_text_itself():
    assert text_language("Type 1 diabetes is one of the most frequent diseases in children.") == "en"
    assert text_language("Badanie dotyczy cukrzycy u dzieci i opisuje metodę.") == "pl"


def test_polish_abstract_is_not_sent_to_the_translator(monkeypatch):
    def boom(text, source, target):
        raise AssertionError(f"translated {source}->{target}: {text}")

    monkeypatch.setattr("src.translate._translate", boom)
    original = "Badanie dotyczy cukrzycy u dzieci. Druga część opisuje metodę."
    assert into_question_language(original, "Jakie publikacje dotyczą cukrzycy?") == original


def test_english_abstract_is_replaced_for_a_polish_question(monkeypatch):
    monkeypatch.setattr(
        "src.translate._translate",
        lambda text, source, target: f"{source}:{target}",
    )
    assert (
        into_question_language(
            "Type 1 diabetes is frequent in children.",
            "Jakie publikacje dotyczą cukrzycy u dzieci?",
        )
        == "en:pl"
    )
