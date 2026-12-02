"""Translate an abstract into the language of the question.

The chat model invents when it paraphrases. This uses a translation model
and leaves a text alone when it is already in the target language.
"""

from __future__ import annotations

import re
import threading

_PL_LETTERS = set("ąćęłńóśźż")
_PL_WORDS = {
    "oraz",
    "jest",
    "się",
    "nie",
    "jakie",
    "jaki",
    "jaka",
    "które",
    "ktore",
    "która",
    "ktora",
    "publikacje",
    "publikacji",
    "autorzy",
    "artykuł",
    "artykule",
    "badania",
    "badaniu",
    "wyniki",
    "metody",
    "dzieci",
    "pracy",
    "cukrzycy",
    "cukrzyca",
}
_EN_WORDS = {
    "the",
    "and",
    "of",
    "in",
    "to",
    "for",
    "with",
    "that",
    "this",
    "from",
    "is",
    "are",
    "by",
    "on",
    "as",
}

_MODELS = {
    ("en", "pl"): "gsarti/opus-mt-tc-en-pl",
    ("pl", "en"): "Helsinki-NLP/opus-mt-pl-en",
}
_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple] = {}


def question_language(question: str) -> str:
    raw = question or ""
    if any(char in raw.lower() for char in _PL_LETTERS):
        return "pl"
    if re.search(
        r"\b(jakie|jaki|jaka|któr\w*|ktor\w*|publikac\w*|trend\w*|nauk\w*|"
        r"autor\w*|dzieci|jest|są|sa)\b",
        raw,
        flags=re.IGNORECASE,
    ):
        return "pl"
    if re.search(
        r"\b(which|what|who|where|how|papers|publications|discuss|about|the|and)\b",
        raw,
        flags=re.IGNORECASE,
    ):
        return "en"
    return _language(raw, default="pl")


def text_language(text: str) -> str:
    return _language(text, default="en")


def _language(text: str, default: str) -> str:
    raw = (text or "").lower()
    if any(char in raw for char in _PL_LETTERS):
        return "pl"
    words = set(re.findall(r"[a-zà-ž]+", raw))
    polish = len(words & _PL_WORDS)
    english = len(words & _EN_WORDS)
    if polish > english and polish >= 1:
        return "pl"
    if english > polish and english >= 1:
        return "en"
    return default


def into_question_language(text: str, question: str) -> str:
    """Full abstract in the question language. Original text if translation fails."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return cleaned
    target = question_language(question)
    source = text_language(cleaned)
    if source == target or (source, target) not in _MODELS:
        return cleaned
    try:
        return _translate(cleaned, source, target) or cleaned
    except Exception:
        return cleaned


def _pieces(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        if len(words) <= 60:
            pieces.append(sentence.strip())
            continue
        for start in range(0, len(words), 60):
            pieces.append(" ".join(words[start : start + 60]))
    return pieces or [text.strip()]


def _bundle(source: str, target: str):
    key = (source, target)
    with _lock:
        if key not in _cache:
            from transformers import MarianMTModel, MarianTokenizer

            name = _MODELS[key]
            tokenizer = MarianTokenizer.from_pretrained(name)
            model = MarianMTModel.from_pretrained(name)
            if model.config.tie_word_embeddings:
                model.lm_head.weight = model.model.shared.weight
            model.eval()
            _cache[key] = (tokenizer, model)
        return _cache[key]


def _translate(text: str, source: str, target: str) -> str:
    import torch

    tokenizer, model = _bundle(source, target)
    pieces = _pieces(text)
    translated: list[str] = []
    for start in range(0, len(pieces), 8):
        batch = pieces[start : start + 8]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            generated = model.generate(**encoded, max_length=512, num_beams=1)
        translated.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return " ".join(part.strip() for part in translated if part.strip())
