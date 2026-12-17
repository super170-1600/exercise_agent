from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class DependencyParserUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class DependencyToken:
    index: int
    text: str
    start: int
    end: int
    head: int
    dependency: str
    sentence: int


@dataclass(frozen=True)
class ParsedDocument:
    text: str
    tokens: tuple[DependencyToken, ...]


class DependencyParser(Protocol):
    def parse(self, text: str) -> ParsedDocument: ...


class SpacyDependencyParser:
    """Lazy spaCy wrapper. Import and model loading happen only at construction."""

    def __init__(self, model: str = "en_core_web_sm"):
        try:
            import spacy
        except ImportError as exc:
            raise DependencyParserUnavailable(
                "Dependency parser is not installed. Install spaCy and an English model; see framework/README.md."
            ) from exc
        try:
            self.nlp = spacy.load(model)
        except OSError as exc:
            raise DependencyParserUnavailable(
                f"Dependency parser model is not installed: {model}. See framework/README.md."
            ) from exc
        if not self.nlp.has_pipe("parser"):
            raise DependencyParserUnavailable(f"Dependency parser model has no parser component: {model}")

    def parse(self, text: str) -> ParsedDocument:
        doc = self.nlp(text)
        sentence_ids = {}
        for sentence_id, sentence in enumerate(doc.sents):
            for token in sentence:
                sentence_ids[token.i] = sentence_id
        tokens = tuple(
            DependencyToken(token.i, token.text, token.idx, token.idx + len(token.text), token.head.i, token.dep_, sentence_ids[token.i])
            for token in doc
        )
        return ParsedDocument(text, tokens)
