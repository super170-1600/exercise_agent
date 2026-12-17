"""Deterministic structural diagnostics for multi-record prose."""
from __future__ import annotations

import re


SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+|(?<=[。！？])\s*")
CROSS_REFERENCE_RE = re.compile(
    r"\b(?:former|latter|first|second|third|another|both|respectively|these|those)\b|"
    r"(?:前者|后者|第一|第二|第三|另一|两者|分别)", re.I)
COMPARISON_RE = re.compile(
    r"\b(?:while|whereas|compared|same|different|but|than|respectively)\b|"
    r"(?:而|相比|相同|不同|分别)", re.I)
CONNECTIVE_RE = re.compile(
    r"\b(?:while|whereas|and|but|also|however|meanwhile|then|another|both|respectively)\b|"
    r"(?:而|并且|同时|但是|此外|随后|另一|两者|分别)", re.I)
CHRONOLOGY_RE = re.compile(
    r"\b(?:later|earlier|subsequently|following that|before that|after that|then)\b|"
    r"(?:随后|之后|此前|后来|接着)", re.I)
LOGISTICS_RE = re.compile(
    r"\b(?:shipped? to|destined for|delivered? to|originates? from|originated from|transported? to)\b|"
    r"(?:运往|发往|目的地为|产自|源自)", re.I)
CAUSAL_RE = re.compile(r"\b(?:caused|because|therefore|resulted in)\b", re.I)
CONTROLLED_RELATION_RE = re.compile(
    r"\b(?:shipped? to|destined for|delivered? to|originates? from|later|previously|"
    r"subsequently|following that|because|therefore)\b|"
    r"(?:运往|发往|目的地为|产自|源自|随后|此前|因为|因此)", re.I)


def unsupported_relation_markers(text, fields):
    folded_fields = " ".join(fields).casefold()
    issues = []
    if not any(term in folded_fields for term in ("time", "date", "year", "month", "day")):
        issues.extend("chronology:" + match.group(0) for match in CHRONOLOGY_RE.finditer(text))
    if not any(term in folded_fields for term in
               ("ship", "destination", "delivery", "delivered", "origin")):
        issues.extend("logistics:" + match.group(0) for match in LOGISTICS_RE.finditer(text))
    if not any(term in folded_fields for term in ("cause", "reason", "result")):
        issues.extend("causal:" + match.group(0) for match in CAUSAL_RE.finditer(text))
    return issues


def introduced_relation_markers(text, sentence_pool):
    source = " ".join(sentence_pool).casefold()
    return [match.group(0) for match in CONTROLLED_RELATION_RE.finditer(text)
            if match.group(0).casefold() not in source]


def _repeated_opening_count(sentences):
    openings = []
    for sentence in sentences:
        tokens = re.findall(r"[A-Za-z]+|[\u3400-\u9fff]", sentence.casefold())[:3]
        if tokens:
            openings.append(tuple(tokens))
    return len(openings) - len(set(openings))


def sentence_fusion_diagnostics(sentence_pool, final_text, fields=()):
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(final_text)
                 if part.strip()]
    connectives = len(CONNECTIVE_RE.findall(final_text))
    introduced = introduced_relation_markers(final_text, sentence_pool)
    return {
        "record_count": len(sentence_pool),
        "sentence_count": len(sentences),
        "one_record_one_sentence_detected": len(sentences) == len(sentence_pool),
        "shared_sentence_count": max(0, len(sentence_pool) - len(sentences)),
        "cross_record_reference_detected": bool(CROSS_REFERENCE_RE.search(final_text)),
        "comparison_marker_detected": bool(COMPARISON_RE.search(final_text)),
        "discourse_connective_count": connectives,
        "original_sentence_count": len(sentence_pool),
        "final_sentence_count": len(sentences),
        "conjunction_count": connectives,
        "repeated_template_reduction": (
            _repeated_opening_count(sentence_pool) - _repeated_opening_count(sentences)),
        "forbidden_relation_markers": introduced,
        "forbidden_relation_hits": len(introduced),
        "before_length": sum(len(sentence) for sentence in sentence_pool),
        "after_length": len(final_text),
        "sentence_reduction_ratio": (
            (len(sentence_pool) - len(sentences)) / len(sentence_pool)
            if sentence_pool else 0.0),
        "unsupported_relation_markers": (
            unsupported_relation_markers(final_text, fields) if fields else []),
    }


def discourse_diagnostics(text, records, fields):
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(text)
                 if part.strip()]
    memberships = []
    for sentence in sentences:
        present = set()
        for index, row in enumerate(records):
            distinctive = [str(row[field]) for field in fields
                           if sum(other.get(field) == row.get(field) for other in records) == 1]
            if any(value and value in sentence for value in distinctive):
                present.add(index)
        memberships.append(present)
    shared = sum(len(indices) > 1 for indices in memberships)
    one_each = (len(sentences) == len(records) and shared == 0 and
                sorted(index for indices in memberships for index in indices)
                == list(range(len(records))))
    return {
        "record_count": len(records),
        "sentence_count": len(sentences),
        "one_record_one_sentence_detected": one_each,
        "shared_sentence_count": shared,
        "cross_record_reference_detected": bool(CROSS_REFERENCE_RE.search(text)),
        "comparison_marker_detected": bool(COMPARISON_RE.search(text)),
        "discourse_connective_count": len(CONNECTIVE_RE.findall(text)),
    }
