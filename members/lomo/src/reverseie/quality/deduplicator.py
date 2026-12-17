from __future__ import annotations

import re
from difflib import SequenceMatcher


def normalized(text: str) -> str: return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.casefold())).strip()


class Deduplicator:
    def __init__(self, similarity_threshold: float):
        self.threshold=similarity_threshold; self.texts=[]; self.instructions=[]

    def check_text(self, text: str) -> str | None:
        if text in self.texts: return "EXACT_DUPLICATE"
        norm=normalized(text)
        if any(norm == normalized(old) for old in self.texts): return "NORMALIZED_DUPLICATE"
        if any(SequenceMatcher(None,norm,normalized(old)).ratio() >= self.threshold for old in self.texts): return "TEMPLATE_DUPLICATE"
        self.texts.append(text); return None

    def instruction_skeleton(self, instruction: str, aliases: list[str]) -> str:
        out=instruction.casefold()
        for alias in aliases: out=out.replace(alias.casefold(),"{field}")
        return re.sub(r"\s+"," ",out).strip()
