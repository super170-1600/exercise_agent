"""Adapters that reuse Base generation for one-record sentence rendering."""
from __future__ import annotations

import json
import re

from reverseie.core import SourceItem


class BaseRecordRenderer:
    """Render every supplied record with the same configured TextGenerator."""

    def __init__(self, text_generator):
        self.text_generator = text_generator

    def render(self, source_id, domain, language, records, required_surfaces):
        if len(records) != len(required_surfaces):
            raise ValueError("BASE_RECORD_RENDERER_INPUT_MISMATCH")
        sentences = []
        for index, (record, surfaces) in enumerate(zip(records, required_surfaces)):
            source_record = dict(record)
            source_record["_record_key"] = str(index)
            source = SourceItem(
                f"{source_id}:sentence:{index}", domain, language, [source_record])
            document = self.text_generator.generate(source, extra_rules=[
                "Express every supplied source field and value explicitly.",
                "Write exactly one complete sentence, regardless of field count.",
                "Include these exact evidence strings verbatim: "
                + json.dumps([surface for _, _, surface in surfaces], ensure_ascii=False),
                "Describe only this one record; do not compare it with other records.",
                "Do not infer time, cause, source, transport, destination, delivery, ownership, or transaction purpose.",
            ])
            sentence = document.canonical_text.strip()
            parts = [part for part in re.split(r"(?<!\d)(?<=[.!?])\s+", sentence)
                     if part.strip()]
            if len(parts) != 1:
                raise ValueError("BASE_RECORD_RENDERER_NOT_SINGLE_SENTENCE")
            sentences.append(sentence)
        return sentences
