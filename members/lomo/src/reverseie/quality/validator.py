from __future__ import annotations

import json
import re

from reverseie.core import GeneratedDocument, TaskPair
from reverseie.core.contracts import ValidationResult
from reverseie.pairing.serializers import default_registry


PLACEHOLDER = re.compile(r"(?i)(<[^>]+>|\{\{[^}]+\}\}|\b(?:todo|tbd|placeholder)\b)")
INTERNAL = re.compile(r"(?i)\b(?:source_id|record_id|group_id|task_view_id|internal_record_id)\b")
MOJIBAKE_MARKERS = frozenset("锛銆鍑璇鐨鏃鍦瀛绀鍙鏉鏄浠缁鏁閲")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
CJK = re.compile(r"[\u3400-\u9fff]")
SENTENCE_SPLIT = re.compile(r"[。！？!?]+|(?<!\d)\.(?!\d)")


def has_mojibake(text: str) -> bool:
    """Detect replacement characters and dense, common UTF-8/GBK mojibake."""
    if "\ufffd" in text:
        return True
    return sum(character in MOJIBAKE_MARKERS for character in text) >= 2


class TextValidator:
    def __init__(self, config=None):
        self.config = config or {}

    def assess(self, document: GeneratedDocument, expected_language: str | None = None) -> dict[str, list[str]]:
        text = document.canonical_text.strip(); errors=[]; warnings=[]
        if not text: errors.append("EMPTY_TEXT")
        if self.config.get("reject_on_placeholder", True) and PLACEHOLDER.search(text): errors.append("PLACEHOLDER_PRESENT")
        if INTERNAL.search(text): errors.append("INTERNAL_ID_VISIBLE")
        if "\ufffd" in text: errors.append("TEXT_ENCODING_CORRUPTION")
        elif has_mojibake(text): warnings.append("POSSIBLE_TEXT_ENCODING_CORRUPTION")
        if CONTROL.search(text): errors.append("TEXT_CONTROL_CHARACTER_PRESENT")
        if text.startswith(("```", "{", "[")) or text.endswith("```"): errors.append("TEXT_NOT_NATURAL_PASSAGE")
        if text and len(text) < int(self.config.get("min_text_characters", 20)): warnings.append("TEXT_TOO_SHORT")
        if len(text) > int(self.config.get("max_text_characters", 6000)): warnings.append("TEXT_TOO_LONG")
        if expected_language == "zh" and self.config.get("require_language_match", True) and text and not CJK.search(text): warnings.append("TEXT_LANGUAGE_MISMATCH")
        sentences=[part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]
        if len(sentences) >= 3 and len(set(sentences)) / len(sentences) < float(self.config.get("min_unique_sentence_ratio", 0.7)): warnings.append("TEXT_REPETITION_EXCESSIVE")
        return {"hard_errors": errors, "warnings": warnings}

    def validation_result(
        self,
        document: GeneratedDocument,
        expected_language: str | None = None,
    ) -> ValidationResult:
        assessment = self.assess(document, expected_language)
        return ValidationResult.from_codes(
            errors=assessment["hard_errors"],
            warnings=assessment["warnings"],
            metadata={"assessment": assessment},
        )

    def validate(self, document: GeneratedDocument, expected_language: str | None = None) -> list[str]:
        return self.assess(document, expected_language)["hard_errors"]


class PairValidator:
    def validate(self, pair: TaskPair) -> list[str]:
        errors=[]; gold=pair.gold_answer
        if pair.serializer not in default_registry.format_ids or not default_registry.validate(pair.serializer,gold): errors.append("INSTRUCTION_GOLD_CONFLICT")
        schema_keys=list(pair.surface_schema)
        if pair.serializer == "direct_json_object": actual_keys=list(gold)
        elif pair.serializer == "columns_rows_json": actual_keys=gold.get("columns",[])
        else:
            header=gold.splitlines()[0] if isinstance(gold,str) and gold.splitlines() else ""
            actual_keys=[x.strip().replace("\\|","|") for x in header.strip("|").split("|")]
        if schema_keys != actual_keys: errors.append("SCHEMA_GOLD_CONFLICT")
        if len(pair.selected_canonical_fields) != len(set(pair.selected_canonical_fields)): errors.append("DUPLICATE_TASK_FIELD")
        if not pair.gold_lineage or any(not row.get("evidence") for row in pair.gold_lineage): errors.append("GOLD_TEXT_MISMATCH")
        if pair.instruction_fallback_used != bool(pair.audit_metadata.get("fallback_reason")): errors.append("FALLBACK_AUDIT_MISMATCH")
        if has_mojibake(pair.instruction) or any(has_mojibake(key) for key in pair.surface_schema): errors.append("TASK_ENCODING_CORRUPTION")
        format_words={"markdown_table":"markdown","direct_json_object":"json","columns_rows_json":"json"}
        if format_words.get(pair.serializer,"") not in pair.instruction.casefold(): errors.append("INSTRUCTION_SERIALIZER_MISMATCH")
        return errors

    def validation_result(self, pair: TaskPair) -> ValidationResult:
        errors = self.validate(pair)
        return ValidationResult.from_codes(
            errors=errors,
            metadata={"errors": errors},
        )
