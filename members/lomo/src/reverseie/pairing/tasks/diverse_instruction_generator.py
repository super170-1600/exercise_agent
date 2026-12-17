from __future__ import annotations


class InstructionGenerator:
    """Render deterministic instruction variants selected by the task RNG."""

    _FIXED = {
        "en": (
            "Extract these fields from the passage: {fields}. Return {shape}.",
            "Return only {fields} from the passage, formatted as {shape}.",
            "Create a structured record for {fields} using {shape}.",
            "What values does the passage give for {fields}? Answer with {shape}.",
        ),
        "zh": (
            "请从正文提取以下字段：{fields}，并返回{shape}。",
            "仅提取正文中的这些字段：{fields}，输出为{shape}。",
            "请把正文中的{fields}整理成{shape}。",
            "正文中{fields}分别是什么？请用{shape}回答。",
        ),
    }
    _OPEN = {
        "en": (
            "Review this {intent} and recover all extractable information as {shape}.",
            "Convert all useful information in this {intent} into {shape}.",
        ),
        "zh": (
            "请审阅这份{intent}，提取全部可用信息并返回{shape}。",
            "请将这份{intent}中的全部有效信息整理为{shape}。",
        ),
    }

    def variant_count(self, header_type: str, language: str) -> int:
        templates = self._OPEN if header_type == "open_header" else self._FIXED
        return len(templates[language])

    def render(self, header_type, aliases, language, serializer, intent, all_records, variant=0):
        fields = "、".join(aliases) if language == "zh" else ", ".join(aliases)
        shapes={
            "zh":{"columns_rows_json":"包含 columns 和 rows 的 JSON 对象","direct_json_object":"JSON 对象","markdown_table":"Markdown 表格"},
            "en":{"columns_rows_json":"a JSON object with columns and rows","direct_json_object":"a JSON object","markdown_table":"a Markdown table"},
        }
        shape=shapes[language][serializer]
        templates = self._OPEN[language] if header_type == "open_header" else self._FIXED[language]
        instruction = templates[variant % len(templates)].format(fields=fields, shape=shape, intent=intent)
        if all_records:
            instruction += " 请处理正文中的所有记录。" if language == "zh" else " Process every record in the passage."
        return instruction
