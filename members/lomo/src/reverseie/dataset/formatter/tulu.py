from __future__ import annotations

import json
from typing import Any

from reverseie.core import CanonicalSample


class TuluFormatter:
    """Pure formatting layer; it performs no tokenization or loss masking."""

    def __init__(self, output_format: str = "messages", system_prompt: str | None = None):
        if output_format not in {"messages", "prompt_completion"}:
            raise ValueError("output_format must be messages or prompt_completion")
        self.output_format = output_format
        self.system_prompt = system_prompt

    @staticmethod
    def _target(target: Any) -> str:
        return target if isinstance(target, str) else json.dumps(target, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _user(sample: CanonicalSample) -> str:
        return f"{sample.instruction}\n\n{sample.source_text}"

    def format(self, sample: CanonicalSample) -> dict[str, Any]:
        user, assistant = self._user(sample), self._target(sample.target)
        if self.output_format == "prompt_completion":
            return {"prompt": user, "completion": assistant}
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(({"role": "user", "content": user}, {"role": "assistant", "content": assistant}))
        return {"messages": messages}
