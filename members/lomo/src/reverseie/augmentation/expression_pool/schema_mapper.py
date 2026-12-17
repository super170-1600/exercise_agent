"""Read-only canonical lookup over existing bags or ExpressionPool resources."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata


def normalize_schema_expression(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("INVALID_SCHEMA_EXPRESSION")
    return " ".join(unicodedata.normalize("NFKC", expression).casefold().split())


class SchemaMapper:
    """A frozen view/index, not a second expression store. Ambiguity never picks a winner."""
    def __init__(self, bags: dict, *, source: str = "in_memory", source_sha256: str | None = None):
        self._bags = deepcopy(bags)
        self.source = source
        self._index: dict[str, set[str]] = {}
        for field, bag in self._bags.items():
            normalize_schema_expression(field)
            if not isinstance(bag, dict) or not isinstance(bag.get("expressions"), list):
                raise ValueError("INVALID_SCHEMA_BAG")
            for expression in [field, *bag["expressions"]]:
                key = normalize_schema_expression(expression)
                self._index.setdefault(key, set()).add(field)
        self._snapshot = json.dumps(self._bags, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.digest = sha256(self._snapshot.encode("utf8")).hexdigest()
        self.source_sha256 = source_sha256 or self.digest

    @classmethod
    def from_bags(cls, path):
        from reverseie.quality.entropy import load_bags
        return cls(load_bags(path), source=str(path), source_sha256=sha256(Path(path).read_bytes()).hexdigest())

    @classmethod
    def from_pools(cls, pools, *, source="expression_pools"):
        # Caller chooses the existing reviewed/frozen pool; no expander/judge invocation.
        return cls({pool.field: {"pool_id": pool.pool_id,
                                "expressions": [item.expression for item in pool.expressions]}
                    for pool in pools.values()}, source=source)

    def get_expressions(self, canonical_field: str) -> tuple[str, ...]:
        return tuple(self._bags.get(canonical_field, {}).get("expressions", ()))

    def candidates(self, expression: str) -> tuple[str, ...]:
        return tuple(sorted(self._index.get(normalize_schema_expression(expression), ())))

    def resolve(self, expression: str) -> str | None:
        candidates = self.candidates(expression)
        return candidates[0] if len(candidates) == 1 else None

    def is_canonical(self, field: str) -> bool:
        return field in self._bags and self.resolve(field) == field

    def inspect(self, expression: str) -> dict:
        candidates = self.candidates(expression)
        return {"expression": expression, "canonical_field": self.resolve(expression),
                "candidates": list(candidates),
                "status": "resolved" if len(candidates) == 1 else "ambiguous" if candidates else "unknown"}

    def mentions(self, text: str, canonical_field: str) -> list[dict]:
        matches = []
        for expression in sorted(set((canonical_field, *self.get_expressions(canonical_field)))):
            # Match raw text to preserve offsets; do not stem, pluralize or guess synonyms.
            pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in expression.split()) + r"(?!\w)"
            for hit in re.finditer(pattern, text, re.IGNORECASE):
                matches.append({**self.inspect(expression), "start": hit.start(), "end": hit.end(), "text": hit[0]})
        return matches
