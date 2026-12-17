"""Domain-scoped schema expressions, typed templates and source coverage gates."""
from copy import deepcopy
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from string import Formatter

import yaml

from .schema_mapper import SchemaMapper, normalize_schema_expression


VALUE_TYPES = {"string", "integer", "float", "percentage", "currency", "date", "identifier", "categorical"}


def placeholders(template: str, *, expression: bool = False) -> set[str]:
    allowed = {"value", "entity", "unit"} | ({"expression"} if expression else set())
    found = []
    for _, name, spec, conversion in Formatter().parse(template):
        if name is not None:
            if name not in allowed or spec or conversion:
                raise ValueError("registry_invalid_placeholder")
            found.append(name)
    if found.count("value") != 1:
        raise ValueError("registry_value_placeholder_required_once")
    return set(found)


class SchemaExpressionRegistry:
    """A versioned typed resource using SchemaMapper for all phrase lookup.

    Legacy bag formats remain unchanged. Source CSV/config verification is mandatory
    for production loading; in-memory construction supports independent unit tests.
    """
    def __init__(self, resource: dict):
        self._resource = deepcopy(resource)
        if resource.get("version") != "schema-expression-registry-1":
            raise ValueError("registry_unsupported_version")
        self.digest = sha256(json.dumps(resource, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self._mappers = {}
        self.source_audit = {}
        for domain, record in self._resource["domains"].items():
            bags = {}
            for field, entry in record["fields"].items():
                if entry["value_type"] not in VALUE_TYPES:
                    raise ValueError("registry_invalid_value_type")
                if not isinstance(entry["unit"], str):
                    raise ValueError("registry_invalid_unit")
                if entry["unit"] and not entry.get("unit_basis"):
                    raise ValueError("registry_unit_basis_required")
                for template in entry["source_forms"] + entry["high"]["templates"]:
                    slots = placeholders(template)
                    if entry["unit"] and "unit" not in slots:
                        raise ValueError("registry_unit_placeholder_required")
                slots = placeholders(entry["explicit_template"], expression=True)
                if "expression" not in slots or (entry["unit"] and "unit" not in slots):
                    raise ValueError("registry_explicit_template_invalid")
                phrases = entry["low"]["expressions"] + entry["mid"]["expressions"]
                for phrase in phrases:
                    normalize_schema_expression(phrase)
                    if "{" in phrase or "}" in phrase:
                        raise ValueError("registry_invalid_expression")
                if set(map(normalize_schema_expression, entry["low"]["expressions"])) & set(map(normalize_schema_expression, entry["mid"]["expressions"])):
                    raise ValueError("registry_levels_overlap")
                canonical_like = normalize_schema_expression(field.replace("_", " "))
                if any(normalize_schema_expression(e) != canonical_like for e in entry["low"]["expressions"]):
                    raise ValueError("registry_low_not_canonical_like")
                for template in entry["high"]["templates"]:
                    if any(re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", template, re.I)
                           for label in [field, *entry["low"]["expressions"]]):
                        raise ValueError("registry_high_has_explicit_label")
                bags[field] = {"expressions": phrases}
            self._mappers[domain] = SchemaMapper(bags, source="registry:" + self.digest + ":" + domain)

    @classmethod
    def load(cls, path: str | Path, *, root: str | Path = "."):
        resource = json.loads(Path(path).read_text(encoding="utf8"))
        result = cls(resource)
        root = Path(root)
        config = root / resource["source_config"]
        specs = {s["domain"]: s for s in yaml.safe_load(config.read_text(encoding="utf8"))["datasets"]}
        for domain, record in resource["domains"].items():
            source = specs[domain]
            if record["source_table"] != source["path"]:
                raise ValueError("registry_source_table_mismatch")
            path = root / source["path"]
            with path.open(encoding=source.get("encoding", "utf-8-sig"), newline="") as stream:
                headers = next(csv.reader(stream))
            for field, entry in record["fields"].items():
                if source["field_map"].get(field) != entry["source_column"] or entry["source_column"] not in headers:
                    raise ValueError("registry_source_field_unverified")
            result.source_audit[domain] = {"source_table": str(path), "sha256": sha256(path.read_bytes()).hexdigest(),
                "source_columns": headers, "source_fields_total": len(headers),
                "canonical_fields_total": len(source["field_map"]), "registry_covered": len(record["fields"]),
                "source_coverage_percent": 100 * len(record["fields"]) / len(headers),
                "canonical_coverage_percent": 100 * len(record["fields"]) / len(source["field_map"]),
                "config_sha256": sha256(config.read_bytes()).hexdigest()}
        return result

    @property
    def domains(self) -> tuple[str, ...]:
        return tuple(self._resource["domains"])

    def fields(self, domain: str) -> tuple[str, ...]:
        return tuple(self._resource["domains"].get(domain, {}).get("fields", {}))

    def has_field(self, domain: str, canonical_field: str) -> bool:
        return canonical_field in self.fields(domain)

    def entry(self, domain: str, field: str) -> dict:
        if not self.has_field(domain, field):
            raise ValueError("registry_field_missing")
        return deepcopy(self._resource["domains"][domain]["fields"][field])

    def resolve(self, domain: str, expression: str) -> str | None:
        return self._mappers[domain].resolve(expression)

    def mapper(self, domain: str) -> SchemaMapper | None:
        """Domain-scoped frozen mapping used by primary complexity."""
        return self._mappers.get(domain)

    def expression_candidates(self, domain: str, expression: str) -> tuple[str, ...]:
        """Include semantic templates; never resolve a collision by tier order."""
        key = normalize_schema_expression(expression)
        return tuple(sorted(field for field in self.fields(domain)
            if key in {normalize_schema_expression(e) for e in
                [field, *self.entry(domain, field)["low"]["expressions"],
                 *self.entry(domain, field)["mid"]["expressions"],
                 *self.entry(domain, field)["high"]["templates"]]}))

    def coverage_gate(self, domain: str, field: str) -> dict:
        if not self.has_field(domain, field):
            return {"status": "not_ready", "reason": "registry_field_missing"}
        entry = self.entry(domain, field)
        counts = {level: len(set(entry[level]["expressions" if level != "high" else "templates"]))
                  for level in ("low", "mid", "high")}
        unique = all(self.resolve(domain, e) == field for level in ("low", "mid") for e in entry[level]["expressions"])
        ready = counts["low"] >= 1 and counts["mid"] >= 2 and counts["high"] >= 2 and unique
        return {"status": "ready" if ready else "not_ready", "counts": counts,
                "reason": None if ready else "registry_insufficient_or_ambiguous_expressions"}

    def validate_value(self, domain: str, field: str, value) -> None:
        kind = self.entry(domain, field)["value_type"]
        if value is None or isinstance(value, bool) or not str(value).strip():
            raise ValueError("registry_invalid_value")
        if kind in {"integer", "float", "currency", "percentage"}:
            try:
                number = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError("registry_invalid_value_type") from exc
            if not number.is_finite() or (kind == "integer" and number != number.to_integral_value()):
                raise ValueError("registry_invalid_value_type")
        elif not isinstance(value, str):
            raise ValueError("registry_invalid_value_type")
        if kind == "date":
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("registry_invalid_date") from exc

    def render(self, domain: str, field: str, level: str, value_surface: str, *, index: int = 0,
               entity: str | None = None) -> tuple[str, str]:
        if self.coverage_gate(domain, field)["status"] != "ready":
            raise ValueError("registry_field_not_ready")
        entry = self.entry(domain, field)
        self.validate_value(domain, field, value_surface)
        if level not in {"low", "mid", "high"}:
            raise ValueError("registry_invalid_level")
        choices = entry[level]["templates" if level == "high" else "expressions"]
        surface = choices[index % len(choices)]
        template = surface if level == "high" else entry["explicit_template"]
        if "entity" in placeholders(template, expression=level != "high") and not entity:
            raise ValueError("registry_entity_binding_required")
        return template.format(value=value_surface, unit=entry["unit"], entity=entity,
                               expression=surface), surface
