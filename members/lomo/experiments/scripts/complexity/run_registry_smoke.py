"""Small source-verified registry smoke, one atomic matched triplet per field."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import sys

from reverseie.augmentation.expression_pool import SchemaExpressionRegistry
from reverseie.augmentation.registry_canonicalization import RegistryCanonicalizationController
from reverseie.dataset.exporting.reading import positive_task_pair
from reverseie.dataset.exporting.schema_registry import encode_schema_registry_sample


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def run(base, registry_path, output, seed=20260918):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    registry = SchemaExpressionRegistry.load(registry_path)
    controller = RegistryCanonicalizationController(registry)
    parents = [positive_task_pair(json.loads(line)) for line in Path(base).read_text(encoding="utf8").splitlines() if line.strip()]
    hashes = {str(base): digest(base), str(registry_path): digest(registry_path)}
    for audit in registry.source_audit.values():
        hashes[audit["source_table"]] = audit["sha256"]
    rng = random.Random(seed)
    rng.shuffle(parents)
    parents.sort(key=lambda p: p.header_mode not in {"open", "open_header"})
    accepted, rejected, coverage = [], [], []
    for domain in registry.domains:
        for field in registry.fields(domain):
            gate = registry.coverage_gate(domain, field)
            entry = registry.entry(domain, field)
            field_parents = [p for p in parents if p.domain == domain and field in p.selected_canonical_fields]
            result = {"domain": domain, "source_table": registry.source_audit[domain]["source_table"],
                      "source_column": entry["source_column"], "canonical_field": field,
                      "base_field_count": len(field_parents), "gate": gate, "smoke_status": "not_ready"}
            for parent in field_parents:
                mode = "open" if parent.header_mode in {"open", "open_header"} else "explicit"
                try:
                    triplet = controller.generate(parent, field, seed=seed + len(coverage), instruction_mode=mode)
                    controller.validate_triplet(parent, triplet)
                except ValueError as exc:
                    rejected.append({"parent_id": parent.task_view_id, "domain": domain,
                                     "canonical_field": field, "instruction_mode": mode,
                                     "levels": ["low", "mid", "high"], "reason": str(exc),
                                     "unit_of_attempt": "atomic_triplet"})
                    continue
                accepted.extend(triplet)
                result.update(smoke_status="PASS", triplet_id=triplet[0]["triplet_id"])
                break
            coverage.append(result)
    for name, rows in (("schema_augmented_pairs.jsonl", [encode_schema_registry_sample(r) for r in accepted]),
                       ("rejected_pairs.jsonl", rejected)):
        (root / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    totals = {"domains": len(registry.domains), "fields": len(coverage),
              "low_expressions": sum(r["gate"].get("counts", {}).get("low", 0) for r in coverage),
              "mid_expressions": sum(r["gate"].get("counts", {}).get("mid", 0) for r in coverage),
              "high_templates": sum(r["gate"].get("counts", {}).get("high", 0) for r in coverage)}
    source_total = sum(r["source_fields_total"] for r in registry.source_audit.values())
    canonical_total = sum(r["canonical_fields_total"] for r in registry.source_audit.values())
    summary = {"registry": totals, "coverage": {"source_fields_total": source_total,
        "canonical_fields_total": canonical_total, "registry_covered": len(coverage),
        "source_coverage_percent": len(coverage) / source_total * 100,
        "canonical_coverage_percent": len(coverage) / canonical_total * 100},
        "attempted_triplets": len(accepted) // 3 + len(rejected), "PASS_triplets": len(accepted) // 3,
        "REJECT_triplets": len(rejected), "attempted": len(accepted) + 3 * len(rejected),
        "PASS": len(accepted), "REJECT": 3 * len(rejected),
        "reject_reason_triplets": dict(Counter(r["reason"] for r in rejected)),
        "source_audit": registry.source_audit, "field_coverage": coverage}
    for key in ("domain", "canonical_field", "cs_level", "instruction_mode"):
        summary["pass_by_" + key] = dict(Counter(r[key] for r in accepted))
        summary["reject_by_" + key] = (dict.fromkeys(("low", "mid", "high"), len(rejected)) if key == "cs_level"
            else {k: v * 3 for k, v in Counter(r[key] for r in rejected).items()})
    summary["status"] = "PASS" if (len(accepted) == 3 * len(coverage) and all(
        summary["pass_by_domain"].get(d, 0) >= 6 for d in registry.domains)) else "NOT READY"
    summary["interpretation"] = "Structural generation/QC smoke; semantic review and model difficulty are not established."
    write_json(root / "audit.json", summary)
    examples = ["# Matched triplets for human review", "Seeded selection: two covered fields per domain. Gold is the unchanged full parent output."]
    for domain in registry.domains:
        groups = {r["canonical_field"]: [x for x in accepted if x["triplet_id"] == r["triplet_id"]]
                  for r in accepted if r["domain"] == domain and r["cs_level"] == "low"}
        for field in rng.sample(list(groups), min(2, len(groups))):
            group = groups[field]
            examples.extend([f"## {domain} / {field}", "```json", json.dumps({
                "triplet_id": group[0]["triplet_id"], "parent_id": group[0]["parent_id"],
                "instruction_mode": group[0]["instruction_mode"], "Base": group[0]["original_text"],
                "original_instruction": group[0]["original_instruction"],
                "variants": [{"level": r["cs_level"], "expression": r["surface_expression"],
                              "instruction": r["instruction"], "text": r["text"]} for r in group],
                "Gold": group[0]["gold"]}, ensure_ascii=False, indent=2), "```"])
    (root / "examples.md").write_text("\n\n".join(examples), encoding="utf8")
    shutil.copyfile(registry_path, root / "registry_snapshot.json")
    assert hashes == {p: digest(p) for p in hashes}, "SOURCE_CHANGED"
    write_json(root / "manifest.json", {"seed": seed, "base_count": len(parents),
        "experiment": "EXP-20260918-005", "run": root.name,
        "input_sha256": hashes, "registry_sha256": registry.digest,
        "source_code_sha256": {p: digest(p) for p in [__file__,
            "src/reverseie/augmentation/expression_pool/registry.py",
            "src/reverseie/dataset/exporting/schema_registry.py",
            "src/reverseie/augmentation/registry_canonicalization.py"]},
        "output_sha256": {p.name: digest(p) for p in root.iterdir() if p.is_file()},
        "python": sys.version, "llm_calls": 0, "training": None,
        "selection": "seeded shuffle; prioritize original open parents; atomic triplet acceptance; first eligible parent per field"})
    print(json.dumps({k: v for k, v in summary.items() if k not in {"source_audit", "field_coverage"}}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="data/generated/base/multitable-base-sft/train_pairs.jsonl")
    parser.add_argument("--registry", default="configs/augmentation/schema_expression_registry.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260918)
    args = parser.parse_args()
    run(args.base, args.registry, args.output, args.seed)
