"""Bounded deterministic C_S smoke over existing Base pairs; never edits inputs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from reverseie.augmentation.expression_pool import SchemaMapper
from reverseie.augmentation.expression_pool.schema_mapper import normalize_schema_expression
from reverseie.augmentation.schema_canonicalization import SchemaCanonicalizationController
from reverseie.dataset.exporting.reading import positive_task_pair


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def audit_bags(path, mapper):
    bags = json.loads(Path(path).read_text(encoding="utf8"))
    rows = []
    expressions = set()
    for field, bag in sorted(bags.items()):
        unique = set(map(normalize_schema_expression, bag["expressions"]))
        expressions.update(unique)
        expansions = [e for e in unique if e != normalize_schema_expression(field)]
        rows.append({"canonical": field, "expression_count": len(unique),
                     "uniquely_resolved_count": sum(mapper.resolve(e) == field for e in unique),
                     "ambiguous_expressions": [e for e in sorted(unique) if len(mapper.candidates(e)) > 1],
                     "expansion_count": len(expansions),
                     "unique_expansion_count": sum(mapper.resolve(e) == field for e in expansions)})
    return {"canonical_field_count": len(rows), "fields": rows,
            "distinct_surface_expressions": len(expressions),
            "uniquely_resolved_expressions": sum(len(mapper.candidates(e)) == 1 for e in expressions),
            "ambiguous_expression_count": sum(len(mapper.candidates(e)) > 1 for e in expressions),
            "ambiguous_expressions": {e: mapper.candidates(e) for e in sorted(expressions) if len(mapper.candidates(e)) > 1},
            "fields_without_expansion": [r["canonical"] for r in rows if not r["expansion_count"]],
            "fields_without_unique_expansion": [r["canonical"] for r in rows if not r["unique_expansion_count"]],
            "preferred_fields_by_count_only": [r["canonical"] for r in rows if r["unique_expansion_count"] >= 3],
            "caution": "Unique lookup does not establish semantic equivalence; reviewed rules further restrict generation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="data/generated/base/multitable-base-sft/train_pairs.jsonl")
    parser.add_argument("--bags", default="configs/bags/bag_store_expanded.json")
    parser.add_argument("--rules", default="configs/augmentation/schema_canonicalization_smoke.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260918)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    inputs = {p: digest(p) for p in (args.base, args.bags, args.rules)}
    mapper = SchemaMapper.from_bags(args.bags)
    rules = json.loads(Path(args.rules).read_text(encoding="utf8"))
    controller = SchemaCanonicalizationController(mapper, rules)
    pairs = [positive_task_pair(json.loads(line)) for line in Path(args.base).read_text(encoding="utf8").splitlines() if line.strip()]
    rng = random.Random(args.seed)
    candidates = [(p, f) for p in pairs for f in p.selected_canonical_fields if f in rules]
    rng.shuffle(candidates)
    accepted, rejected = [], []
    used, fields, domains = set(), Counter(), Counter()
    for difficulty in ("low", "mid", "high"):
        by_mode = {mode: list(candidates) for mode in ("explicit_paraphrase", "open_schema")}
        for slot in range(10):
            mode = "explicit_paraphrase" if slot % 2 == 0 else "open_schema"
            available = by_mode[mode]
            available.sort(key=lambda item: (domains[item[0].domain], fields[item[1]]))
            while available:
                parent, field = available.pop(0)
                if parent.task_view_id in used:
                    continue
                try:
                    result = controller.augment(parent, [field], difficulty=difficulty,
                                                seed=args.seed + len(accepted), augmentation_mode=mode)
                except ValueError as exc:
                    rejected.append({"parent_id": parent.task_view_id, "canonical": field,
                                     "difficulty": difficulty, "augmentation_mode": mode, "reason": str(exc)})
                    continue
                accepted.append(result.to_dict())
                used.add(parent.task_view_id)
                fields[field] += 1
                domains[parent.domain] += 1
                break
    for filename, rows in (("schema_augmented_pairs.jsonl", accepted), ("rejected_pairs.jsonl", rejected)):
        (root / filename).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    bag_audit = audit_bags(args.bags, mapper)
    bag_audit["base_fields_missing_from_bags"] = sorted({f for p in pairs for f in p.selected_canonical_fields} - {r["canonical"] for r in bag_audit["fields"]})
    summary = {"attempted": len(accepted) + len(rejected), "PASS": len(accepted), "REJECT": len(rejected),
               "difficulty": dict(Counter(r["difficulty"] for r in accepted)),
               "augmentation_mode": dict(Counter(r["augmentation_mode"] for r in accepted)),
               "reject_reasons": dict(Counter(r["reason"] for r in rejected)),
               "covered_canonical_fields": dict(fields), "covered_domains": dict(domains),
               "bag_audit": bag_audit,
               "status": "PASS" if len(accepted) == 30 and len(fields) >= 10 and len(domains) >= 5 else "NOT READY"}
    summary["attempted_by_difficulty"] = dict(Counter(r["difficulty"] for r in accepted + rejected))
    summary["attempted_by_mode"] = dict(Counter(r["augmentation_mode"] for r in accepted + rejected))
    summary["reject_by_difficulty"] = dict(Counter(r["difficulty"] for r in rejected))
    summary["reject_by_mode"] = dict(Counter(r["augmentation_mode"] for r in rejected))
    write_json(root / "audit.json", summary)
    examples = ["# Seeded smoke examples", "Generation recipe levels are not measured C_S values or demonstrated model difficulty."]
    for difficulty in ("low", "mid", "high"):
        subset = [r for r in accepted if r["difficulty"] == difficulty]
        for row in rng.sample(subset, min(3, len(subset))):
            examples.extend([f"## {difficulty} / {row['augmentation_mode']} / {row['parent_id']}",
                             "```json", json.dumps({k: row[k] for k in ("schema_mappings", "original_instruction", "instruction", "original_text", "text", "gold")}, ensure_ascii=False, indent=2), "```"])
    examples_text = "\n\n".join(examples) + "\n"
    (root / "examples.md").write_text(examples_text, encoding="utf8")
    assert inputs == {p: digest(p) for p in inputs}, "INPUT_CHANGED"
    write_json(root / "manifest.json", {"experiment": "EXP-20260918-004", "run": root.name,
               "seed": args.seed, "base_count": len(pairs), "input_sha256": inputs,
               "controller_sha256": digest("src/reverseie/augmentation/schema_canonicalization.py"),
               "runner_sha256": digest(__file__), "python": sys.version,
               "output_sha256": {p.name: digest(p) for p in root.iterdir() if p.is_file()},
               "training": None, "llm_calls": 0, "requested_pass_count": 30,
               "selection": "seeded shuffle, greedy domain/edited-field coverage, unique parents; reject until quotas or exhaustion"})
    print(json.dumps({k: v for k, v in summary.items() if k != "bag_audit"}, indent=2))
    print(examples_text)


if __name__ == "__main__":
    main()
