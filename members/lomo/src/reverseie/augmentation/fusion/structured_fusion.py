from hashlib import sha256

from .base import FusionStrategy


class StructuredCodeFusion(FusionStrategy):
    fusion_method = "structured_code"

    def render(self, pair, context, record_order):
        lines = []
        atomic_facts = []
        records = context.ordered_records(record_order)
        keys = [*context.target_records, *context.distractor_record_keys]
        offset = 0
        for index, cells in enumerate(context.cells(pair, record_order), 1):
            heading = f"记录 {index}：" if pair.language == "zh" else f"Record {index}: "
            lines.append(heading + "; ".join(f"{label} = {value}" for _, label, value in cells) + ".")
            cursor = offset + len(heading)
            for field_index, (field, label, surface) in enumerate(cells):
                start = cursor + len(label) + 3
                value = records[index - 1][field]
                if value is not None and surface.strip() and value != [] and value != {}:
                    atomic_facts.append({
                        "record_key": keys[record_order[index - 1]], "canonical_field": field,
                        "value": value, "evidence": surface, "start": start, "end": start + len(surface),
                        "clause_id": f"record:{index}:field:{field_index}",
                        "source_fragment_id": f"record:{index}",
                    })
                cursor += len(label) + 3 + len(surface) + 2
            offset += len(lines[-1]) + 1
        text = "\n".join(lines)
        return text, {"rendering": "deterministic_record_blocks",
                                  "record_evidence": [[line] for line in lines],
                                  "record_evidence_order": list(record_order),
                                  "atomic_evidence": {"text_sha256": sha256(text.encode("utf8")).hexdigest(),
                                                      "facts": atomic_facts}}
