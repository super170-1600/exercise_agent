from __future__ import annotations

from collections import defaultdict

from reverseie.pairing.serializers import default_registry


class GoldBuilder:
    def build(self, facts, aliases, serializer):
        lineage=[{"record_key":f.record_key,"canonical_field":f.canonical_field,"surface_field":aliases[f.canonical_field],"value":f.value,"evidence":f.evidence} for f in facts]
        fields=list(dict.fromkeys(f.canonical_field for f in facts)); by_record=defaultdict(dict)
        for fact in facts: by_record[fact.record_key][aliases[fact.canonical_field]]=fact.value
        schema=[aliases[f] for f in fields];rows=[by_record[key] for key in by_record]
        gold=default_registry.serialize(serializer,schema,rows)
        return gold,lineage
