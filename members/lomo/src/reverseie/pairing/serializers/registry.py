from __future__ import annotations

import json
from collections import defaultdict

def _escape(value):
    if value is None: return ""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

class DirectJsonSerializer:
    format_id="direct_json_object"
    def serialize(self, schema, rows): return {field:(rows[0].get(field) if rows else None) for field in schema}
    def validate(self, output): return isinstance(output,dict)

class ColumnsRowsJsonSerializer:
    format_id="columns_rows_json"
    def serialize(self, schema, rows): return {"columns":list(schema),"rows":[{field:row.get(field) for field in schema} for row in rows]}
    def validate(self, output): return isinstance(output,dict) and set(output)=={"columns","rows"}

class MarkdownTableSerializer:
    format_id="markdown_table"
    def serialize(self, schema, rows):
        columns=list(schema); header="| " + " | ".join(_escape(x) for x in columns) + " |"
        divider="| " + " | ".join("---" for _ in columns) + " |"
        body=["| " + " | ".join(_escape(row.get(field)) for field in columns) + " |" for row in rows]
        return "\n".join([header,divider,*body])
    def validate(self, output):
        if not isinstance(output,str): return False
        lines=[x for x in output.splitlines() if x.strip()]
        return len(lines)>=3 and len({len(x.replace("\\|","").split("|")) for x in lines})==1

class SerializerRegistry:
    def __init__(self): self._serializers={}
    def register(self, serializer): self._serializers[serializer.format_id]=serializer
    def get(self, format_id): return self._serializers[format_id]
    def serialize(self, format_id, schema, rows): return self.get(format_id).serialize(schema,rows)
    def validate(self, format_id, output): return self.get(format_id).validate(output)
    @property
    def format_ids(self): return tuple(self._serializers)

default_registry=SerializerRegistry()
for serializer in (MarkdownTableSerializer(),DirectJsonSerializer(),ColumnsRowsJsonSerializer()): default_registry.register(serializer)
