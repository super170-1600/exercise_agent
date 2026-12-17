from .base import CompetitionPattern


class TuplePattern(CompetitionPattern):
    competition_pattern = "tuple"
    ranking_feature = "row_similarity"

    def prerequisites(self, schema):
        if len(schema.tuple_fields or schema.fields) < 2:
            return "TUPLE_REQUIRES_MULTIPLE_FIELDS"

    def eligible(self, target, candidate, schema):
        fields = schema.tuple_fields or schema.fields
        matched = sum(target[k] == candidate[k] for k in fields)
        return min(2, len(fields) - 1) <= matched < len(fields)
