from .base import CompetitionPattern


class TemporalPattern(CompetitionPattern):
    competition_pattern = "temporal"
    ranking_feature = "row_similarity"

    def prerequisites(self, schema):
        if not schema.temporal_fields:
            return "TEMPORAL_FIELDS_REQUIRED"

    def eligible(self, target, candidate, schema):
        return (not self.different_entity(target, candidate, schema)
                and any(target[k] != candidate[k] for k in schema.temporal_fields)
                and self.different_value(target, candidate, schema))
