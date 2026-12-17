from .base import CompetitionPattern


class RelationPattern(CompetitionPattern):
    competition_pattern = "relation"
    ranking_feature = "row_similarity"

    def prerequisites(self, schema):
        if not schema.relation_fields:
            return "RELATION_FIELDS_REQUIRED"

    def eligible(self, target, candidate, schema):
        subject, predicate, obj = schema.relation_fields
        return (target[subject] == candidate[subject] and target[predicate] == candidate[predicate]
                and target[obj] != candidate[obj])
