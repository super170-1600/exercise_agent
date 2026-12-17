from .base import CompetitionPattern


class AttributeBindingPattern(CompetitionPattern):
    competition_pattern = "attribute_binding"
    ranking_feature = "row_similarity"

    def prerequisites(self, schema):
        if len(set(schema.fields) - set(schema.entity_fields)) < 2:
            return "MULTIPLE_ATTRIBUTES_REQUIRED"

    def eligible(self, target, candidate, schema):
        attributes = set(schema.fields) - set(schema.entity_fields)
        return (self.different_entity(target, candidate, schema) and self.different_value(target, candidate, schema)
                and sum(target[k] != candidate[k] for k in attributes) >= 2)
