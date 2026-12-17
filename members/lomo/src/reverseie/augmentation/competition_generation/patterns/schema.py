from .base import CompetitionPattern


class SchemaPattern(CompetitionPattern):
    competition_pattern = "schema"
    ranking_feature = "row_similarity"

    def prerequisites(self, schema):
        if not any(set(group) & set(schema.target_fields) and len(group) >= 2 for group in schema.schema_groups):
            return "SEMANTIC_FIELD_GROUPS_REQUIRED"

    def eligible(self, target, candidate, schema):
        for group in schema.schema_groups:
            for field in set(group) & set(schema.target_fields):
                for alternative in set(group) - {field}:
                    if (type(candidate[alternative]) is type(target[field])
                            and candidate[alternative] != candidate[field]):
                        return True
        return False
