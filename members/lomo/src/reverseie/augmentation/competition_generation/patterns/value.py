from .base import CompetitionPattern


class ValuePattern(CompetitionPattern):
    competition_pattern = "value"

    def eligible(self, target, candidate, schema):
        return self.different_entity(target, candidate, schema) and self.different_value(target, candidate, schema)
