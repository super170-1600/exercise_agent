from ..row_sampling import NaturalRowDistractorSampler
from .base import CompetitionPattern


class RowPattern(CompetitionPattern):
    competition_pattern = "row"

    def pool(self, target, source, schema):
        # Preserve the original sampler and its stronger row/type constraints.
        return NaturalRowDistractorSampler().sample(source, target, schema.fields,
            schema.target_fields, entity_fields=schema.entity_fields, count=len(source))[1:]

    def eligible(self, target, candidate, schema):
        return True
