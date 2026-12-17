from .base import CompetitionPattern, pair_features


class EntityPattern(CompetitionPattern):
    competition_pattern = "entity"
    ranking_feature = "entity_similarity"

    def eligible(self, target, candidate, schema):
        return (self.different_entity(target, candidate, schema) and
                pair_features(target, candidate, schema)["entity_similarity"] >= schema.entity_min_similarity)
