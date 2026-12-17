from copy import deepcopy

from reverseie.augmentation.competition_generation.context_selection import (
    minimal_unique_selector_size, select_context_pair,
)


def rows():
    return [
        {"invoice": "A", "stock": "X", "customer": "C1", "price": 10},
        {"invoice": "A", "stock": "Y", "customer": "C1", "price": 11},
        {"invoice": "B", "stock": "X", "customer": "C2", "price": 12},
        {"invoice": "B", "stock": "Z", "customer": "C1", "price": 13},
    ]


def test_cross_selector_pair_is_jointly_preferred_and_source_backed():
    source = rows()
    before = deepcopy(source)
    result = select_context_pair(
        source[0], source[1:], source, ("invoice", "stock"), count=2,
        requested_profile="cross_selector_overlap", random_seed=17,
        stable_id="pair", overlap_fields=tuple(source[0]),
    )
    assert result.context_records == [source[1], source[2]] or result.context_records == [source[2], source[1]]
    assert all(row in source[1:] for row in result.context_records)
    assert source[0] not in result.context_records and source == before
    metadata = result.metadata
    assert metadata["actual_profile"] == "cross_selector_overlap"
    assert metadata["selector_collision_fields"] == ["invoice", "stock"]
    assert metadata["selector_coverage"] == 2
    assert metadata["minimal_unique_selector_size"] == 2
    assert metadata["context_pair_patterns"] in [
        [{"invoice": True, "stock": False}, {"invoice": False, "stock": True}],
        [{"invoice": False, "stock": True}, {"invoice": True, "stock": False}],
    ]
    assert result == select_context_pair(
        source[0], source[1:], source, ("invoice", "stock"), count=2,
        requested_profile="cross_selector_overlap", random_seed=17,
        stable_id="pair", overlap_fields=tuple(source[0]),
    )


def test_minimal_selector_and_profile_fallbacks():
    source = rows()
    assert minimal_unique_selector_size(source[0], [source[1], source[2]],
                                        ("invoice", "stock")) == 2
    partial_source = [source[0], source[1], source[3]]
    partial = select_context_pair(
        source[0], partial_source[1:], partial_source, ("invoice", "stock"), count=2,
        requested_profile="cross_selector_overlap", overlap_fields=tuple(source[0]))
    assert partial.metadata["actual_profile"] == "partial_overlap"
    assert partial.metadata["fallback_reason"] == "cross_selector_overlap_unavailable_used_partial_overlap"
    random_source = [source[0],
                     {"invoice": "B", "stock": "Y", "customer": "C2", "price": 20},
                     {"invoice": "C", "stock": "Z", "customer": "C3", "price": 30}]
    random_result = select_context_pair(
        random_source[0], random_source[1:], random_source, ("invoice", "stock"), count=2,
        requested_profile="cross_selector_overlap", overlap_fields=tuple(random_source[0]),
        excluded_fields=("price",))
    assert random_result.metadata["actual_profile"] == "random"
    assert random_result.metadata["fallback_reason"] == "cross_selector_overlap_unavailable_used_random"


def test_preferred_and_excluded_fields_control_generic_overlap_metadata():
    source = rows()
    result = select_context_pair(
        source[0], source[1:], source, ("invoice", "stock"), count=2,
        requested_profile="partial_overlap", overlap_fields=("customer", "price"),
        excluded_fields=("price",))
    assert all("price" not in fields for fields in result.metadata["target_context_shared_fields"])
