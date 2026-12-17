"""Declarative registry of the public datasets to ingest.

Order matters: the first eight keys are the "core" set that must succeed; the
last four are allowed to fail independently without affecting the core.
"""

from __future__ import annotations

from .models import DatasetSpec

# key -> (uci_id, domain, name, recommended_sample_cap, adapter)
_REGISTRY: dict[str, DatasetSpec] = {
    "student_dropout": DatasetSpec(
        key="student_dropout",
        uci_id=697,
        domain="education",
        name="Predict Students' Dropout and Academic Success",
        recommended_sample_cap=200,
    ),
    "aaai_2014": DatasetSpec(
        key="aaai_2014",
        uci_id=307,
        domain="research",
        name="AAAI 2014 Accepted Papers",
        recommended_sample_cap=150,
        adapter="aaai_2014",
    ),
    "ai4i_maintenance": DatasetSpec(
        key="ai4i_maintenance",
        uci_id=601,
        domain="manufacturing",
        name="AI4I 2020 Predictive Maintenance Dataset",
        recommended_sample_cap=200,
    ),
    "beijing_air_quality": DatasetSpec(
        key="beijing_air_quality",
        uci_id=501,
        domain="environment",
        name="Beijing Multi-Site Air Quality Data",
        recommended_sample_cap=150,
        adapter="beijing_air_quality",
    ),
    "metro_traffic": DatasetSpec(
        key="metro_traffic",
        uci_id=492,
        domain="transportation",
        name="Metro Interstate Traffic Volume",
        recommended_sample_cap=150,
    ),
    "seoul_bike": DatasetSpec(
        key="seoul_bike",
        uci_id=560,
        domain="transportation",
        name="Seoul Bike Sharing Demand",
        recommended_sample_cap=150,
    ),
    "real_estate": DatasetSpec(
        key="real_estate",
        uci_id=477,
        domain="real_estate",
        name="Real Estate Valuation",
        recommended_sample_cap=150,
    ),
    "automobile": DatasetSpec(
        key="automobile",
        uci_id=10,
        domain="automotive",
        name="Automobile",
        recommended_sample_cap=150,
    ),
    "bank_marketing": DatasetSpec(
        key="bank_marketing",
        uci_id=222,
        domain="finance",
        name="Bank Marketing",
        recommended_sample_cap=200,
    ),
    "phishing": DatasetSpec(
        key="phishing",
        uci_id=327,
        domain="cybersecurity",
        name="Phishing Websites",
        recommended_sample_cap=200,
    ),
    "clickstream": DatasetSpec(
        key="clickstream",
        uci_id=553,
        domain="ecommerce",
        name="Clickstream Data for Online Shopping",
        recommended_sample_cap=150,
        adapter="clickstream",
    ),
    "power_plant": DatasetSpec(
        key="power_plant",
        uci_id=294,
        domain="energy",
        name="Combined Cycle Power Plant",
        recommended_sample_cap=150,
    ),
}

PUBLIC_TABLES: dict[str, DatasetSpec] = dict(_REGISTRY)


def iter_specs():
    """Registry entries in declared (core-first) order."""
    return list(_REGISTRY.values())


def get_spec(key: str) -> DatasetSpec:
    if key not in _REGISTRY:
        raise KeyError(f"unknown public table key {key!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[key]
