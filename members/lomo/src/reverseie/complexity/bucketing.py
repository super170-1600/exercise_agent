from __future__ import annotations

from dataclasses import replace

from reverseie.core import CanonicalSample


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def bucket_samples(samples: list[CanonicalSample], low_quantile: float = 0.33, high_quantile: float = 0.66) -> tuple[list[CanonicalSample], dict]:
    scores = [x.metadata["syntactic_complexity"]["score_mean"] for x in samples if x.task == "ondemand" and x.metadata.get("syntactic_complexity", {}).get("score_mean") is not None]
    q33, q66 = quantile(scores, low_quantile), quantile(scores, high_quantile)
    result = []
    for sample in samples:
        complexity = sample.metadata.get("syntactic_complexity")
        if not complexity:
            result.append(sample)
            continue
        score = complexity["score_mean"]
        level = "unavailable" if score is None else "low" if score <= q33 else "medium" if score <= q66 else "high"
        metadata = dict(sample.metadata)
        metadata["syntactic_complexity"] = {**complexity, "level": level}
        result.append(replace(sample, metadata=metadata))
    return result, {"q33": q33, "q66": q66, "low_quantile": low_quantile, "high_quantile": high_quantile}
