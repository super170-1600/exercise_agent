"""Allowlisted final-task projection, deliberately bypassing provenance decoding."""
from collections.abc import Mapping
from copy import deepcopy

from reverseie.complexity.contracts import ObservableSample
from reverseie.core import TaskPair
from .reading import LoadedDataAsset


def observable_sample(value) -> ObservableSample:
    """Accept normalized external tasks, ReverseIE pairs/envelopes, or ODIE rows.

    Never call to_dict()/decode_asset(): both would visit invisible information.
    Dataset-specific ADELIE adapters only need to produce the normalized fields.
    """
    if isinstance(value, ObservableSample):
        result = value
    elif isinstance(value, LoadedDataAsset):
        return observable_sample(value.payload)
    elif isinstance(value, TaskPair):
        result = ObservableSample(value.canonical_text, value.instruction,
                                  deepcopy(value.gold_answer), value.domain, value.header_type)
    elif isinstance(value, Mapping):
        if "input" in value:
            keys = ("input", "instruction", "gold", "domain", "header_mode")
        elif "canonical_text" in value:
            keys = ("canonical_text", "instruction", "gold_answer", "domain", "header_type")
        else:
            keys = ("text", "instruction", "table", "domain", "category")
        try:
            result = ObservableSample(*(deepcopy(value[key]) for key in keys))
        except KeyError as exc:
            raise ValueError(f"OBSERVABLE_TASK_FIELD_MISSING:{exc.args[0]}") from exc
    else:
        raise ValueError("OBSERVABLE_TASK_REQUIRED")
    if (not isinstance(result.input, str) or not isinstance(result.instruction, str)
            or not isinstance(result.domain, str) or not result.domain
            or not isinstance(result.header_mode, str)):
        raise ValueError("OBSERVABLE_TASK_INVALID")
    headers = {"fixed": "fixed_header", "fixed_header": "fixed_header", "fixed header": "fixed_header",
               "open": "open_header", "open_header": "open_header", "open header": "open_header"}
    if result.header_mode not in headers:
        raise ValueError("OBSERVABLE_HEADER_MODE_INVALID")
    return ObservableSample(result.input, result.instruction, deepcopy(result.gold), result.domain,
                            headers[result.header_mode])
