"""Single registry for executable Fusion modes and safe export group names."""
import re


LLM_MODES = (
    "recordwise_natural", "discourse_fusion", "controlled_sentence_fusion",
    "competition_sentence_fusion",
)
GROUP_MODES = {"baseline": None, "structured_code": None, "field": None,
               "llm": "recordwise_natural", **{mode: mode for mode in LLM_MODES}}


def validate_group(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("FUSION_EXPORT_GROUP_INVALID: unsafe mode slug")
    if name not in GROUP_MODES:
        raise ValueError("FUSION_EXPORT_GROUP_INVALID: unregistered mode")
    return name


def normalize_llm_mode(name):
    validate_group(name)
    mode = GROUP_MODES[name]
    if mode is None:
        raise ValueError("FUSION_RENDERING_MODE_INVALID")
    return mode


def group_filename(name):
    validate_group(name)
    return name + "_pairs.jsonl"
