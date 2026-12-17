import json
from concurrent.futures import ThreadPoolExecutor

from reverseie.generation.llm_client import LLMClient


def test_role_specific_output_limits_are_selected_without_changing_prompts():
    client = LLMClient(
        {
            "model": "fixture",
            "max_output_tokens": 4096,
            "max_output_tokens_by_role": {
                "base_generation": 3584,
                "instruction_generation": 1536,
                "naturalness_judge": 2560,
                "other_judge": 3072,
            },
        }
    )
    client.set_trace_context(stage="GENERATION_CALL")
    assert client._configured_max_output_tokens("unchanged generation prompt") == 3584
    assert client._configured_max_output_tokens(
        "Write one natural information-extraction instruction from a frozen task contract."
    ) == 1536
    assert client._configured_max_output_tokens(
        "You are a strict natural-language quality reviewer for information-extraction training data."
    ) == 2560


def test_trace_context_is_thread_local_and_audit_records_real_role(tmp_path):
    client = LLMClient({"model": "fixture", "audit_dir": str(tmp_path)})

    def write(index: int):
        client.set_trace_context(f"trace-{index}", f"source-{index}", "JUDGE_CALL", ["S8_TASK"])
        client._audit(
            1,
            f"hash-{index}",
            1536,
            "{}",
            {
                "id": f"request-{index}",
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            },
            None,
            None,
            "Write one natural information-extraction instruction from a frozen task contract.",
            "unchanged user prompt",
            latency_ms=12.5,
            call_index=index,
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(write, range(1, 9)))

    records = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(records) == 8
    assert {row["source_id"] for row in records} == {f"source-{index}" for index in range(1, 9)}
    assert {row["call_role"] for row in records} == {"instruction_generation"}
    assert {row["latency_ms"] for row in records} == {12.5}
