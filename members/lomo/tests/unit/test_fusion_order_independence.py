"""Order is diagnostic; identity, evidence and factual fidelity remain gates."""
from copy import deepcopy
import pytest

from reverseie.augmentation.fusion import LLMFusion
from reverseie.core.contracts import FusionContext
from test_fusion_layer import FakeLLM, fixture


def setup_case(order, *, corrupt=None, mode="discourse_fusion"):
    pair, rows, _ = fixture()
    rows.append({"name": "Carol", "age": 33, "city": "Rome"})
    context = FusionContext({"r1": rows[0]}, rows[1:], ("name", "age", "city"),
                            "row_competition", {})
    # Choose supplied A,B,C; the LLM may choose a different narrative order.
    seed = next(s for s in range(3) if context.record_order(pair.task_view_id, s) == (0, 1, 2))
    spans = [f"{r['name']} is {r['age']} and lives in {r['city']}" for r in rows]
    if corrupt == "binding":
        spans[0] = "Alice is 32 and lives in Paris"
        spans[1] = "Bob is 31 and lives in Lyon"
    text = ", while ".join(spans[i] for i in order) + "."
    evidence = [[span] for span in spans]
    if corrupt == "span":
        evidence[0] = ["Alice is 31 and lives in Atlantis"]
    if corrupt == "relation":
        text += " They were shipped to Rome."
    if corrupt == "scattered_binding":
        # Token coverage alone cannot validate binding; factual review must run.
        text = text.replace("Alice is 31", "Alice is 32").replace("Bob is 32", "Bob is 31")
        evidence = [[r["name"], str(r["age"]), r["city"]] for r in rows]
    llm = FakeLLM()
    output = {"text": text, "record_evidence" if mode == "discourse_fusion" else "sentence_evidence": evidence}
    llm.responses[0] = output
    if mode == "controlled_sentence_fusion":
        llm.responses.insert(0, {"passages": [span + "." for span in spans]})
    if corrupt == "scattered_binding":
        llm.responses[1] = {"status": "FAIL", "issues": ["Entity-field-value binding swapped."]}
    strategy = LLMFusion(llm, random_seed=seed, rendering_mode=mode)
    if mode == "competition_sentence_fusion":
        class Renderer:
            def render(self, *args):
                return [span + "." for span in spans]
        strategy.base_renderer = Renderer()
    return pair, context, strategy, llm


@pytest.mark.parametrize("mode", ["discourse_fusion", "controlled_sentence_fusion", "competition_sentence_fusion"])
@pytest.mark.parametrize("order", [(1, 0, 2), (2, 1, 0), (0, 1, 2)])
def test_order_changes_warn_and_preserve_identity_and_gold(order, mode):
    pair, context, strategy, llm = setup_case(order, mode=mode)
    original = deepcopy(pair.to_dict())
    fused = strategy.fuse(pair, context)
    audit = fused.audit_metadata["fusion"]
    assert audit["warnings"] == ([] if order == (0, 1, 2) else ["FIRST_MENTION_ORDER_CHANGED"])
    assert audit["fact_review"]["status"] == "PASS"
    assert audit["record_order_audit"]["supplied_record_order"] == [0, 1, 2]
    assert pair.to_dict() == original
    assert fused.gold_answer == pair.gold_answer
    assert fused.gold_lineage == pair.gold_lineage
    assert any("Audit factual fidelity" in system for system, _ in llm.calls)


@pytest.mark.parametrize("corrupt,reason", [
    ("binding", "FIELD_EVIDENCE_MISSING"),
    ("span", "EVIDENCE_SPAN_INVALID"),
    ("relation", "UNSUPPORTED_RELATION"),
    ("scattered_binding", "FACT_REVIEW_FAILED"),
])
def test_changed_order_does_not_bypass_semantic_gates(corrupt, reason):
    pair, context, strategy, _ = setup_case((2, 1, 0), corrupt=corrupt)
    with pytest.raises(ValueError, match=reason) as failure:
        strategy.generate(pair, context)
    assert "FIRST_MENTION" not in str(failure.value)


def test_shared_introduction_is_a_warning_not_identity_inference():
    audit = LLMFusion._order_audit("Both have 6 units.", [{"quantity": 6}] * 2,
                                 [[("quantity", "quantity", "6")]] * 2,
                                 [["Both have 6 units."]] * 2, (0, 1))
    assert audit["record_order_audit"]["shared_first_evidence"]
    assert audit["warnings"] == ["FIRST_MENTION_ORDER_CHANGED"]
