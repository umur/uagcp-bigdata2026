"""
Tests for ContradictionPropagation metric.

A contradiction occurs when mutation (s, r, o_new) arrives and
(s, r, o_old) with o_old != o_new is already committed to the graph.

CP = contradictions_committed / contradictions_attempted
UAGCP must detect and abort contradictions → CP = 0.0
B0_NAIVE commits everything → CP > 0.0
"""
import pytest
from src.uagcp.models import Policy, Provenance, CandidateMutation
from src.uagcp.eval_harness import EvalHarness, Scenario, FaultMode, TrafficRegime
from src.uagcp.workload import LabeledMutation

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)


def _lm(mid: str, s: str, r: str, o: str, conf: float = 0.95) -> LabeledMutation:
    return LabeledMutation(
        mutation=CandidateMutation(
            mutation_id=mid, s=s, r=r, o=o,
            confidence=conf, uncertainty_width=0.05,
            provenance=Provenance(
                source_id="t", model_version="v1",
                prompt_hash=mid, evidence_refs=[],
            ),
        ),
        oracle_correct=True,
    )


def steady(arm: str) -> Scenario:
    return Scenario(arm=arm, fault_mode=FaultMode.NONE,
                    traffic_regime=TrafficRegime.STEADY, lateness_level="low")


class TestContradictionPropagation:
    def test_b0_naive_propagates_contradictions(self):
        """B0 commits (E0, rel, V1) then (E0, rel, V2) — CP > 0."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),   # committed first
            _lm("m1", "E0", "rel", "V2"),   # contradicts m0 — B0 commits it anyway
        ]
        result = harness.run_labeled(steady("B0_NAIVE"), lms)
        assert result.contradiction_propagation > 0.0

    def test_uagcp_aborts_contradictions(self):
        """UAGCP detects (E0, rel, V2) contradicts committed (E0, rel, V1) → aborts."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),
            _lm("m1", "E0", "rel", "V2"),
        ]
        result = harness.run_labeled(steady("UAGCP"), lms)
        assert result.contradiction_propagation == 0.0

    def test_cp_is_zero_when_no_contradictions(self):
        """No contradictions in stream → CP = 0 for all arms."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),
            _lm("m1", "E1", "rel", "V2"),  # different subject — not a contradiction
            _lm("m2", "E2", "rel", "V3"),
        ]
        for arm in ("UAGCP", "B0_NAIVE", "B1_THRESHOLD"):
            result = EvalHarness(policy=POLICY, seed=1001).run_labeled(steady(arm), lms)
            assert result.contradiction_propagation == 0.0, f"{arm} CP should be 0"

    def test_cp_in_unit_interval(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),
            _lm("m1", "E0", "rel", "V2"),
            _lm("m2", "E0", "rel", "V3"),
        ]
        result = harness.run_labeled(steady("B0_NAIVE"), lms)
        assert 0.0 <= result.contradiction_propagation <= 1.0

    def test_b0_cp_equals_one_when_all_are_contradictions(self):
        """Stream: commit V1, then two contradicting mutations — B0 commits both → CP = 1.0."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),
            _lm("m1", "E0", "rel", "V2"),
            _lm("m2", "E0", "rel", "V3"),
        ]
        result = harness.run_labeled(steady("B0_NAIVE"), lms)
        # m1 and m2 both contradict m0; B0 commits all 3; CP = 2/2 = 1.0
        assert result.contradiction_propagation == pytest.approx(1.0)

    def test_uagcp_cp_lower_than_b0_on_mixed_stream(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        lms = [
            _lm("m0", "E0", "rel", "V1"),
            _lm("m1", "E1", "rel", "W1"),
            _lm("m2", "E0", "rel", "V2"),  # contradicts m0
            _lm("m3", "E1", "rel", "W2"),  # contradicts m1
        ]
        uagcp = EvalHarness(policy=POLICY, seed=1001).run_labeled(steady("UAGCP"), lms)
        b0    = EvalHarness(policy=POLICY, seed=1001).run_labeled(steady("B0_NAIVE"), lms)
        assert uagcp.contradiction_propagation <= b0.contradiction_propagation
