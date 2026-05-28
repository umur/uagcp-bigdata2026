"""
Tests for TemporalConsistency metric under LATE_ARRIVAL fault injection.

TemporalConsistency (TC) measures whether committed log entries preserve the
intended valid_time of the source event.

UAGCP passes valid_time through from the event source -> TC = 1.0.
B0_NAIVE always uses system_time as valid_time, discarding the source timestamp
-> TC < 1.0 when late events are present.
"""
from datetime import datetime, timedelta, timezone
import pytest
from src.uagcp.models import Policy, Provenance, CandidateMutation
from src.uagcp.eval_harness import EvalHarness, Scenario, FaultMode, TrafficRegime
from src.uagcp.workload import LabeledMutation

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
NOW    = datetime.now(tz=timezone.utc)
PAST   = NOW - timedelta(hours=1)


def _lm(mid: str, conf: float = 0.95, valid_time=None) -> LabeledMutation:
    return LabeledMutation(
        mutation=CandidateMutation(
            mutation_id=mid, s=f"E{mid}", r="rel", o=f"V{mid}",
            confidence=conf, uncertainty_width=0.05,
            provenance=Provenance(
                source_id="t", model_version="v1",
                prompt_hash=mid, evidence_refs=[],
            ),
        ),
        oracle_correct=True,
        valid_time=valid_time,
    )


def steady(arm: str, fault: FaultMode = FaultMode.NONE) -> Scenario:
    return Scenario(arm=arm, fault_mode=fault,
                    traffic_regime=TrafficRegime.STEADY, lateness_level="low")


class TestTemporalConsistency:
    def test_tc_is_one_when_no_late_events(self):
        """No late events -> TC = 1.0 for all arms."""
        lms = [_lm(f"m{i}") for i in range(10)]
        for arm in ("UAGCP", "B0_NAIVE"):
            result = EvalHarness(policy=POLICY, seed=1).run_labeled(steady(arm), lms)
            assert result.temporal_consistency == 1.0, f"{arm} TC should be 1.0"

    def test_uagcp_tc_is_one_under_late_arrival(self):
        """UAGCP preserves source valid_time for late events -> TC = 1.0."""
        lms = [_lm(f"m{i}", valid_time=PAST) for i in range(5)]
        result = EvalHarness(policy=POLICY, seed=1).run_labeled(
            steady("UAGCP", FaultMode.LATE_ARRIVAL), lms
        )
        assert result.temporal_consistency == pytest.approx(1.0)

    def test_b0_naive_tc_less_than_one_under_late_arrival(self):
        """B0_NAIVE overwrites valid_time with now() -> TC < 1.0 under late events."""
        lms = [_lm(f"m{i}", valid_time=PAST) for i in range(10)]
        result = EvalHarness(policy=POLICY, seed=1).run_labeled(
            steady("B0_NAIVE", FaultMode.LATE_ARRIVAL), lms
        )
        assert result.temporal_consistency < 1.0

    def test_uagcp_tc_higher_than_b0_under_late_arrival(self):
        lms = [_lm(f"m{i}", valid_time=PAST) for i in range(20)]
        uagcp = EvalHarness(policy=POLICY, seed=1).run_labeled(
            steady("UAGCP", FaultMode.LATE_ARRIVAL), lms
        )
        b0 = EvalHarness(policy=POLICY, seed=1).run_labeled(
            steady("B0_NAIVE", FaultMode.LATE_ARRIVAL), lms
        )
        assert uagcp.temporal_consistency > b0.temporal_consistency

    def test_late_arrival_fault_mode_injects_late_events(self):
        """LATE_ARRIVAL fault mode should tag 20% of mutations as late."""
        lms = [_lm(f"m{i}") for i in range(100)]
        harness = EvalHarness(policy=POLICY, seed=42)
        stream = harness._apply_fault_labeled(list(lms), FaultMode.LATE_ARRIVAL)
        late = [lm for lm in stream if lm.valid_time is not None]
        assert 10 <= len(late) <= 30  # ~20% ± 10%
