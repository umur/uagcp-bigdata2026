"""
MS5: EvalHarness tests.
Covers end-to-end scenario execution: clean baseline (F00), duplicate storm
(F01), crash-restart (F03), and metric collection per the frozen run matrix.
"""
from datetime import datetime, timezone
import pytest
from src.uagcp.models import Policy, Provenance, CandidateMutation
from src.uagcp.eval_harness import (
    EvalHarness,
    Scenario,
    FaultMode,
    TrafficRegime,
    RunResult,
)


POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)


def make_mutations(n: int, confidence: float = 0.9) -> list[CandidateMutation]:
    return [
        CandidateMutation(
            mutation_id=f"m{i}",
            s=f"E{i}", r="relatedTo", o=f"E{i+1}",
            confidence=confidence,
            uncertainty_width=0.05,
            provenance=Provenance(
                source_id="src-test",
                model_version="gpt-4o",
                prompt_hash=f"hash{i}",
                evidence_refs=[],
            ),
        )
        for i in range(n)
    ]


class TestCleanBaseline:
    def test_clean_run_returns_run_result(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(
            arm="UAGCP",
            fault_mode=FaultMode.NONE,
            traffic_regime=TrafficRegime.STEADY,
            lateness_level="low",
        )
        mutations = make_mutations(10)
        result = harness.run(scenario, mutations)
        assert isinstance(result, RunResult)

    def test_clean_run_emits_throughput(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        result = harness.run(scenario, make_mutations(10))
        assert result.throughput_eps > 0

    def test_clean_run_false_commit_rate_between_zero_and_one(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        result = harness.run(scenario, make_mutations(10))
        assert 0.0 <= result.false_commit_rate <= 1.0

    def test_clean_run_replay_equivalence_is_one(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        result = harness.run(scenario, make_mutations(10))
        assert result.replay_equivalence == 1.0

    def test_all_t1_t5_metrics_present(self):
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        result = harness.run(scenario, make_mutations(10))
        assert result.latency_p50_ms >= 0
        assert result.latency_p95_ms >= result.latency_p50_ms
        assert result.latency_p99_ms >= result.latency_p95_ms
        assert 0.0 <= result.contradiction_propagation <= 1.0
        assert 0.0 <= result.temporal_consistency <= 1.0
        assert result.token_cost_per_event >= 0


class TestDuplicateStorm:
    def test_duplicate_storm_replay_equivalence_is_one(self):
        """F01: 2x replay burst — replay equivalence must stay at 1.0."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.DUPLICATE_STORM,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        result = harness.run(scenario, make_mutations(10))
        assert result.replay_equivalence == 1.0

    def test_duplicate_storm_graph_size_matches_unique_mutations(self):
        """Duplicates must not inflate the graph."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.DUPLICATE_STORM,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        mutations = make_mutations(5, confidence=0.9)
        result = harness.run(scenario, mutations)
        assert result.committed_count == 5


class TestNaiveBaseline:
    def test_naive_arm_commits_all_regardless_of_confidence(self):
        """B0 (naive) always commits — no uncertainty routing."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="B0_NAIVE", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        low_conf_mutations = make_mutations(5, confidence=0.1)
        result = harness.run(scenario, low_conf_mutations)
        assert result.committed_count == 5

    def test_uagcp_aborts_low_confidence_mutations(self):
        """UAGCP with low-confidence input must abort, not commit."""
        harness = EvalHarness(policy=POLICY, seed=1001)
        scenario = Scenario(arm="UAGCP", fault_mode=FaultMode.NONE,
                            traffic_regime=TrafficRegime.STEADY, lateness_level="low")
        low_conf_mutations = make_mutations(5, confidence=0.1)
        result = harness.run(scenario, low_conf_mutations)
        assert result.committed_count == 0
        assert result.aborted_count == 5
