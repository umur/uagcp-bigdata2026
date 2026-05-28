"""
Extended EvalHarness tests: oracle FCR, baseline arms (B1, B2), ablation
arms (ABL1, ABL2), fault modes (5x duplicate storm, partial write fail),
and run_labeled() integration.
"""
import pytest
from src.uagcp.models import Policy, Provenance, CandidateMutation
from src.uagcp.eval_harness import (
    EvalHarness, Scenario, FaultMode, TrafficRegime,
)
from src.uagcp.nell_loader import NellLoader
from pathlib import Path

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
BELIEFS_CSV    = Path("results/nell_beliefs.csv")
CANDIDATES_CSV = Path("results/nell_candidates.csv")


@pytest.fixture(scope="module")
def loader():
    return NellLoader(beliefs_csv=BELIEFS_CSV, candidates_csv=CANDIDATES_CSV)


@pytest.fixture
def harness():
    return EvalHarness(policy=POLICY, seed=1001)


def steady_scenario(arm: str, fault: FaultMode = FaultMode.NONE) -> Scenario:
    return Scenario(arm=arm, fault_mode=fault,
                    traffic_regime=TrafficRegime.STEADY, lateness_level="low")


# ---------------------------------------------------------------------------
# Oracle FalseCommitRate via run_labeled()
# ---------------------------------------------------------------------------

class TestOracleFCR:
    def test_b0_naive_commits_oracle_incorrect_fcr_is_one(self, harness, loader):
        labeled = loader.sample(n=100, seed=42, correct_fraction=0.0)
        result = harness.run_labeled(steady_scenario("B0_NAIVE"), labeled)
        assert result.false_commit_rate == pytest.approx(1.0)

    def test_uagcp_all_correct_high_conf_fcr_is_zero(self, harness):
        from src.uagcp.workload import WorkloadGenerator
        labeled = WorkloadGenerator(seed=42, n_mutations=50, correct_fraction=1.0).generate()
        # WorkloadGenerator correct=Beta(8,2) → mean ~0.8 → some above tau_h
        result = harness.run_labeled(steady_scenario("UAGCP"), labeled)
        # All committed are oracle_correct → FCR = 0
        assert result.false_commit_rate == 0.0

    def test_uagcp_fcr_lower_than_b0_on_mixed_batch(self, harness, loader):
        labeled = loader.sample(n=500, seed=42, correct_fraction=0.5)
        uagcp  = harness.run_labeled(steady_scenario("UAGCP"), labeled)
        b0     = harness.run_labeled(steady_scenario("B0_NAIVE"), labeled)
        assert uagcp.false_commit_rate < b0.false_commit_rate

    def test_run_labeled_fcr_in_unit_interval(self, harness, loader):
        labeled = loader.sample(n=200, seed=42, correct_fraction=0.7)
        result = harness.run_labeled(steady_scenario("UAGCP"), labeled)
        assert 0.0 <= result.false_commit_rate <= 1.0


# ---------------------------------------------------------------------------
# B1_THRESHOLD arm — hard cut at tau_h, no uncertain lane
# ---------------------------------------------------------------------------

class TestB1ThresholdArm:
    def test_b1_commits_high_confidence_mutations(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.95, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(steady_scenario("B1_THRESHOLD"), lms)
        assert result.committed_count == 5

    def test_b1_aborts_low_confidence_mutations(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.3, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=False,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(steady_scenario("B1_THRESHOLD"), lms)
        assert result.committed_count == 0
        assert result.aborted_count == 5

    def test_b1_has_no_deferred_mutations(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.6, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(steady_scenario("B1_THRESHOLD"), lms)
        assert result.deferred_count == 0


# ---------------------------------------------------------------------------
# ABL1_NO_IDEMPOTENCY — duplicates inflate the graph
# ---------------------------------------------------------------------------

class TestAbl1NoIdempotency:
    def test_abl1_duplicate_storm_inflates_committed_count(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.95, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(
            steady_scenario("ABL1_NO_IDEMPOTENCY", FaultMode.DUPLICATE_STORM), lms
        )
        # Without idempotency, 5 mutations x 2 duplicates → 10 commits
        assert result.committed_count == 10

    def test_uagcp_duplicate_storm_committed_count_equals_unique(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.95, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(
            steady_scenario("UAGCP", FaultMode.DUPLICATE_STORM), lms
        )
        assert result.committed_count == 5


# ---------------------------------------------------------------------------
# ABL2_NO_UNCERTAIN — mid-confidence mutations commit instead of defer
# ---------------------------------------------------------------------------

class TestAbl2NoUncertain:
    def test_abl2_has_no_deferred_mutations(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.6, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(steady_scenario("ABL2_NO_UNCERTAIN"), lms)
        assert result.deferred_count == 0

    def test_uagcp_defers_mid_confidence_mutations(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.6, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(steady_scenario("UAGCP"), lms)
        assert result.deferred_count == 5

    def test_abl2_fcr_higher_than_uagcp_on_incorrect_batch(self, harness, loader):
        labeled = loader.sample(n=500, seed=42, correct_fraction=0.3)
        uagcp = harness.run_labeled(steady_scenario("UAGCP"), labeled)
        abl2  = harness.run_labeled(steady_scenario("ABL2_NO_UNCERTAIN"), labeled)
        # ABL2 commits mid-conf oracle_incorrect → higher FCR
        assert abl2.false_commit_rate >= uagcp.false_commit_rate


# ---------------------------------------------------------------------------
# Fault modes: 5x duplicate storm and partial write fail
# ---------------------------------------------------------------------------

class TestFaultModes:
    def test_5x_duplicate_storm_uagcp_stays_idempotent(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.95, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(5)
        ]
        result = harness.run_labeled(
            steady_scenario("UAGCP", FaultMode.DUPLICATE_STORM_5X), lms
        )
        assert result.committed_count == 5
        assert result.replay_equivalence == 1.0

    def test_partial_write_fail_reduces_committed_count(self, harness):
        from src.uagcp.workload import LabeledMutation
        lms = [
            LabeledMutation(
                mutation=CandidateMutation(
                    mutation_id=f"m{i}", s=f"E{i}", r="rel", o=f"V{i}",
                    confidence=0.95, uncertainty_width=0.05,
                    provenance=Provenance(
                        source_id="t", model_version="v1",
                        prompt_hash=f"h{i}", evidence_refs=[],
                    ),
                ),
                oracle_correct=True,
            )
            for i in range(20)
        ]
        result_clean = harness.run_labeled(steady_scenario("UAGCP", FaultMode.NONE), lms)
        result_fail  = harness.run_labeled(
            steady_scenario("UAGCP", FaultMode.PARTIAL_WRITE_FAIL), lms
        )
        assert result_fail.committed_count < result_clean.committed_count
