"""
MS2: CommitRouter tests.
Covers deterministic lane routing per UAGCP Algorithm 1.
"""
from datetime import datetime, timezone
import pytest
from src.uagcp.models import CandidateMutation, CommitLane, CommitState, Policy, Provenance
from src.uagcp.commit_router import CommitRouter


def make_mutation(mutation_id="mut-001", confidence=0.9, uncertainty_width=0.05):
    return CandidateMutation(
        mutation_id=mutation_id,
        s="Alice", r="worksAt", o="Acme",
        confidence=confidence,
        uncertainty_width=uncertainty_width,
        provenance=Provenance(
            source_id="src-a",
            model_version="gpt-4o-2024-05",
            prompt_hash="abc123",
            evidence_refs=["evt-001"],
        ),
    )


POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)


class TestCommitRouterLanes:
    def test_high_confidence_low_width_routes_to_certain(self):
        router = CommitRouter(policy=POLICY)
        result = router.route(make_mutation(confidence=0.9, uncertainty_width=0.05))
        assert result.lane == CommitLane.PREPARED_CERTAIN

    def test_mid_confidence_routes_to_uncertain(self):
        router = CommitRouter(policy=POLICY)
        result = router.route(make_mutation(confidence=0.6, uncertainty_width=0.05))
        assert result.lane == CommitLane.PREPARED_UNCERTAIN

    def test_low_confidence_routes_to_aborted(self):
        router = CommitRouter(policy=POLICY)
        state = router.route_state(make_mutation(confidence=0.2, uncertainty_width=0.05))
        assert state == CommitState.ABORTED

    def test_high_confidence_but_wide_uncertainty_routes_to_uncertain(self):
        # confidence >= tau_h but uncertainty_width > delta_w → uncertain lane
        router = CommitRouter(policy=POLICY)
        result = router.route(make_mutation(confidence=0.9, uncertainty_width=0.5))
        assert result.lane == CommitLane.PREPARED_UNCERTAIN

    def test_exact_tau_h_boundary_routes_to_certain(self):
        router = CommitRouter(policy=POLICY)
        result = router.route(make_mutation(confidence=0.8, uncertainty_width=0.1))
        assert result.lane == CommitLane.PREPARED_CERTAIN

    def test_exact_tau_l_boundary_routes_to_uncertain(self):
        router = CommitRouter(policy=POLICY)
        result = router.route(make_mutation(confidence=0.4, uncertainty_width=0.05))
        assert result.lane == CommitLane.PREPARED_UNCERTAIN


class TestCommitRouterIdempotency:
    def test_same_mutation_produces_same_idempotency_key(self):
        router = CommitRouter(policy=POLICY)
        m = make_mutation()
        pc1 = router.route(m)
        pc2 = router.route(m)
        assert pc1.idempotency_key == pc2.idempotency_key

    def test_different_mutations_produce_different_keys(self):
        router = CommitRouter(policy=POLICY)
        pc1 = router.route(make_mutation(mutation_id="mut-001"))
        pc2 = router.route(make_mutation(mutation_id="mut-002"))
        assert pc1.idempotency_key != pc2.idempotency_key

    def test_policy_snapshot_captured_in_prepared_commit(self):
        router = CommitRouter(policy=POLICY)
        pc = router.route(make_mutation())
        assert pc.policy_snapshot["tau_h"] == POLICY.tau_h
        assert pc.policy_snapshot["tau_l"] == POLICY.tau_l

    def test_graph_delta_contains_fact_triple(self):
        router = CommitRouter(policy=POLICY)
        m = make_mutation()
        pc = router.route(m)
        assert ("Alice", "worksAt", "Acme") in pc.graph_delta["add"]

    def test_provenance_delta_includes_model_version(self):
        router = CommitRouter(policy=POLICY)
        pc = router.route(make_mutation())
        assert "model_version" in pc.provenance_delta["mut-001"]
