"""
MS4: TemporalCompensator tests.
Covers Proposition 3 (Temporal Consistency under Compensation):
late contradictions must produce append-only compensation deltas without
destructive graph rewrites, and bi-temporal ordering must be preserved.
"""
from datetime import datetime, timezone
import pytest
from src.uagcp.models import (
    CommitLane, CommitState, Policy, Provenance, CandidateMutation,
    CompensationEvent,
)
from src.uagcp.commit_router import CommitRouter
from src.uagcp.atomic_persistence import AtomicPersistence
from src.uagcp.temporal_compensator import TemporalCompensator


POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
VT = datetime(2026, 1, 1, tzinfo=timezone.utc)
VT_LATE = datetime(2026, 1, 2, tzinfo=timezone.utc)


def make_mutation(mutation_id, s, r, o, confidence=0.9):
    return CandidateMutation(
        mutation_id=mutation_id, s=s, r=r, o=o,
        confidence=confidence, uncertainty_width=0.05,
        provenance=Provenance(
            source_id="src-a", model_version="gpt-4o",
            prompt_hash="abc123", evidence_refs=[],
        ),
    )


def committed_store():
    router = CommitRouter(POLICY)
    store = AtomicPersistence()
    store.commit(
        router.route(make_mutation("m1", "Alice", "worksAt", "Acme")),
        valid_time=VT,
    )
    return store


class TestCompensation:
    def test_compensation_appends_retract_delta(self):
        store = committed_store()
        comp = TemporalCompensator(store)
        ce = comp.compensate(
            original_mutation_id="m1",
            reason_code="CONTRADICTION",
            retract_triple=("Alice", "worksAt", "Acme"),
            compensation_valid_time=VT_LATE,
        )
        assert ce.original_mutation_id == "m1"
        assert ce.reason_code == "CONTRADICTION"
        assert ("Alice", "worksAt", "Acme") in ce.compensation_delta["retract"]

    def test_original_triple_still_in_graph_after_compensation(self):
        """Compensation is non-destructive — original fact stays in graph."""
        store = committed_store()
        comp = TemporalCompensator(store)
        comp.compensate(
            original_mutation_id="m1",
            reason_code="CONTRADICTION",
            retract_triple=("Alice", "worksAt", "Acme"),
            compensation_valid_time=VT_LATE,
        )
        assert ("Alice", "worksAt", "Acme") in store.graph_triples()

    def test_compensation_log_entry_has_compensated_state(self):
        store = committed_store()
        comp = TemporalCompensator(store)
        comp.compensate(
            original_mutation_id="m1",
            reason_code="CONTRADICTION",
            retract_triple=("Alice", "worksAt", "Acme"),
            compensation_valid_time=VT_LATE,
        )
        states = {e.mutation_id: e.commit_state for e in store.commit_log()}
        assert states.get("m1-comp") == CommitState.COMPENSATED

    def test_compensation_preserves_bitemporal_ordering(self):
        """Compensation system_time must be after the original commit system_time."""
        store = committed_store()
        original_entry = store.commit_log()[0]
        comp = TemporalCompensator(store)
        comp.compensate(
            original_mutation_id="m1",
            reason_code="CONTRADICTION",
            retract_triple=("Alice", "worksAt", "Acme"),
            compensation_valid_time=VT_LATE,
        )
        comp_entry = next(e for e in store.commit_log() if e.mutation_id == "m1-comp")
        assert comp_entry.system_time >= original_entry.system_time
        assert comp_entry.valid_time == VT_LATE

    def test_compensating_unknown_mutation_raises(self):
        store = committed_store()
        comp = TemporalCompensator(store)
        with pytest.raises(ValueError, match="not found"):
            comp.compensate(
                original_mutation_id="nonexistent",
                reason_code="CONTRADICTION",
                retract_triple=("X", "y", "Z"),
                compensation_valid_time=VT_LATE,
            )

    def test_compensation_log_offset_strictly_greater(self):
        store = committed_store()
        original_offset = store.commit_log()[0].log_offset
        comp = TemporalCompensator(store)
        comp.compensate(
            original_mutation_id="m1",
            reason_code="CONTRADICTION",
            retract_triple=("Alice", "worksAt", "Acme"),
            compensation_valid_time=VT_LATE,
        )
        comp_entry = next(e for e in store.commit_log() if e.mutation_id == "m1-comp")
        assert comp_entry.log_offset > original_offset
