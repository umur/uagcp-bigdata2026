"""
MS1: Contract validation tests (C1–C5).
Each test verifies the invariants stated in interface_contracts.yaml.
Run: pytest tests/test_models.py -v
"""
import uuid
from datetime import datetime, timezone
import pytest
from src.uagcp.models import (
    EventEnvelope,
    CandidateMutation,
    PreparedCommit,
    CommitLogEntry,
    CompensationEvent,
    CommitLane,
    CommitState,
    Provenance,
    Policy,
)


# ---------------------------------------------------------------------------
# C1 EventEnvelope
# ---------------------------------------------------------------------------

class TestEventEnvelope:
    def test_valid_envelope_accepted(self):
        evt = EventEnvelope(
            event_id="evt-001",
            event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            source_id="src-a",
            payload={"text": "Alice joined Acme"},
        )
        assert evt.event_id == "evt-001"
        assert evt.event_time.tzinfo is not None

    def test_missing_event_id_raises(self):
        with pytest.raises((TypeError, ValueError)):
            EventEnvelope(
                event_id="",
                event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                source_id="src-a",
                payload={},
            )

    def test_naive_datetime_raises(self):
        with pytest.raises(ValueError):
            EventEnvelope(
                event_id="evt-002",
                event_time=datetime(2026, 1, 1),  # no tzinfo
                source_id="src-a",
                payload={},
            )


# ---------------------------------------------------------------------------
# C2 CandidateMutation
# ---------------------------------------------------------------------------

class TestCandidateMutation:
    def _provenance(self):
        return Provenance(
            source_id="src-a",
            model_version="gpt-4o-2024-05",
            prompt_hash="abc123",
            evidence_refs=["evt-001"],
        )

    def test_valid_mutation_accepted(self):
        m = CandidateMutation(
            mutation_id="mut-001",
            s="Alice",
            r="worksAt",
            o="Acme",
            confidence=0.9,
            uncertainty_width=0.05,
            provenance=self._provenance(),
        )
        assert 0.0 <= m.confidence <= 1.0

    def test_confidence_above_one_raises(self):
        with pytest.raises(ValueError):
            CandidateMutation(
                mutation_id="mut-002",
                s="Alice", r="worksAt", o="Acme",
                confidence=1.1,
                uncertainty_width=0.05,
                provenance=self._provenance(),
            )

    def test_confidence_below_zero_raises(self):
        with pytest.raises(ValueError):
            CandidateMutation(
                mutation_id="mut-003",
                s="Alice", r="worksAt", o="Acme",
                confidence=-0.1,
                uncertainty_width=0.05,
                provenance=self._provenance(),
            )

    def test_provenance_requires_model_version(self):
        with pytest.raises((TypeError, ValueError)):
            Provenance(
                source_id="src-a",
                model_version="",
                prompt_hash="abc123",
                evidence_refs=[],
            )

    def test_provenance_requires_prompt_hash(self):
        with pytest.raises((TypeError, ValueError)):
            Provenance(
                source_id="src-a",
                model_version="gpt-4o",
                prompt_hash="",
                evidence_refs=[],
            )


# ---------------------------------------------------------------------------
# C3 PreparedCommit
# ---------------------------------------------------------------------------

class TestPreparedCommit:
    def test_valid_prepared_commit(self):
        pc = PreparedCommit(
            mutation_id="mut-001",
            lane=CommitLane.PREPARED_CERTAIN,
            policy_snapshot={"tau_l": 0.4, "tau_h": 0.8, "delta_w": 0.2},
            idempotency_key="idem-001",
            graph_delta={"add": [("Alice", "worksAt", "Acme")]},
            provenance_delta={"mut-001": {"model_version": "gpt-4o"}},
            outbox_delta={"event": "COMMITTED", "mutation_id": "mut-001"},
        )
        assert pc.lane in (CommitLane.PREPARED_CERTAIN, CommitLane.PREPARED_UNCERTAIN)

    def test_invalid_lane_raises(self):
        with pytest.raises((ValueError, TypeError)):
            PreparedCommit(
                mutation_id="mut-001",
                lane="COMMITTED",  # wrong — only PREPARED_* lanes allowed here
                policy_snapshot={},
                idempotency_key="idem-001",
                graph_delta={},
                provenance_delta={},
                outbox_delta={},
            )

    def test_idempotency_key_must_be_nonempty(self):
        with pytest.raises(ValueError):
            PreparedCommit(
                mutation_id="mut-001",
                lane=CommitLane.PREPARED_CERTAIN,
                policy_snapshot={},
                idempotency_key="",
                graph_delta={},
                provenance_delta={},
                outbox_delta={},
            )


# ---------------------------------------------------------------------------
# C4 CommitLogEntry
# ---------------------------------------------------------------------------

class TestCommitLogEntry:
    def test_valid_log_entry(self):
        entry = CommitLogEntry(
            log_offset=1,
            mutation_id="mut-001",
            commit_state=CommitState.COMMITTED,
            system_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            idempotency_key="idem-001",
        )
        assert entry.log_offset == 1
        assert entry.commit_state == CommitState.COMMITTED

    def test_log_offset_must_be_positive(self):
        with pytest.raises(ValueError):
            CommitLogEntry(
                log_offset=0,
                mutation_id="mut-001",
                commit_state=CommitState.COMMITTED,
                system_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                idempotency_key="idem-001",
            )


# ---------------------------------------------------------------------------
# C5 CompensationEvent
# ---------------------------------------------------------------------------

class TestCompensationEvent:
    def test_valid_compensation(self):
        ce = CompensationEvent(
            original_mutation_id="mut-001",
            compensation_id="comp-001",
            reason_code="CONTRADICTION",
            compensation_delta={"retract": [("Alice", "worksAt", "Acme")]},
        )
        assert ce.original_mutation_id == "mut-001"

    def test_empty_original_mutation_id_raises(self):
        with pytest.raises(ValueError):
            CompensationEvent(
                original_mutation_id="",
                compensation_id="comp-001",
                reason_code="CONTRADICTION",
                compensation_delta={},
            )

    def test_empty_compensation_id_raises(self):
        with pytest.raises(ValueError):
            CompensationEvent(
                original_mutation_id="mut-001",
                compensation_id="",
                reason_code="CONTRADICTION",
                compensation_delta={},
            )


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

class TestPolicy:
    def test_valid_policy(self):
        p = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
        assert p.tau_l < p.tau_h

    def test_tau_l_must_be_less_than_tau_h(self):
        with pytest.raises(ValueError):
            Policy(tau_l=0.9, tau_h=0.4, delta_w=0.2)

    def test_thresholds_must_be_in_unit_interval(self):
        with pytest.raises(ValueError):
            Policy(tau_l=-0.1, tau_h=0.8, delta_w=0.2)
