"""
MS2: AtomicPersistence tests.
Covers atomic bundle commit, idempotent dedup, bi-temporal timestamps,
and append-only commit log invariants.
"""
from datetime import datetime, timezone
import pytest
from src.uagcp.models import CommitLane, CommitState, PreparedCommit
from src.uagcp.atomic_persistence import AtomicPersistence, DuplicateKeyError


def make_prepared_commit(mutation_id="mut-001", idempotency_key="idem-001",
                          lane=CommitLane.PREPARED_CERTAIN):
    return PreparedCommit(
        mutation_id=mutation_id,
        lane=lane,
        policy_snapshot={"tau_l": 0.4, "tau_h": 0.8, "delta_w": 0.2},
        idempotency_key=idempotency_key,
        graph_delta={"add": [("Alice", "worksAt", "Acme")]},
        provenance_delta={"mut-001": {"model_version": "gpt-4o"}},
        outbox_delta={"event": "PREPARED", "mutation_id": mutation_id},
    )


class TestAtomicPersistenceCommit:
    def test_commit_returns_log_entry(self):
        store = AtomicPersistence()
        entry = store.commit(make_prepared_commit(), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert entry.commit_state == CommitState.COMMITTED
        assert entry.log_offset == 1

    def test_commit_assigns_system_time(self):
        store = AtomicPersistence()
        entry = store.commit(make_prepared_commit(), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert entry.system_time.tzinfo is not None

    def test_commit_stores_valid_time(self):
        store = AtomicPersistence()
        vt = datetime(2025, 6, 15, tzinfo=timezone.utc)
        entry = store.commit(make_prepared_commit(), valid_time=vt)
        assert entry.valid_time == vt

    def test_log_offsets_strictly_increasing(self):
        store = AtomicPersistence()
        e1 = store.commit(make_prepared_commit("mut-001", "idem-001"), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        e2 = store.commit(make_prepared_commit("mut-002", "idem-002"), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert e2.log_offset > e1.log_offset

    def test_graph_delta_applied_to_store(self):
        store = AtomicPersistence()
        store.commit(make_prepared_commit(), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert ("Alice", "worksAt", "Acme") in store.graph_triples()

    def test_provenance_delta_stored(self):
        store = AtomicPersistence()
        store.commit(make_prepared_commit(), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        prov = store.provenance_for("mut-001")
        assert prov["model_version"] == "gpt-4o"

    def test_outbox_event_stored(self):
        store = AtomicPersistence()
        store.commit(make_prepared_commit(), valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        events = store.outbox_events()
        assert any(e["mutation_id"] == "mut-001" for e in events)


class TestAtomicPersistenceDedup:
    def test_duplicate_key_raises(self):
        store = AtomicPersistence()
        pc = make_prepared_commit()
        store.commit(pc, valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        with pytest.raises(DuplicateKeyError):
            store.commit(pc, valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))

    def test_duplicate_key_returns_original_entry(self):
        store = AtomicPersistence()
        pc = make_prepared_commit()
        original = store.commit(pc, valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        recovered = store.get_by_idempotency_key(pc.idempotency_key)
        assert recovered.log_offset == original.log_offset
        assert recovered.commit_state == CommitState.COMMITTED

    def test_graph_not_modified_on_duplicate_attempt(self):
        store = AtomicPersistence()
        pc = make_prepared_commit()
        store.commit(pc, valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        triples_before = set(store.graph_triples())
        try:
            store.commit(pc, valid_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
        except DuplicateKeyError:
            pass
        assert set(store.graph_triples()) == triples_before


class TestAtomicPersistenceDeferred:
    def test_deferred_mutation_not_in_graph(self):
        store = AtomicPersistence()
        pc = make_prepared_commit(lane=CommitLane.PREPARED_UNCERTAIN)
        store.defer(pc)
        assert ("Alice", "worksAt", "Acme") not in store.graph_triples()

    def test_deferred_mutation_appears_in_deferred_queue(self):
        store = AtomicPersistence()
        pc = make_prepared_commit(lane=CommitLane.PREPARED_UNCERTAIN)
        store.defer(pc)
        assert any(d.mutation_id == "mut-001" for d in store.deferred_queue())
