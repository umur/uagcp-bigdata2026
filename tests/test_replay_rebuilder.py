"""
MS3: ReplayRebuilder tests.
Covers Proposition 2 (Replay Equivalence): rebuilding from the mutation log
must reproduce the same committed state. Also covers duplicate-storm scenarios.
"""
from datetime import datetime, timezone
import pytest
from src.uagcp.models import (
    CommitLane, CommitState, Policy, Provenance, CandidateMutation
)
from src.uagcp.commit_router import CommitRouter
from src.uagcp.atomic_persistence import AtomicPersistence, DuplicateKeyError
from src.uagcp.replay_rebuilder import ReplayRebuilder


POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
VT = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_mutation(mutation_id, s, r, o, confidence=0.9):
    return CandidateMutation(
        mutation_id=mutation_id, s=s, r=r, o=o,
        confidence=confidence, uncertainty_width=0.05,
        provenance=Provenance(
            source_id="src-a", model_version="gpt-4o",
            prompt_hash="abc123", evidence_refs=[],
        ),
    )


def build_store_with_two_commits():
    router = CommitRouter(POLICY)
    store = AtomicPersistence()
    store.commit(router.route(make_mutation("m1", "Alice", "worksAt", "Acme")), valid_time=VT)
    store.commit(router.route(make_mutation("m2", "Bob", "worksAt", "Acme")), valid_time=VT)
    return store


class TestReplayEquivalence:
    def test_replay_produces_same_triples(self):
        store = build_store_with_two_commits()
        rebuilt = ReplayRebuilder().rebuild(store.commit_log())
        assert set(rebuilt.graph_triples()) == set(store.graph_triples())

    def test_replay_equivalence_score_is_one(self):
        store = build_store_with_two_commits()
        rebuilt = ReplayRebuilder().rebuild(store.commit_log())
        score = ReplayRebuilder.equivalence_score(store, rebuilt)
        assert score == 1.0

    def test_empty_log_produces_empty_graph(self):
        rebuilt = ReplayRebuilder().rebuild([])
        assert rebuilt.graph_triples() == []

    def test_replay_preserves_provenance(self):
        store = build_store_with_two_commits()
        rebuilt = ReplayRebuilder().rebuild(store.commit_log())
        assert rebuilt.provenance_for("m1") == store.provenance_for("m1")

    def test_partial_log_produces_partial_graph(self):
        store = build_store_with_two_commits()
        log = store.commit_log()
        # Replay only the first entry
        rebuilt = ReplayRebuilder().rebuild(log[:1])
        assert ("Alice", "worksAt", "Acme") in rebuilt.graph_triples()
        assert ("Bob", "worksAt", "Acme") not in rebuilt.graph_triples()


class TestReplayWithDuplicates:
    def test_duplicate_delivery_does_not_change_graph(self):
        """
        F01/F02: duplicate storm — replaying the same mutation twice must not
        double-apply the graph delta.
        """
        router = CommitRouter(POLICY)
        store = AtomicPersistence()
        m = make_mutation("m1", "Alice", "worksAt", "Acme")
        pc = router.route(m)
        store.commit(pc, valid_time=VT)
        # Second delivery of the same mutation — router produces same idempotency_key
        try:
            store.commit(pc, valid_time=VT)
        except DuplicateKeyError:
            pass
        triples = store.graph_triples()
        assert triples.count(("Alice", "worksAt", "Acme")) == 1

    def test_replay_score_after_duplicate_storm_is_one(self):
        router = CommitRouter(POLICY)
        store = AtomicPersistence()
        m = make_mutation("m1", "Alice", "worksAt", "Acme")
        pc = router.route(m)
        store.commit(pc, valid_time=VT)
        try:
            store.commit(pc, valid_time=VT)
        except DuplicateKeyError:
            pass
        rebuilt = ReplayRebuilder().rebuild(store.commit_log())
        score = ReplayRebuilder.equivalence_score(store, rebuilt)
        assert score == 1.0
