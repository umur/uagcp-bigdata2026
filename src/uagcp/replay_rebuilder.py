"""
M05: ReplayRebuilder — reconstructs graph state from the append-only commit log.
Implements Proposition 2 (Replay Equivalence).

Each CommitLogEntry carries the original graph_delta and provenance_delta,
making the log self-contained for deterministic replay without access to the
original store.
"""
from __future__ import annotations
from src.uagcp.atomic_persistence import AtomicPersistence
from src.uagcp.models import CommitLogEntry, CommitState


class ReplayRebuilder:
    def rebuild(self, log: list[CommitLogEntry]) -> AtomicPersistence:
        """
        Replays committed entries in log-offset order.
        Returns a fresh AtomicPersistence whose graph and provenance match the
        original store, verified by equivalence_score.
        """
        rebuilt = AtomicPersistence()
        for entry in sorted(log, key=lambda e: e.log_offset):
            if entry.commit_state != CommitState.COMMITTED:
                continue
            for triple in entry.graph_delta.get("add", []):
                rebuilt._graph.add(tuple(triple))
            rebuilt._provenance.update(entry.provenance_delta)
            if entry.outbox_delta:
                rebuilt._outbox.append(entry.outbox_delta)
            rebuilt._log.append(entry)
            rebuilt._dedup[entry.idempotency_key] = entry
        return rebuilt

    @staticmethod
    def equivalence_score(original: AtomicPersistence,
                          rebuilt: AtomicPersistence) -> float:
        """
        Jaccard similarity: |C ∩ Ĉ| / |C ∪ Ĉ|  (Proposition 2 metric).
        Returns 1.0 when both stores contain identical committed triples.
        """
        c = set(original.graph_triples())
        c_hat = set(rebuilt.graph_triples())
        union = c | c_hat
        if not union:
            return 1.0
        return len(c & c_hat) / len(union)
