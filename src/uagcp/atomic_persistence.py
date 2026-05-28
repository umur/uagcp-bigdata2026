"""
M04: AtomicPersistence — in-memory graph + provenance + outbox writer.
All three stores advance together or not at all (simulated atomicity).

Contradiction detection is part of this component: the committed graph index
(_committed_sro) tracks the materialized object for each (subject, relation)
pair. Callers query would_contradict() before committing to enforce the
UAGCP contradiction-abort policy. Variant workloads may instead check
would_contradict_at_valid_time() to allow time-versioned backfills.
"""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
from src.uagcp.models import CommitLogEntry, CommitState, PreparedCommit


class DuplicateKeyError(Exception):
    pass


class ContradictionError(Exception):
    pass


class AtomicPersistence:
    def __init__(self) -> None:
        self._graph: set[tuple[str, str, str]] = set()
        self._provenance: dict[str, dict[str, Any]] = {}
        self._outbox: list[dict[str, Any]] = []
        self._log: list[CommitLogEntry] = []
        self._dedup: dict[str, CommitLogEntry] = {}  # idempotency_key → entry
        self._deferred: list[PreparedCommit] = []
        # Committed graph index: (s, r) → committed o.  Used by would_contradict().
        self._committed_sro: dict[tuple[str, str], str] = {}
        # Valid-time aware committed index: (s, r, valid_time) → committed o.
        self._committed_sro_vt: dict[tuple[str, str, datetime], str] = {}

    # ------------------------------------------------------------------
    # Contradiction query (called by UAGCP protocol path before dispatch)
    # ------------------------------------------------------------------

    def would_contradict(self, s: str, r: str, o: str) -> bool:
        """Return True if (s, r) is already committed with a different object."""
        existing = self._committed_sro.get((s, r))
        return existing is not None and existing != o

    def would_contradict_at_valid_time(self, s: str, r: str, o: str, valid_time: datetime) -> bool:
        """
        Return True if (s, r) is already committed at the same valid_time with a different object.

        This supports variant arms that allow multiple (s,r)->o versions across valid_time while
        still rejecting conflicting writes at the same valid_time point.
        """
        existing = self._committed_sro_vt.get((s, r, valid_time))
        return existing is not None and existing != o

    # ------------------------------------------------------------------
    # Public write API
    # ------------------------------------------------------------------

    def commit(self, pc: PreparedCommit, valid_time: datetime) -> CommitLogEntry:
        if pc.idempotency_key in self._dedup:
            raise DuplicateKeyError(
                f"idempotency_key {pc.idempotency_key!r} already committed"
            )
        # Atomic: apply all three deltas, then append log entry
        for triple in pc.graph_delta.get("add", []):
            t = tuple(triple)
            self._graph.add(t)
            # Maintain the materialized committed index (last write wins in the materialized view).
            self._committed_sro[(t[0], t[1])] = t[2]
            self._committed_sro_vt[(t[0], t[1], valid_time)] = t[2]
        self._provenance.update(pc.provenance_delta)
        self._outbox.append(pc.outbox_delta)

        entry = CommitLogEntry(
            log_offset=len(self._log) + 1,
            mutation_id=pc.mutation_id,
            commit_state=CommitState.COMMITTED,
            system_time=datetime.now(tz=timezone.utc),
            valid_time=valid_time,
            idempotency_key=pc.idempotency_key,
            graph_delta=pc.graph_delta,
            provenance_delta=pc.provenance_delta,
            outbox_delta=pc.outbox_delta,
        )
        self._log.append(entry)
        self._dedup[pc.idempotency_key] = entry
        return entry

    def defer(self, pc: PreparedCommit) -> None:
        self._deferred.append(pc)

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def graph_triples(self) -> list[tuple[str, str, str]]:
        return list(self._graph)

    def provenance_for(self, mutation_id: str) -> dict[str, Any]:
        return self._provenance.get(mutation_id, {})

    def outbox_events(self) -> list[dict[str, Any]]:
        return list(self._outbox)

    def commit_log(self) -> list[CommitLogEntry]:
        return list(self._log)

    def get_by_idempotency_key(self, key: str) -> CommitLogEntry | None:
        return self._dedup.get(key)

    def deferred_queue(self) -> list[PreparedCommit]:
        return list(self._deferred)
