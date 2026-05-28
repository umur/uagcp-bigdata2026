"""
M06: TemporalCompensator — append-only late contradiction handler.
Implements Proposition 3 (Temporal Consistency under Compensation).

Compensation is non-destructive: the original committed triple stays in the
graph and the compensation delta is appended as a separate log entry tagged
COMPENSATED with its own valid_time and system_time.
"""
from __future__ import annotations
import uuid
from datetime import datetime, timezone
from src.uagcp.atomic_persistence import AtomicPersistence
from src.uagcp.models import CommitLogEntry, CommitState, CompensationEvent


class TemporalCompensator:
    def __init__(self, store: AtomicPersistence) -> None:
        self._store = store

    def compensate(
        self,
        original_mutation_id: str,
        reason_code: str,
        retract_triple: tuple[str, str, str],
        compensation_valid_time: datetime,
    ) -> CompensationEvent:
        # Validate that the original mutation exists in the log
        original_entry = next(
            (e for e in self._store.commit_log() if e.mutation_id == original_mutation_id),
            None,
        )
        if original_entry is None:
            raise ValueError(
                f"original_mutation_id {original_mutation_id!r} not found in commit log"
            )

        compensation_id = f"{original_mutation_id}-comp"
        ce = CompensationEvent(
            original_mutation_id=original_mutation_id,
            compensation_id=compensation_id,
            reason_code=reason_code,
            compensation_delta={"retract": [retract_triple]},
        )

        # Compensation is append-only and non-destructive (Proposition 3).
        # The original committed triple stays in the graph; historical queries
        # remain reconstructible. Downstream materialized views that care about
        # current-valid state consume the COMPENSATED log entries and mask the
        # retracted triple at query time.

        # Append a COMPENSATED log entry (original log entry is preserved —
        # the append-only log retains full audit history).
        comp_entry = CommitLogEntry(
            log_offset=len(self._store._log) + 1,
            mutation_id=compensation_id,
            commit_state=CommitState.COMPENSATED,
            system_time=datetime.now(tz=timezone.utc),
            valid_time=compensation_valid_time,
            idempotency_key=f"comp-{original_mutation_id}",
            graph_delta={"retract": [retract_triple]},
            provenance_delta={},
            outbox_delta={"event": "COMPENSATED", "original_mutation_id": original_mutation_id},
        )
        # Single-trust-boundary design: TemporalCompensator is part of the
        # write-path's authoritative perimeter (Section IV-G of the paper) and
        # is permitted direct append to AtomicPersistence's append-only log and
        # outbox. Calls to compensate() are externally invoked (operator trigger).
        self._store._log.append(comp_entry)
        self._store._outbox.append(comp_entry.outbox_delta)
        return ce
