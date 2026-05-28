"""
SQLitePersistence — minimal persistent backend for end-to-end commit benchmarks.

This is intentionally small-scope: it's not a production-grade triple store. The goal is
to provide a disk-backed commit target so the paper can report at least one persistent
backend operating point (latency/throughput) beyond the in-memory dict/set baseline.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.uagcp.atomic_persistence import DuplicateKeyError
from src.uagcp.models import CommitLogEntry, CommitState, PreparedCommit


class SQLitePersistence:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._ensure_schema()

    def close(self) -> None:
        self._conn.close()

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS commit_log (
              log_offset      INTEGER PRIMARY KEY AUTOINCREMENT,
              mutation_id     TEXT NOT NULL,
              commit_state    TEXT NOT NULL,
              system_time_iso TEXT NOT NULL,
              valid_time_iso  TEXT NOT NULL,
              idempotency_key TEXT NOT NULL UNIQUE,
              graph_delta_json TEXT NOT NULL,
              provenance_delta_json TEXT NOT NULL,
              outbox_delta_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS triples (
              s TEXT NOT NULL,
              r TEXT NOT NULL,
              o TEXT NOT NULL,
              valid_time_iso TEXT NOT NULL,
              system_time_iso TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_triples_sr ON triples(s, r);
            """
        )
        self._conn.commit()

    def commit(self, pc: PreparedCommit, valid_time: datetime) -> CommitLogEntry:
        system_time = datetime.now(tz=timezone.utc)
        try:
            with self._conn:
                for triple in pc.graph_delta.get("add", []):
                    s, r, o = triple
                    self._conn.execute(
                        "INSERT INTO triples(s,r,o,valid_time_iso,system_time_iso) VALUES (?,?,?,?,?)",
                        (s, r, o, valid_time.isoformat(), system_time.isoformat()),
                    )
                self._conn.execute(
                    """
                    INSERT INTO commit_log(
                      mutation_id, commit_state, system_time_iso, valid_time_iso, idempotency_key,
                      graph_delta_json, provenance_delta_json, outbox_delta_json
                    ) VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        pc.mutation_id,
                        CommitState.COMMITTED.value,
                        system_time.isoformat(),
                        valid_time.isoformat(),
                        pc.idempotency_key,
                        json.dumps(pc.graph_delta, sort_keys=True),
                        json.dumps(pc.provenance_delta, sort_keys=True),
                        json.dumps(pc.outbox_delta, sort_keys=True),
                    ),
                )
                log_offset = int(self._conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        except sqlite3.IntegrityError as e:
            # Unique constraint on idempotency_key
            raise DuplicateKeyError(str(e)) from e

        return CommitLogEntry(
            log_offset=log_offset,
            mutation_id=pc.mutation_id,
            commit_state=CommitState.COMMITTED,
            system_time=system_time,
            valid_time=valid_time,
            idempotency_key=pc.idempotency_key,
            graph_delta=pc.graph_delta,
            provenance_delta=pc.provenance_delta,
            outbox_delta=pc.outbox_delta,
        )

    def commit_log_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM commit_log").fetchone()[0])

    def commit_log(self) -> list[CommitLogEntry]:
        rows = self._conn.execute(
            """
            SELECT log_offset, mutation_id, commit_state, system_time_iso, valid_time_iso, idempotency_key,
                   graph_delta_json, provenance_delta_json, outbox_delta_json
            FROM commit_log
            ORDER BY log_offset
            """
        ).fetchall()
        out: list[CommitLogEntry] = []
        for (
            log_offset,
            mutation_id,
            commit_state,
            system_time_iso,
            valid_time_iso,
            idem_key,
            graph_delta_json,
            prov_json,
            outbox_json,
        ) in rows:
            out.append(
                CommitLogEntry(
                    log_offset=int(log_offset),
                    mutation_id=str(mutation_id),
                    commit_state=CommitState(str(commit_state)),
                    system_time=datetime.fromisoformat(system_time_iso),
                    valid_time=datetime.fromisoformat(valid_time_iso),
                    idempotency_key=str(idem_key),
                    graph_delta=json.loads(graph_delta_json),
                    provenance_delta=json.loads(prov_json),
                    outbox_delta=json.loads(outbox_json),
                )
            )
        return out

    def latest_object_for(self, s: str, r: str) -> str | None:
        row = self._conn.execute(
            "SELECT o FROM triples WHERE s=? AND r=? ORDER BY system_time_iso DESC LIMIT 1",
            (s, r),
        ).fetchone()
        return str(row[0]) if row else None

    def provenance_for(self, mutation_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT provenance_delta_json FROM commit_log WHERE mutation_id=? LIMIT 1",
            (mutation_id,),
        ).fetchone()
        return json.loads(row[0]) if row else {}

