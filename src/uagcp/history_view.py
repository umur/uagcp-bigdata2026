"""
History view utilities for bi-temporal commit logs.

This module provides query-time materialization helpers that interpret the
append-only commit log as a set of time-stamped add/retract deltas.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from src.uagcp.models import CommitLogEntry


@dataclass(frozen=True)
class MaterializedFact:
    s: str
    r: str
    o: str
    valid_time: datetime


def single_value_object_at(
    log: Iterable[CommitLogEntry],
    s: str,
    r: str,
    query_valid_time: datetime,
) -> str | None:
    """
    Return the effective object for a single-valued (s,r)->o mapping at query_valid_time.

    Semantics:
      - An (s,r,o) added at valid_time t_add is eligible if t_add <= query_valid_time.
      - A triple is excluded if it was later retracted by a log entry with
        valid_time t_retract <= query_valid_time.
      - Among eligible, non-retracted triples, select the one with greatest t_add.
        (If multiple tie on t_add, the last encountered in log order wins.)
    """
    best: MaterializedFact | None = None
    retracted: set[tuple[str, str, str]] = set()

    for entry in log:
        vt = entry.valid_time
        if vt > query_valid_time:
            continue

        for t in entry.graph_delta.get("retract", []):
            triple = tuple(t)
            if len(triple) == 3:
                retracted.add(triple)  # type: ignore[arg-type]

        for t in entry.graph_delta.get("add", []):
            triple = tuple(t)
            if len(triple) != 3:
                continue
            ts, tr, to = triple  # type: ignore[misc]
            if ts != s or tr != r:
                continue
            if (ts, tr, to) in retracted:
                continue
            if best is None or vt > best.valid_time or vt == best.valid_time:
                best = MaterializedFact(s=ts, r=tr, o=to, valid_time=vt)

    return best.o if best is not None else None


def triple_active_at(
    log: Iterable[CommitLogEntry],
    triple: tuple[str, str, str],
    query_valid_time: datetime,
) -> bool:
    """
    Return True if `triple` is active at query_valid_time under add/retract semantics.
    """
    active = False
    for entry in log:
        if entry.valid_time > query_valid_time:
            continue
        for t in entry.graph_delta.get("add", []):
            if tuple(t) == triple:
                active = True
        for t in entry.graph_delta.get("retract", []):
            if tuple(t) == triple:
                active = False
    return active
