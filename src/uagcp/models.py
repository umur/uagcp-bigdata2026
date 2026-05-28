"""
Data contracts for UAGCP (C1–C5 from interface_contracts.yaml).
All validation is enforced at construction time via __post_init__.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class CommitLane(str, Enum):
    PREPARED_CERTAIN = "PREPARED_CERTAIN"
    PREPARED_UNCERTAIN = "PREPARED_UNCERTAIN"


class CommitState(str, Enum):
    PROPOSED = "PROPOSED"
    PREPARED_CERTAIN = "PREPARED_CERTAIN"
    PREPARED_UNCERTAIN = "PREPARED_UNCERTAIN"
    COMMITTED = "COMMITTED"
    DEFERRED = "DEFERRED"
    ABORTED = "ABORTED"
    COMPENSATED = "COMPENSATED"


@dataclass
class Provenance:
    source_id: str
    model_version: str
    prompt_hash: str
    evidence_refs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must not be empty")
        if not self.prompt_hash:
            raise ValueError("prompt_hash must not be empty")


@dataclass
class EventEnvelope:
    """C1: ingest_adapter → llm_extractor"""
    event_id: str
    event_time: datetime
    source_id: str
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must not be empty")
        if self.event_time.tzinfo is None:
            raise ValueError("event_time must be timezone-aware")


@dataclass
class CandidateMutation:
    """C2: llm_extractor → commit_router"""
    mutation_id: str
    s: str
    r: str
    o: str
    confidence: float
    uncertainty_width: float
    provenance: Provenance

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")


@dataclass
class PreparedCommit:
    """C3: commit_router → atomic_persistence"""
    mutation_id: str
    lane: CommitLane
    policy_snapshot: dict[str, Any]
    idempotency_key: str
    graph_delta: dict[str, Any]
    provenance_delta: dict[str, Any]
    outbox_delta: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.lane, CommitLane):
            raise ValueError(f"lane must be a CommitLane, got {self.lane!r}")
        if not self.idempotency_key:
            raise ValueError("idempotency_key must not be empty")


@dataclass
class CommitLogEntry:
    """C4: atomic_persistence → replay_rebuilder.
    Required fields per contract. graph_delta and provenance_delta are carried
    for event-sourced replay — they are optional at the contract boundary but
    populated by AtomicPersistence.
    """
    log_offset: int
    mutation_id: str
    commit_state: CommitState
    system_time: datetime
    valid_time: datetime
    idempotency_key: str
    graph_delta: dict[str, Any] = field(default_factory=dict)
    provenance_delta: dict[str, Any] = field(default_factory=dict)
    outbox_delta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.log_offset < 1:
            raise ValueError(f"log_offset must be >= 1, got {self.log_offset}")


@dataclass
class CompensationEvent:
    """C5: temporal_compensator → atomic_persistence"""
    original_mutation_id: str
    compensation_id: str
    reason_code: str
    compensation_delta: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.original_mutation_id:
            raise ValueError("original_mutation_id must not be empty")
        if not self.compensation_id:
            raise ValueError("compensation_id must not be empty")


@dataclass
class Policy:
    """Routing thresholds for the commit router."""
    tau_l: float   # lower confidence threshold (below → ABORTED)
    tau_h: float   # upper confidence threshold (above → CERTAIN lane)
    delta_w: float  # maximum acceptable uncertainty width for CERTAIN lane

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_l <= 1.0) or not (0.0 <= self.tau_h <= 1.0):
            raise ValueError("thresholds must be in [0,1]")
        if self.tau_l >= self.tau_h:
            raise ValueError(f"tau_l ({self.tau_l}) must be < tau_h ({self.tau_h})")
