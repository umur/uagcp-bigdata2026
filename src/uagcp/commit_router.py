"""
M03: CommitRouter — UAGCP Algorithm 1.
Routes candidate mutations to PREPARED_CERTAIN, PREPARED_UNCERTAIN, or ABORTED.
"""
from __future__ import annotations
import hashlib
import json
from src.uagcp.models import (
    CandidateMutation,
    CommitLane,
    CommitState,
    Policy,
    PreparedCommit,
)


def _idempotency_key(mutation: CandidateMutation, policy: Policy) -> str:
    payload = json.dumps(
        {
            "mutation_id": mutation.mutation_id,
            "s": mutation.s,
            "r": mutation.r,
            "o": mutation.o,
            "tau_l": policy.tau_l,
            "tau_h": policy.tau_h,
            "delta_w": policy.delta_w,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class CommitRouter:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def route_state(self, mutation: CandidateMutation) -> CommitState:
        p = self.policy
        if mutation.confidence >= p.tau_h and mutation.uncertainty_width <= p.delta_w:
            return CommitState.PREPARED_CERTAIN
        if mutation.confidence >= p.tau_l:
            return CommitState.PREPARED_UNCERTAIN
        return CommitState.ABORTED

    def route(self, mutation: CandidateMutation) -> PreparedCommit:
        state = self.route_state(mutation)
        if state == CommitState.ABORTED:
            raise ValueError(
                f"Mutation {mutation.mutation_id} routed to ABORTED — "
                "cannot produce a PreparedCommit"
            )
        lane = CommitLane(state.value)
        return PreparedCommit(
            mutation_id=mutation.mutation_id,
            lane=lane,
            policy_snapshot={
                "tau_l": self.policy.tau_l,
                "tau_h": self.policy.tau_h,
                "delta_w": self.policy.delta_w,
            },
            idempotency_key=_idempotency_key(mutation, self.policy),
            graph_delta={"add": [(mutation.s, mutation.r, mutation.o)]},
            provenance_delta={
                mutation.mutation_id: {
                    "model_version": mutation.provenance.model_version,
                    "prompt_hash": mutation.provenance.prompt_hash,
                    "source_id": mutation.provenance.source_id,
                    "evidence_refs": mutation.provenance.evidence_refs,
                }
            },
            outbox_delta={
                "event": "PREPARED",
                "mutation_id": mutation.mutation_id,
                "lane": lane.value,
            },
        )
