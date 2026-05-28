"""
EvalHarness — scenario runner for the frozen run matrix.
Drives UAGCP and baseline arms through fault/seed/traffic combinations
and emits T1–T5 metrics per the frozen reporting template.

Arms supported:
  UAGCP               — two-lane routing with idempotency and deferral
  UAGCP_BITEMPORAL    — variant: relax contradiction abort, query from commit log
  B0_NAIVE            — commit everything, always uses system_time as valid_time
  B1_THRESHOLD        — hard cut at tau_h, no uncertain lane
  ABL1_NO_IDEMPOTENCY — UAGCP routing without duplicate deduplication
  ABL2_NO_UNCERTAIN   — UAGCP routing, mid-conf commits instead of defer
  ABL3_NO_CONTRADICTION — UAGCP routing without the would_contradict() check
  B1_BITEMPORAL       — B1 (threshold-only) with same-VT-only contradiction abort, log-resolved

Fault modes:
  NONE               — clean stream
  DUPLICATE_STORM    — 2x replay burst
  DUPLICATE_STORM_5X — 5x replay burst
  CRASH_RESTART      — replay from 30% checkpoint
  PARTIAL_WRITE_FAIL — 20% of writes silently dropped
  LATE_ARRIVAL       — 20% of events tagged with valid_time 1 hour in the past
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum

from src.uagcp.atomic_persistence import AtomicPersistence, DuplicateKeyError
from src.uagcp.commit_router import CommitRouter
from src.uagcp.history_view import single_value_object_at
from src.uagcp.models import (
    CandidateMutation, CommitLane, CommitState, Policy, PreparedCommit, Provenance,
)
from src.uagcp.replay_rebuilder import ReplayRebuilder
from src.uagcp.workload import HistoryQuery, LabeledMutation

# Arms that preserve source valid_time (bi-temporal aware)
_VT_PRESERVING_ARMS = frozenset(
    [
        "UAGCP",
        "UAGCP_BITEMPORAL",
        "B1_THRESHOLD",
        "ABL1_NO_IDEMPOTENCY",
        "ABL2_NO_UNCERTAIN",
        "ABL3_NO_CONTRADICTION",
        "B1_BITEMPORAL",
    ]
)


class FaultMode(str, Enum):
    NONE               = "none"
    DUPLICATE_STORM    = "duplicate_storm"
    DUPLICATE_STORM_5X = "duplicate_storm_5x"
    CRASH_RESTART      = "crash_restart"
    PARTIAL_WRITE_FAIL = "partial_write_fail"
    LATE_ARRIVAL       = "late_arrival"


class TrafficRegime(str, Enum):
    STEADY = "steady"
    BURSTY = "bursty"


@dataclass
class Scenario:
    arm: str
    fault_mode: FaultMode
    traffic_regime: TrafficRegime
    lateness_level: str


@dataclass
class RunResult:
    arm: str
    fault_mode: str
    seed: int
    # T1 — performance
    throughput_eps: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    # T2 — quality
    false_commit_rate: float
    contradiction_propagation: float
    replay_equivalence: float
    temporal_consistency: float
    # T3 — cost
    token_cost_per_event: float
    compute_cost_per_event_usd: float = 0.0
    # Counts
    committed_count: int = 0
    aborted_count: int = 0
    deferred_count: int = 0
    # Deferred-lane adjudication quality (oracle-scan of the deferred queue)
    deferred_correct_count: int = 0
    deferred_incorrect_count: int = 0
    history_query_accuracy: float = 1.0


class EvalHarness:
    def __init__(self, policy: Policy, seed: int) -> None:
        self.policy = policy
        self.seed = seed
        self._rng = random.Random(seed)
        self._call_counter = 0  # used by ABL1 to generate unique keys per attempt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, scenario: Scenario, mutations: list[CandidateMutation]) -> RunResult:
        """Run without oracle labels — FCR stubbed at 0.0."""
        labeled = [LabeledMutation(mutation=m, oracle_correct=True) for m in mutations]
        result = self.run_labeled(scenario, labeled)
        result.false_commit_rate = 0.0
        return result

    def run_labeled(self, scenario: Scenario, labeled: list[LabeledMutation]) -> RunResult:
        """Run with oracle labels — computes FCR, CP, and TemporalConsistency."""
        result, _store = self.run_labeled_with_store(scenario, labeled)
        return result

    def run_labeled_with_store(
        self, scenario: Scenario, labeled: list[LabeledMutation]
    ) -> tuple[RunResult, AtomicPersistence]:
        """Run and return both the result and the backing in-memory store."""
        stream = self._apply_fault_labeled(list(labeled), scenario.fault_mode)
        store, counts, latencies, false_commits, cp, tc = self._execute_labeled(
            stream, scenario.arm
        )
        rebuilt   = ReplayRebuilder().rebuild(store.commit_log())
        replay_eq = ReplayRebuilder.equivalence_score(store, rebuilt)

        total_committed = counts["committed"]
        fcr = false_commits / total_committed if total_committed > 0 else 0.0

        eps = len(latencies) / max(sum(latencies) / 1000, 1e-9) if latencies else 0.0
        sorted_lat = sorted(latencies) if latencies else [0.0]

        return RunResult(
            arm=scenario.arm,
            fault_mode=scenario.fault_mode.value,
            seed=self.seed,
            throughput_eps=round(eps, 2),
            latency_p50_ms=round(_percentile(sorted_lat, 50), 3),
            latency_p95_ms=round(_percentile(sorted_lat, 95), 3),
            latency_p99_ms=round(_percentile(sorted_lat, 99), 3),
            false_commit_rate=round(fcr, 6),
            contradiction_propagation=round(cp, 6),
            replay_equivalence=replay_eq,
            temporal_consistency=round(tc, 6),
            token_cost_per_event=0.0,
            committed_count=counts["committed"],
            aborted_count=counts["aborted"],
            deferred_count=counts["deferred"],
            deferred_correct_count=counts.get("deferred_correct", 0),
            deferred_incorrect_count=counts.get("deferred_incorrect", 0),
        ), store

    def run_labeled_with_deferred(
        self, scenario: Scenario, labeled: list[LabeledMutation]
    ) -> tuple[RunResult, AtomicPersistence, dict[str, bool], list[tuple[PreparedCommit, bool]]]:
        """
        Run and additionally return:
          - oracle_by_mutation_id: mutation_id -> oracle_correct
          - deferred_prepared: [(PreparedCommit, oracle_correct), ...]
        """
        oracle_by_id = {lm.mutation.mutation_id: lm.oracle_correct for lm in labeled}
        result, store = self.run_labeled_with_store(scenario, labeled)
        deferred_prepared: list[tuple[PreparedCommit, bool]] = []
        for pc in store.deferred_queue():
            deferred_prepared.append((pc, oracle_by_id.get(pc.mutation_id, False)))
        return result, store, oracle_by_id, deferred_prepared

    def run_history(
        self,
        scenario: Scenario,
        labeled: list[LabeledMutation],
        queries: list[HistoryQuery],
    ) -> RunResult:
        result, store = self.run_labeled_with_store(scenario, labeled)
        if not queries:
            return result
        correct = 0
        for q in queries:
            got = single_value_object_at(store.commit_log(), q.s, q.r, q.query_valid_time)
            if got == q.expected_o:
                correct += 1
        result.history_query_accuracy = round(correct / len(queries), 6)
        return result


    # ------------------------------------------------------------------
    # Fault injection
    # ------------------------------------------------------------------

    def _apply_fault_labeled(
        self, labeled: list[LabeledMutation], fault: FaultMode
    ) -> list[LabeledMutation]:
        if fault == FaultMode.NONE:
            return labeled
        if fault == FaultMode.DUPLICATE_STORM:
            return labeled + list(labeled)
        if fault == FaultMode.DUPLICATE_STORM_5X:
            return labeled * 5
        if fault == FaultMode.CRASH_RESTART:
            cut = max(1, int(len(labeled) * 0.3))
            return labeled[:cut] + labeled
        if fault == FaultMode.PARTIAL_WRITE_FAIL:
            rng = random.Random(self.seed + 7)
            return [lm for lm in labeled if rng.random() > 0.20]
        if fault == FaultMode.LATE_ARRIVAL:
            import dataclasses
            rng = random.Random(self.seed + 13)
            late_vt = datetime.now(tz=timezone.utc) - timedelta(hours=1)
            return [
                dataclasses.replace(lm, valid_time=late_vt)
                if lm.valid_time is None and rng.random() < 0.20
                else lm
                for lm in labeled
            ]
        return labeled

    # ------------------------------------------------------------------
    # Execution core
    # ------------------------------------------------------------------

    def _execute_labeled(
        self, stream: list[LabeledMutation], arm: str
    ) -> tuple[AtomicPersistence, dict[str, int], list[float], int, float, float]:
        store  = AtomicPersistence()
        router = CommitRouter(self.policy)
        counts: dict[str, int] = {
            "committed": 0, "aborted": 0, "deferred": 0,
            "deferred_correct": 0, "deferred_incorrect": 0,
        }
        latencies: list[float] = []
        false_commits = 0
        contradiction_attempts   = 0
        contradiction_propagated = 0
        tc_total   = 0  # late events that were committed
        tc_correct = 0  # late events where valid_time was preserved

        for lm in stream:
            s, r, o = lm.mutation.s, lm.mutation.r, lm.mutation.o
            # Contradiction check queries the committed graph index in AtomicPersistence —
            # the same index that UAGCP arm functions consult before routing.
            is_contradiction = store.would_contradict(s, r, o)
            if is_contradiction:
                contradiction_attempts += 1

            vt = datetime.now(tz=timezone.utc)
            # Bi-temporal aware arms preserve the source valid_time; B0_NAIVE does not
            effective_vt = (
                lm.valid_time if (lm.valid_time is not None and arm in _VT_PRESERVING_ARMS)
                else vt
            )

            deferred_before = counts["deferred"]
            t0 = time.perf_counter()
            committed = self._dispatch(store, router, lm.mutation, effective_vt, counts, arm)
            latencies.append((time.perf_counter() - t0) * 1000)

            if counts["deferred"] > deferred_before:
                if lm.oracle_correct:
                    counts["deferred_correct"] += 1
                else:
                    counts["deferred_incorrect"] += 1

            if committed:
                if not lm.oracle_correct:
                    false_commits += 1
                if is_contradiction:
                    contradiction_propagated += 1
                # TC: track whether late events had their valid_time preserved
                if lm.valid_time is not None:
                    tc_total += 1
                    if effective_vt == lm.valid_time:
                        tc_correct += 1

        cp = (contradiction_propagated / contradiction_attempts
              if contradiction_attempts > 0 else 0.0)
        tc = tc_correct / tc_total if tc_total > 0 else 1.0
        return store, counts, latencies, false_commits, cp, tc

    # ------------------------------------------------------------------
    # Arm dispatcher
    # ------------------------------------------------------------------

    def _dispatch(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
        arm: str,
    ) -> bool:
        # B0_NAIVE commits everything with no pre-routing checks.
        if arm == "B0_NAIVE":
            return self._naive_commit(store, mutation, vt, counts)
        if arm == "B1_THRESHOLD":
            return self._b1_commit(store, router, mutation, vt, counts)
        if arm == "B1_BITEMPORAL":
            return self._b1_bitemporal_commit(store, router, mutation, vt, counts)
        if arm == "UAGCP_BITEMPORAL":
            return self._uagcp_bitemporal_commit(store, router, mutation, vt, counts)
        if arm == "ABL1_NO_IDEMPOTENCY":
            return self._abl1_commit(store, router, mutation, vt, counts)
        if arm == "ABL2_NO_UNCERTAIN":
            return self._uagcp_commit(store, router, mutation, vt, counts, no_uncertain=True)
        if arm == "ABL3_NO_CONTRADICTION":
            return self._abl3_commit(store, router, mutation, vt, counts)
        return self._uagcp_commit(store, router, mutation, vt, counts)

    # ------------------------------------------------------------------
    # Arm implementations
    # ------------------------------------------------------------------

    def _uagcp_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
        no_uncertain: bool = False,
    ) -> bool:
        # Contradiction check: queries the committed graph index in AtomicPersistence.
        # This is part of the UAGCP protocol path (Algorithm 1, line 7).
        if store.would_contradict(mutation.s, mutation.r, mutation.o):
            counts["aborted"] += 1
            return False
        state = router.route_state(mutation)
        if state == CommitState.ABORTED:
            counts["aborted"] += 1
            return False
        pc = router.route(mutation)
        if state == CommitState.PREPARED_UNCERTAIN and not no_uncertain:
            store.defer(pc)
            counts["deferred"] += 1
            return False
        try:
            store.commit(pc, valid_time=vt)
            counts["committed"] += 1
            return True
        except DuplicateKeyError:
            return False

    def _abl3_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        # ABL3 strips the would_contradict() check from the routing path. Threshold
        # gating, deferral, and idempotency stay intact; the only thing removed is the
        # contradiction abort, so committed contradictions can land in the graph.
        state = router.route_state(mutation)
        if state == CommitState.ABORTED:
            counts["aborted"] += 1
            return False
        pc = router.route(mutation)
        if state == CommitState.PREPARED_UNCERTAIN:
            store.defer(pc)
            counts["deferred"] += 1
            return False
        try:
            store.commit(pc, valid_time=vt)
            counts["committed"] += 1
            return True
        except DuplicateKeyError:
            return False

    def _abl1_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        if store.would_contradict(mutation.s, mutation.r, mutation.o):
            counts["aborted"] += 1
            return False
        state = router.route_state(mutation)
        if state == CommitState.ABORTED:
            counts["aborted"] += 1
            return False
        pc = router.route(mutation)
        if state == CommitState.PREPARED_UNCERTAIN:
            store.defer(pc)
            counts["deferred"] += 1
            return False
        self._call_counter += 1
        import dataclasses
        pc_unique = dataclasses.replace(
            pc, idempotency_key=f"{pc.idempotency_key}_{self._call_counter}"
        )
        store.commit(pc_unique, valid_time=vt)
        counts["committed"] += 1
        return True

    def _uagcp_bitemporal_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        """
        Variant arm: allow backfill/updates for the same (s,r) across valid_time.

        This arm relaxes the materialized contradiction-abort policy and instead rejects only
        conflicting commits at the *same* valid_time (so distinct valid-time versions can coexist).
        It is used to evaluate whether a bi-temporal commit log can answer history queries under
        out-of-order delivery.
        """
        if store.would_contradict_at_valid_time(mutation.s, mutation.r, mutation.o, vt):
            counts["aborted"] += 1
            return False
        state = router.route_state(mutation)
        if state == CommitState.ABORTED:
            counts["aborted"] += 1
            return False
        pc = router.route(mutation)
        if state == CommitState.PREPARED_UNCERTAIN:
            store.defer(pc)
            counts["deferred"] += 1
            return False
        try:
            store.commit(pc, valid_time=vt)
            counts["committed"] += 1
            return True
        except DuplicateKeyError:
            return False

    def _b1_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        if store.would_contradict(mutation.s, mutation.r, mutation.o):
            counts["aborted"] += 1
            return False
        if mutation.confidence >= self.policy.tau_h:
            pc = router.route(mutation)
            try:
                store.commit(pc, valid_time=vt)
                counts["committed"] += 1
                return True
            except DuplicateKeyError:
                return False
        counts["aborted"] += 1
        return False

    def _b1_bitemporal_commit(
        self,
        store: AtomicPersistence,
        router: CommitRouter,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        # B1 (threshold-only) variant that allows distinct valid-time versions, like
        # UAGCP_BITEMPORAL but without the deferred lane.
        if store.would_contradict_at_valid_time(mutation.s, mutation.r, mutation.o, vt):
            counts["aborted"] += 1
            return False
        if mutation.confidence >= self.policy.tau_h:
            pc = router.route(mutation)
            try:
                store.commit(pc, valid_time=vt)
                counts["committed"] += 1
                return True
            except DuplicateKeyError:
                return False
        counts["aborted"] += 1
        return False

    def _naive_commit(
        self,
        store: AtomicPersistence,
        mutation: CandidateMutation,
        vt: datetime,
        counts: dict[str, int],
    ) -> bool:
        import hashlib, json
        key = hashlib.sha256(
            json.dumps({"id": mutation.mutation_id}, sort_keys=True).encode()
        ).hexdigest()[:32]
        pc = PreparedCommit(
            mutation_id=mutation.mutation_id,
            lane=CommitLane.PREPARED_CERTAIN,
            policy_snapshot={},
            idempotency_key=key,
            graph_delta={"add": [(mutation.s, mutation.r, mutation.o)]},
            provenance_delta={
                mutation.mutation_id: {
                    "model_version": mutation.provenance.model_version,
                    "prompt_hash": mutation.provenance.prompt_hash,
                    "source_id": mutation.provenance.source_id,
                    "evidence_refs": mutation.provenance.evidence_refs,
                }
            },
            outbox_delta={"event": "NAIVE_COMMIT", "mutation_id": mutation.mutation_id},
        )
        try:
            store.commit(pc, valid_time=vt)
            counts["committed"] += 1
            return True
        except DuplicateKeyError:
            return False


def _percentile(sorted_data: list[float], p: float) -> float:
    if not sorted_data:
        return 0.0
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data) - 1)]
