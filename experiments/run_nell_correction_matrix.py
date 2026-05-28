"""
Block D — Post-commit correction via compensation (public dataset: NELL).

Uses NELL belief snapshots (iteration 1110 vs 1115) and treats any triple present in 1110
but absent in 1115 as a retracted belief. Evaluates whether append-only compensation
events (retract deltas) yield correct valid-time membership answers.

Outputs:
  results/run_matrix_d_corrections.csv
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uagcp.atomic_persistence import AtomicPersistence
from src.uagcp.commit_router import CommitRouter
from src.uagcp.history_view import triple_active_at
from src.uagcp.models import CandidateMutation, Policy, Provenance
from src.uagcp.temporal_compensator import TemporalCompensator

RESULTS_DIR = Path(__file__).parent.parent / "results"

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
SEEDS = list(range(42, 52))


@dataclass(frozen=True)
class Row:
    seed: int
    arm: str  # NO_COMP or WITH_COMP
    n_triples: int
    query_accuracy: float


def _iter_time(iteration: int) -> datetime:
    base = datetime(2000, 1, 1, tzinfo=timezone.utc)
    return base + timedelta(days=iteration)


def _load_triples(path: Path) -> list[tuple[str, str, str]]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            out.append((row["entity"], row["relation"], row["value"]))
    return out


def _mut(mid: str, triple: tuple[str, str, str], confidence: float = 0.95) -> CandidateMutation:
    s, r, o = triple
    return CandidateMutation(
        mutation_id=mid,
        s=s,
        r=r,
        o=o,
        confidence=confidence,
        uncertainty_width=0.01,
        provenance=Provenance(
            source_id="nell",
            model_version="nell-08m",
            prompt_hash=mid,
            evidence_refs=[],
        ),
    )


def _score(store: AtomicPersistence, queries: list[tuple[tuple[str, str, str], datetime, bool]]) -> float:
    correct = 0
    for triple, qt, expected_active in queries:
        got = triple_active_at(store.commit_log(), triple, qt)
        if got == expected_active:
            correct += 1
    return correct / len(queries) if queries else 1.0


def _resolve_beliefs(iteration: int, sample_sr_mod: int, sample_sr_rem: int) -> Path:
    if sample_sr_mod > 0:
        p = RESULTS_DIR / f"nell_beliefs_{iteration}_sr{sample_sr_mod}r{sample_sr_rem}.csv"
        if p.exists():
            return p
    p = RESULTS_DIR / f"nell_beliefs_{iteration}.csv"
    if p.exists():
        return p
    if iteration == 1115:
        legacy = RESULTS_DIR / "nell_beliefs.csv"
        if legacy.exists():
            return legacy
    raise SystemExit(
        f"Missing NELL beliefs snapshot for iteration={iteration}. "
        "Run download_nell.py with matching --iteration and optional stable-sampling args."
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--iteration-old", type=int, default=1110)
    p.add_argument("--iteration-new", type=int, default=1115)
    p.add_argument("--sample-sr-mod", type=int, default=50,
                   help="Stable (s,r) sampling modulo M (0 disables).")
    p.add_argument("--sample-sr-rem", type=int, default=0,
                   help="Keep bucket remainder R for stable sampling.")
    args = p.parse_args()

    it0 = int(args.iteration_old)
    it1 = int(args.iteration_new)
    sample_mod = int(args.sample_sr_mod)
    sample_rem = int(args.sample_sr_rem)

    bel0 = _resolve_beliefs(it0, sample_mod, sample_rem)
    bel1 = _resolve_beliefs(it1, sample_mod, sample_rem)

    t0 = _iter_time(it0)
    t1 = _iter_time(it1)

    b0 = set(_load_triples(bel0))
    b1 = set(_load_triples(bel1))
    removed = list(b0 - b1)
    if not removed:
        raise SystemExit("No removed triples found between snapshots")

    rows: list[dict] = []
    for seed in SEEDS:
        import random

        rng = random.Random(seed)
        sample = rng.sample(removed, k=min(2000, len(removed)))

        for arm in ("NO_COMP", "WITH_COMP"):
            store = AtomicPersistence()
            router = CommitRouter(POLICY)
            comp = TemporalCompensator(store)

            # Commit all removed triples at t0.
            for i, triple in enumerate(sample):
                mid = f"nell_corr_{seed}_{i:05d}"
                store.commit(router.route(_mut(mid, triple)), valid_time=t0)

            if arm == "WITH_COMP":
                for i, triple in enumerate(sample):
                    mid = f"nell_corr_{seed}_{i:05d}"
                    comp.compensate(
                        original_mutation_id=mid,
                        reason_code="nell_removed_between_iterations",
                        retract_triple=triple,
                        compensation_valid_time=t1,
                    )

            # Queries: at t0 triple should be active; at t1 it should be inactive.
            queries = []
            for triple in sample:
                queries.append((triple, t0 + timedelta(hours=1), True))
                queries.append((triple, t1 + timedelta(hours=1), False))

            acc = _score(store, queries)
            rows.append(Row(seed=seed, arm=arm, n_triples=len(sample), query_accuracy=round(acc, 6)).__dict__)
            print(f"seed={seed} arm={arm:<8} acc={acc:.4f}", flush=True)

    out_path = RESULTS_DIR / "run_matrix_d_corrections.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nBlock D: {len(rows)} rows → results/run_matrix_d_corrections.csv", flush=True)


if __name__ == "__main__":
    main()
