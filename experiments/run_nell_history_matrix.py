"""
Block C — History queries under out-of-order delivery (public dataset: NELL).

Uses two NELL belief snapshots (iteration 1110 vs 1115) to construct (s,r)->o updates
where the object changes between snapshots. Delivers the newer update before the older
one to simulate out-of-order arrival on real data, then scores valid-time queries.

Outputs:
  results/run_matrix_c_history.csv
"""
from __future__ import annotations

import csv
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uagcp.eval_harness import EvalHarness, FaultMode, Scenario, TrafficRegime
from src.uagcp.models import CandidateMutation, Policy, Provenance
from src.uagcp.workload import HistoryQuery, LabeledMutation

RESULTS_DIR = Path(__file__).parent.parent / "results"

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
SEEDS = list(range(42, 52))

ARMS = ["UAGCP", "UAGCP_BITEMPORAL", "B0_NAIVE", "B1_THRESHOLD", "B1_BITEMPORAL"]


def _iter_time(iteration: int) -> datetime:
    # Encode NELL iteration as a monotone valid_time without inventing per-row timestamps.
    base = datetime(2000, 1, 1, tzinfo=timezone.utc)
    return base + timedelta(days=iteration)


def _load_sr_map(path: Path) -> dict[tuple[str, str], tuple[str, float]]:
    out: dict[tuple[str, str], tuple[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            sr = (row["entity"], row["relation"])
            if sr in out:
                continue
            out[sr] = (row["value"], float(row["confidence"]))
    return out


def steady(arm: str) -> Scenario:
    return Scenario(
        arm=arm,
        fault_mode=FaultMode.NONE,
        traffic_regime=TrafficRegime.STEADY,
        lateness_level="high",
    )


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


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

    m0 = _load_sr_map(bel0)
    m1 = _load_sr_map(bel1)

    common = set(m0) & set(m1)
    changed = [sr for sr in common if m0[sr][0] != m1[sr][0]]
    if not changed:
        raise SystemExit("No changed (s,r)->o keys found between snapshots")

    t0 = _iter_time(it0)
    t1 = _iter_time(it1)

    rows: list[dict] = []
    for seed in SEEDS:
        import random

        rng = random.Random(seed)
        sample = rng.sample(changed, k=min(1000, len(changed)))

        stream: list[LabeledMutation] = []
        queries: list[HistoryQuery] = []
        for i, (s, r) in enumerate(sample):
            o0, c0 = m0[(s, r)]
            o1, c1 = m1[(s, r)]

            def mut(mid: str, o: str, c: float) -> CandidateMutation:
                return CandidateMutation(
                    mutation_id=mid,
                    s=s,
                    r=r,
                    o=o,
                    confidence=c,
                    uncertainty_width=0.01,
                    provenance=Provenance(
                        source_id="nell",
                        model_version="nell-08m",
                        prompt_hash=mid,
                        evidence_refs=[],
                    ),
                )

            mid_new = f"nell_hist_{seed}_{i:04d}_t1"
            mid_old = f"nell_hist_{seed}_{i:04d}_t0"

            # Out-of-order delivery: newer first.
            stream.append(LabeledMutation(mutation=mut(mid_new, o1, c1), oracle_correct=True, valid_time=t1))
            stream.append(LabeledMutation(mutation=mut(mid_old, o0, c0), oracle_correct=True, valid_time=t0))

            queries.append(HistoryQuery(s=s, r=r, query_valid_time=t0 + timedelta(hours=1), expected_o=o0))
            queries.append(HistoryQuery(s=s, r=r, query_valid_time=t1 + timedelta(hours=1), expected_o=o1))

        for arm in ARMS:
            harness = EvalHarness(policy=POLICY, seed=seed)
            result = harness.run_history(steady(arm), stream, queries)
            row = asdict(result)
            row["n_keys"] = len(sample)
            row["n_queries"] = len(queries)
            rows.append(row)
            print(f"seed={seed} arm={arm:<16} hist_acc={result.history_query_accuracy:.4f}", flush=True)

    write_csv(rows, RESULTS_DIR / "run_matrix_c_history.csv")
    print(f"\nBlock C: {len(rows)} rows → results/run_matrix_c_history.csv", flush=True)


if __name__ == "__main__":
    main()
