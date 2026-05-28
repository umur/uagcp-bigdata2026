"""
Block E — Persistent backend microbenchmark (SQLite).

Measures end-to-end commit throughput and latency when committing PreparedCommit bundles
to a disk-backed SQLite persistence layer, compared to the in-memory AtomicPersistence.

Output:
  results/persistent_backend_bench_runs.csv (raw repeats)
  results/persistent_backend_bench.csv (summary mean ± std)
"""
from __future__ import annotations

import csv
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uagcp.atomic_persistence import AtomicPersistence
from src.uagcp.commit_router import CommitRouter
from src.uagcp.models import Policy
from src.uagcp.sqlite_persistence import SQLitePersistence
from src.uagcp.nell_loader import NellLoader

RESULTS_DIR = Path(__file__).parent.parent / "results"
BELIEFS_CSV = (RESULTS_DIR / "nell_beliefs_1115.csv"
               if (RESULTS_DIR / "nell_beliefs_1115.csv").exists()
               else RESULTS_DIR / "nell_beliefs.csv")
CANDIDATES_CSV = (RESULTS_DIR / "nell_candidates_1110.csv"
                  if (RESULTS_DIR / "nell_candidates_1110.csv").exists()
                  else RESULTS_DIR / "nell_candidates.csv")

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)


@dataclass(frozen=True)
class BenchRow:
    backend: str
    n_commits: int
    p50_ms: float
    p95_ms: float
    throughput_eps: float


def _percentile(sorted_lat: list[float], p: float) -> float:
    idx = int(len(sorted_lat) * p / 100)
    return sorted_lat[min(idx, len(sorted_lat) - 1)]


def bench_in_memory(prepared, valid_time) -> BenchRow:
    store = AtomicPersistence()
    lat: list[float] = []
    t0 = time.perf_counter()
    for pc in prepared:
        s = time.perf_counter()
        store.commit(pc, valid_time=valid_time)
        lat.append((time.perf_counter() - s) * 1000)
    elapsed = time.perf_counter() - t0
    lat_s = sorted(lat)
    return BenchRow(
        backend="in_memory",
        n_commits=len(prepared),
        p50_ms=round(_percentile(lat_s, 50), 4),
        p95_ms=round(_percentile(lat_s, 95), 4),
        throughput_eps=round(len(prepared) / max(elapsed, 1e-9), 1),
    )


def bench_sqlite(prepared, valid_time) -> BenchRow:
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "uagcp_bench.sqlite"
        store = SQLitePersistence(db_path)
        try:
            lat: list[float] = []
            t0 = time.perf_counter()
            for pc in prepared:
                s = time.perf_counter()
                store.commit(pc, valid_time=valid_time)
                lat.append((time.perf_counter() - s) * 1000)
            elapsed = time.perf_counter() - t0
            lat_s = sorted(lat)
            return BenchRow(
                backend="sqlite_wal",
                n_commits=len(prepared),
                p50_ms=round(_percentile(lat_s, 50), 4),
                p95_ms=round(_percentile(lat_s, 95), 4),
                throughput_eps=round(len(prepared) / max(elapsed, 1e-9), 1),
            )
        finally:
            store.close()


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[BenchRow]) -> dict[str, str | int]:
    if not rows:
        return {}
    p50_mean = statistics.mean([r.p50_ms for r in rows])
    p50_std = statistics.stdev([r.p50_ms for r in rows]) if len(rows) > 1 else 0.0
    p95_mean = statistics.mean([r.p95_ms for r in rows])
    p95_std = statistics.stdev([r.p95_ms for r in rows]) if len(rows) > 1 else 0.0
    thr_mean = statistics.mean([r.throughput_eps for r in rows])
    thr_std = statistics.stdev([r.throughput_eps for r in rows]) if len(rows) > 1 else 0.0
    return {
        "backend": rows[0].backend,
        "n_commits": rows[0].n_commits,
        "repeats": len(rows),
        "p50_ms_mean": round(p50_mean, 4),
        "p50_ms_std": round(p50_std, 4),
        "p95_ms_mean": round(p95_mean, 4),
        "p95_ms_std": round(p95_std, 4),
        "throughput_eps_mean": round(thr_mean, 1),
        "throughput_eps_std": round(thr_std, 1),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000, help="Number of prepared commits to benchmark.")
    ap.add_argument("--repeats", type=int, default=3, help="Repeat count per backend.")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Public dataset workload (NELL): sample and prepare commits once so both backends
    # see identical payloads.
    n = int(args.n)
    loader = NellLoader(beliefs_csv=BELIEFS_CSV, candidates_csv=CANDIDATES_CSV)
    labeled = loader.sample(n=n, seed=123, correct_fraction=0.70)
    router = CommitRouter(POLICY)
    prepared = []
    for lm in labeled:
        state = router.route_state(lm.mutation)
        if state.value == "ABORTED":
            continue
        pc = router.route(lm.mutation)
        # For benchmarking we commit both certain and uncertain prepared commits.
        prepared.append(pc)

    vt = datetime.now(tz=timezone.utc)
    repeats = max(1, int(args.repeats))
    runs: list[dict] = []
    in_mem_rows: list[BenchRow] = []
    sqlite_rows: list[BenchRow] = []
    for i in range(repeats):
        r1 = bench_in_memory(prepared, vt)
        in_mem_rows.append(r1)
        runs.append({"repeat": i, **asdict(r1)})
        r2 = bench_sqlite(prepared, vt)
        sqlite_rows.append(r2)
        runs.append({"repeat": i, **asdict(r2)})

    write_csv(runs, RESULTS_DIR / "persistent_backend_bench_runs.csv")

    summary = [summarize(in_mem_rows), summarize(sqlite_rows)]
    write_csv(summary, RESULTS_DIR / "persistent_backend_bench.csv")
    for r in summary:
        print(r, flush=True)


if __name__ == "__main__":
    main()
