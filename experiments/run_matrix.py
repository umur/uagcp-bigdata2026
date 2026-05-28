"""
Frozen run matrix for UAGCP paper experiments.

Two experiment blocks:

Block A — NELL FCR sweep (correct_fraction × arm × fault × seed)
  correct_fractions: 0.30, 0.50, 0.70, 0.90
  Arms:              UAGCP, B0_NAIVE, B1_THRESHOLD, ABL1_NO_IDEMPOTENCY, ABL2_NO_UNCERTAIN
  Fault modes:       NONE, DUPLICATE_STORM, DUPLICATE_STORM_5X, CRASH_RESTART, PARTIAL_WRITE_FAIL
  Seeds:             42–51 (10 seeds)

Block B — Contradiction stress (NELL-derived contradiction pairs)
  Arms:   UAGCP, B0_NAIVE, ABL2_NO_UNCERTAIN
  Faults: NONE, DUPLICATE_STORM
  Seeds:  42–51 (10 seeds)

Outputs:
  results/run_matrix_a.csv   — Block A (FCR sweep)
  results/run_matrix_b.csv   — Block B (CP stress)
"""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uagcp.eval_harness import EvalHarness, FaultMode, Scenario, TrafficRegime
from src.uagcp.models import Policy
from src.uagcp.nell_loader import NellLoader
from src.uagcp.nell_workloads import NellSnapshotIndex

RESULTS_DIR    = Path(__file__).parent.parent / "results"
BELIEFS_CSV    = (RESULTS_DIR / "nell_beliefs_1115.csv"
                  if (RESULTS_DIR / "nell_beliefs_1115.csv").exists()
                  else RESULTS_DIR / "nell_beliefs.csv")
CANDIDATES_CSV = (RESULTS_DIR / "nell_candidates_1110.csv"
                  if (RESULTS_DIR / "nell_candidates_1110.csv").exists()
                  else RESULTS_DIR / "nell_candidates.csv")

POLICY = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
SEEDS  = list(range(42, 52))

ARMS_FULL = [
    "UAGCP",
    "B0_NAIVE",
    "B1_THRESHOLD",
    "ABL1_NO_IDEMPOTENCY",
    "ABL2_NO_UNCERTAIN",
]
ARMS_CP = ["UAGCP", "B0_NAIVE", "ABL2_NO_UNCERTAIN", "ABL3_NO_CONTRADICTION"]

FAULT_MODES = [
    FaultMode.NONE,
    FaultMode.DUPLICATE_STORM,
    FaultMode.DUPLICATE_STORM_5X,
    FaultMode.CRASH_RESTART,
    FaultMode.PARTIAL_WRITE_FAIL,
    FaultMode.LATE_ARRIVAL,
]
CORRECT_FRACTIONS = [0.30, 0.50, 0.70, 0.90]
N_MUTATIONS       = 2000
CP_N_PAIRS        = 500  # stream contains 2*CP_N_PAIRS mutations


def steady(arm: str, fault: FaultMode) -> Scenario:
    return Scenario(arm=arm, fault_mode=fault,
                    traffic_regime=TrafficRegime.STEADY, lateness_level="low")


def run_block_a(loader: NellLoader) -> list[dict]:
    total = len(CORRECT_FRACTIONS) * len(SEEDS) * len(ARMS_FULL) * len(FAULT_MODES)
    done  = 0
    rows: list[dict] = []
    t0 = time.time()

    print(f"\n=== Block A: NELL FCR sweep ({total} runs) ===", flush=True)
    for cf in CORRECT_FRACTIONS:
        for seed in SEEDS:
            labeled = loader.sample(n=N_MUTATIONS, seed=seed, correct_fraction=cf)
            for arm in ARMS_FULL:
                for fault in FAULT_MODES:
                    harness = EvalHarness(policy=POLICY, seed=seed)
                    result  = harness.run_labeled(steady(arm, fault), labeled)
                    row = asdict(result)
                    row["correct_fraction"] = cf
                    rows.append(row)
                    done += 1
                    elapsed = time.time() - t0
                    eta     = elapsed / done * (total - done)
                    print(
                        f"  [{done:4d}/{total}] cf={cf}  seed={seed}  "
                        f"arm={arm:<22}  fault={fault.value:<20}  "
                        f"FCR={result.false_commit_rate:.4f}  ETA {eta:.0f}s",
                        flush=True,
                    )
    return rows


def run_block_b() -> list[dict]:
    fault_modes_b = [FaultMode.NONE, FaultMode.DUPLICATE_STORM]
    total = len(SEEDS) * len(ARMS_CP) * len(fault_modes_b)
    done  = 0
    rows: list[dict] = []
    t0 = time.time()

    print(f"\n=== Block B: Contradiction stress ({total} runs) ===", flush=True)
    index = NellSnapshotIndex(beliefs_csv=BELIEFS_CSV, candidates_csv=CANDIDATES_CSV)
    for seed in SEEDS:
        labeled = index.sample_contradiction_stream(seed=seed, n_pairs=CP_N_PAIRS)
        for arm in ARMS_CP:
            for fault in fault_modes_b:
                harness = EvalHarness(policy=POLICY, seed=seed)
                result  = harness.run_labeled(steady(arm, fault), labeled)
                row = asdict(result)
                row["correct_fraction"] = 0.70
                rows.append(row)
                done += 1
                elapsed = time.time() - t0
                eta     = elapsed / done * (total - done)
                print(
                    f"  [{done:3d}/{total}] seed={seed}  arm={arm:<22}  "
                    f"fault={fault.value:<20}  "
                    f"CP={result.contradiction_propagation:.4f}  ETA {eta:.0f}s",
                    flush=True,
                )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading NELL dataset ...", flush=True)
    loader = NellLoader(beliefs_csv=BELIEFS_CSV, candidates_csv=CANDIDATES_CSV)

    rows_a = run_block_a(loader)
    write_csv(rows_a, RESULTS_DIR / "run_matrix_a.csv")
    print(f"\nBlock A: {len(rows_a)} rows → results/run_matrix_a.csv")

    rows_b = run_block_b()
    write_csv(rows_b, RESULTS_DIR / "run_matrix_b.csv")
    print(f"Block B: {len(rows_b)} rows → results/run_matrix_b.csv")


if __name__ == "__main__":
    main()
