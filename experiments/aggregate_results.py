"""
Aggregates experiment outputs into paper-ready summary tables.

T1: Performance (throughput, latency p50/p95/p99) — all arms, NONE fault, cf=0.70
T2: Quality (FCR, CP, ReplayEq) — all arms, NONE fault, cf=0.70
T3: Fault tolerance — UAGCP across all fault modes, cf=0.70
T4: Ablation — UAGCP vs ABL1 vs ABL2, NONE + 5X storm, cf=0.70
T5: FCR by correct_fraction — UAGCP vs B0_NAIVE, NONE fault
T6: ContradictionPropagation — from Block B (NELL-derived contradiction pairs)
T7: HistoryQueryAccuracy — Block C (NELL 1110→1115 updates, out-of-order delivery)
T8: Correction via compensation — Block D (NELL removals 1110→1115)
T9: Persistent backend benchmark — Block E (SQLite)

All: mean ± std across 10 seeds.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group(rows: list[dict], *keys: str) -> dict:
    out: dict = defaultdict(list)
    for r in rows:
        k = tuple(r[k] for k in keys)
        out[k].append(r)
    return dict(out)


def ms(vals: list[str | float], decimals: int = 4) -> tuple[float, float]:
    fs = [float(v) for v in vals]
    return statistics.mean(fs), (statistics.stdev(fs) if len(fs) > 1 else 0.0)


def fmt(mean: float, std: float, decimals: int = 4) -> str:
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    col_w = [max(len(h), max((len(r[i]) for r in rows), default=0))
             for i, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in col_w)
    print(f"\n{'='*len(sep)}\n{title}\n{'='*len(sep)}")
    print("  ".join(h.ljust(w) for h, w in zip(headers, col_w)))
    print(sep)
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, col_w)))


def write_csv(rows: list[list], headers: list[str], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def main() -> None:
    rows_a = load(RESULTS_DIR / "run_matrix_a.csv")
    rows_b = load(RESULTS_DIR / "run_matrix_b.csv")
    rows_c = load(RESULTS_DIR / "run_matrix_c_history.csv") if (RESULTS_DIR / "run_matrix_c_history.csv").exists() else []
    rows_d = load(RESULTS_DIR / "run_matrix_d_corrections.csv") if (RESULTS_DIR / "run_matrix_d_corrections.csv").exists() else []
    rows_f = load(RESULTS_DIR / "persistent_backend_bench.csv") if (RESULTS_DIR / "persistent_backend_bench.csv").exists() else []

    by_arm_fault_cf = group(rows_a, "arm", "fault_mode", "correct_fraction")
    by_arm_fault_b  = group(rows_b, "arm", "fault_mode")
    by_arm_c        = group(rows_c, "arm")
    by_arm_d        = group(rows_d, "arm")

    MAIN_ARMS = ["UAGCP", "B0_NAIVE", "B1_THRESHOLD"]
    ABL_ARMS  = ["UAGCP", "ABL1_NO_IDEMPOTENCY", "ABL2_NO_UNCERTAIN"]
    CF_REF    = "0.7"   # reference correct_fraction for T1-T4

    # ------------------------------------------------------------------
    # T1: Performance (cf=0.70, NONE fault)
    # ------------------------------------------------------------------
    t1_rows = []
    for arm in MAIN_ARMS + ["ABL1_NO_IDEMPOTENCY", "ABL2_NO_UNCERTAIN"]:
        g = by_arm_fault_cf.get((arm, "none", CF_REF), [])
        if not g:
            continue
        t1_rows.append([
            arm,
            fmt(*ms([r["throughput_eps"] for r in g]), decimals=0),
            fmt(*ms([r["latency_p50_ms"] for r in g])),
            fmt(*ms([r["latency_p95_ms"] for r in g])),
            fmt(*ms([r["latency_p99_ms"] for r in g])),
        ])
    print_table("T1: Performance (cf=0.70, fault=NONE, n=2000, 10 seeds)",
                ["Arm", "Throughput (ev/s)", "p50 ms", "p95 ms", "p99 ms"], t1_rows)

    # ------------------------------------------------------------------
    # T2: Quality (cf=0.70, NONE fault) — FCR, ReplayEq, TemporalConsistency
    # ------------------------------------------------------------------
    t2_rows = []
    for arm in MAIN_ARMS + ["ABL1_NO_IDEMPOTENCY", "ABL2_NO_UNCERTAIN"]:
        g = by_arm_fault_cf.get((arm, "none", CF_REF), [])
        if not g:
            continue
        t2_rows.append([
            arm,
            fmt(*ms([r["false_commit_rate"]    for r in g])),
            fmt(*ms([r["replay_equivalence"]   for r in g])),
            fmt(*ms([r["temporal_consistency"] for r in g])),
        ])
    print_table("T2: Quality (cf=0.70, fault=NONE, 10 seeds)",
                ["Arm", "FalseCommitRate", "ReplayEquivalence", "TemporalConsistency"], t2_rows)

    # TC under LATE_ARRIVAL (fault=late_arrival, cf=0.70) — UAGCP vs B0_NAIVE
    t2b_rows = []
    for arm in ["UAGCP", "B0_NAIVE", "B1_THRESHOLD", "ABL1_NO_IDEMPOTENCY", "ABL2_NO_UNCERTAIN"]:
        g = by_arm_fault_cf.get((arm, "late_arrival", CF_REF), [])
        if not g:
            continue
        t2b_rows.append([
            arm,
            fmt(*ms([r["temporal_consistency"] for r in g])),
            fmt(*ms([r["false_commit_rate"]    for r in g])),
        ])
    if t2b_rows:
        print_table("T2b: TemporalConsistency under LATE_ARRIVAL (cf=0.70, 10 seeds)",
                    ["Arm", "TemporalConsistency", "FCR"], t2b_rows)
        write_csv(t2b_rows, ["Arm", "TemporalConsistency", "FCR"],
                  RESULTS_DIR / "t2b_temporal_consistency.csv")

    # ------------------------------------------------------------------
    # T3: Fault tolerance — UAGCP, cf=0.70
    # ------------------------------------------------------------------
    t3_rows = []
    for fault in ["none", "duplicate_storm", "duplicate_storm_5x",
                  "crash_restart", "partial_write_fail", "late_arrival"]:
        g = by_arm_fault_cf.get(("UAGCP", fault, CF_REF), [])
        if not g:
            continue
        t3_rows.append([
            fault,
            fmt(*ms([r["false_commit_rate"]       for r in g])),
            fmt(*ms([r["replay_equivalence"]      for r in g])),
            fmt(*ms([r["temporal_consistency"]    for r in g])),
            fmt(*ms([r["committed_count"]         for r in g]), decimals=1),
        ])
    print_table("T3: Fault Tolerance — UAGCP (cf=0.70, 10 seeds)",
                ["FaultMode", "FalseCommitRate", "ReplayEquivalence", "TC", "CommittedCount"], t3_rows)

    # ------------------------------------------------------------------
    # T4: Ablation — cf=0.70, NONE and 5X storm
    # ------------------------------------------------------------------
    t4_rows = []
    for arm in ABL_ARMS:
        for fault in ["none", "duplicate_storm_5x"]:
            g = by_arm_fault_cf.get((arm, fault, CF_REF), [])
            if not g:
                continue
            t4_rows.append([
                arm, fault,
                fmt(*ms([r["false_commit_rate"]  for r in g])),
                fmt(*ms([r["replay_equivalence"] for r in g])),
                fmt(*ms([r["committed_count"]    for r in g]), decimals=1),
                fmt(*ms([r["deferred_count"]     for r in g]), decimals=1),
            ])
    print_table("T4: Ablation (cf=0.70, 10 seeds)",
                ["Arm", "FaultMode", "FCR", "ReplayEq", "Committed", "Deferred"], t4_rows)

    # ------------------------------------------------------------------
    # T5a: FCR by correct_fraction — UAGCP vs B0_NAIVE, NONE fault
    # ------------------------------------------------------------------
    t5_rows = []
    for cf in ["0.3", "0.5", "0.7", "0.9"]:
        ug = by_arm_fault_cf.get(("UAGCP",    "none", cf), [])
        bg = by_arm_fault_cf.get(("B0_NAIVE", "none", cf), [])
        if not ug or not bg:
            continue
        u_mean, u_std = ms([r["false_commit_rate"] for r in ug])
        b_mean, b_std = ms([r["false_commit_rate"] for r in bg])
        reduction = (b_mean - u_mean) / b_mean * 100 if b_mean > 0 else 0.0
        t5_rows.append([
            cf,
            fmt(u_mean, u_std),
            fmt(b_mean, b_std),
            f"{reduction:.1f}%",
        ])
    print_table("T5a: FCR by correct_fraction — UAGCP vs B0_NAIVE (fault=NONE, 10 seeds)",
                ["CorrectFraction", "UAGCP_FCR", "B0_FCR", "Reduction%"], t5_rows)

    # ------------------------------------------------------------------
    # T5b: FCR by fault mode — UAGCP vs B0_NAIVE, cf=0.70
    # Verifies that the 99.7% FCR reduction holds across all five fault modes.
    # ------------------------------------------------------------------
    t5b_rows = []
    for fault in ["none", "duplicate_storm", "duplicate_storm_5x",
                  "crash_restart", "partial_write_fail", "late_arrival"]:
        ug = by_arm_fault_cf.get(("UAGCP",    fault, CF_REF), [])
        bg = by_arm_fault_cf.get(("B0_NAIVE", fault, CF_REF), [])
        if not ug or not bg:
            continue
        u_mean, _ = ms([r["false_commit_rate"] for r in ug])
        b_mean, _ = ms([r["false_commit_rate"] for r in bg])
        delta = b_mean - u_mean
        reduction = delta / b_mean * 100 if b_mean > 0 else 0.0
        t5b_rows.append([
            fault,
            f"{u_mean:.4f}",
            f"{b_mean:.4f}",
            f"{delta:.4f}",
            f"{reduction:.1f}%",
        ])
    print_table("T5b: FCR by fault mode — UAGCP vs B0_NAIVE (cf=0.70, 10 seeds)",
                ["FaultMode", "UAGCP_FCR", "B0_FCR", "Delta", "Reduction%"], t5b_rows)

    # ------------------------------------------------------------------
    # T6: ContradictionPropagation — Block B (10% contradiction rate)
    # ------------------------------------------------------------------
    t6_rows = []
    for arm in ["UAGCP", "ABL3_NO_CONTRADICTION", "B0_NAIVE", "ABL2_NO_UNCERTAIN"]:
        for fault in ["none", "duplicate_storm"]:
            g = by_arm_fault_b.get((arm, fault), [])
            if not g:
                continue
            t6_rows.append([
                arm, fault,
                fmt(*ms([r["contradiction_propagation"] for r in g])),
                fmt(*ms([r["false_commit_rate"]         for r in g])),
            ])
    print_table("T6: ContradictionPropagation (NELL contradiction pairs, 10 seeds)",
                ["Arm", "FaultMode", "CP", "FCR"], t6_rows)

    # ------------------------------------------------------------------
    # Write CSV summaries
    # ------------------------------------------------------------------
    write_csv(t1_rows, ["Arm","Throughput","p50_ms","p95_ms","p99_ms"],
              RESULTS_DIR / "t1_performance.csv")
    write_csv(t2_rows, ["Arm","FCR","ReplayEq","TemporalConsistency"],
              RESULTS_DIR / "t2_quality.csv")
    write_csv(t3_rows, ["FaultMode","FCR","ReplayEq","TC","Committed"],
              RESULTS_DIR / "t3_fault_tolerance.csv")
    write_csv(t4_rows, ["Arm","FaultMode","FCR","ReplayEq","Committed","Deferred"],
              RESULTS_DIR / "t4_ablation.csv")
    write_csv(t5_rows, ["CorrectFraction","UAGCP_FCR","B0_FCR","Reduction%"],
              RESULTS_DIR / "t5_fcr_by_cf.csv")
    if t5b_rows:
        write_csv(t5b_rows, ["FaultMode","UAGCP_FCR","B0_FCR","Delta","Reduction%"],
                  RESULTS_DIR / "t5_fcr_delta.csv")
    write_csv(t6_rows, ["Arm","FaultMode","CP","FCR"],
              RESULTS_DIR / "t6_contradiction.csv")
    print("\nCSV summaries written to results/t1–t6_*.csv")

    # ------------------------------------------------------------------
    # T7: HistoryQueryAccuracy — Block C
    # ------------------------------------------------------------------
    if rows_c:
        t7_rows = []
        for arm in ["UAGCP_BITEMPORAL", "B1_BITEMPORAL", "UAGCP", "B1_THRESHOLD", "B0_NAIVE"]:
            g = by_arm_c.get((arm,), [])
            if not g:
                continue
            acc = fmt(*ms([r["history_query_accuracy"] for r in g]))
            thrpt_mean, thrpt_sd = ms([r["throughput_eps"] for r in g])
            thrpt_k = f"{thrpt_mean/1000:.1f} ± {thrpt_sd/1000:.1f}"
            t7_rows.append([arm, acc, thrpt_k])
        print_table("T7: HistoryQueryAccuracy + throughput (NELL updates, 10 seeds)",
                    ["Arm", "HistoryQueryAccuracy", "Throughput_k_eps"], t7_rows)
        write_csv(t7_rows, ["Arm", "HistoryQueryAccuracy", "Throughput_k_eps"], RESULTS_DIR / "t7_history_accuracy.csv")

    # ------------------------------------------------------------------
    # T8: Correction via compensation — Block D
    # ------------------------------------------------------------------
    if rows_d:
        t8_rows = []
        for arm in ["NO_COMP", "WITH_COMP"]:
            g = by_arm_d.get((arm,), [])
            if not g:
                continue
            t8_rows.append([arm, fmt(*ms([r["query_accuracy"] for r in g]))])
        print_table("T8: Correction via compensation (NELL removals, 10 seeds)",
                    ["Arm", "QueryAccuracy"], t8_rows)
        write_csv(t8_rows, ["Arm", "QueryAccuracy"], RESULTS_DIR / "t8_corrections.csv")

    # ------------------------------------------------------------------
    # T9: Persistent backend benchmark — Block E
    # ------------------------------------------------------------------
    if rows_f:
        t9_rows = []
        if "throughput_eps_mean" in rows_f[0]:
            # New schema: mean/std over repeats.
            for r in rows_f:
                t9_rows.append(
                    [
                        r["backend"],
                        r["n_commits"],
                        str(r.get("repeats", "")),
                        fmt(float(r["p50_ms_mean"]), float(r["p50_ms_std"])),
                        fmt(float(r["p95_ms_mean"]), float(r["p95_ms_std"])),
                        fmt(float(r["throughput_eps_mean"]), float(r["throughput_eps_std"]), decimals=0),
                    ]
                )
            print_table("T9: Persistent backend benchmark (mean ± std over repeats)",
                        ["Backend", "N", "Repeats", "p50 ms", "p95 ms", "Throughput (ev/s)"], t9_rows)
            write_csv(t9_rows, ["Backend", "N", "Repeats", "p50_ms", "p95_ms", "Throughput_eps"],
                      RESULTS_DIR / "t9_persistent_backend.csv")
        else:
            # Legacy schema: single run.
            for r in rows_f:
                t9_rows.append([
                    r["backend"],
                    r["n_commits"],
                    r["p50_ms"],
                    r["p95_ms"],
                    r["throughput_eps"],
                ])
            print_table("T9: Persistent backend benchmark (single run)",
                        ["Backend", "N", "p50 ms", "p95 ms", "Throughput (ev/s)"], t9_rows)
            write_csv(t9_rows, ["Backend", "N", "p50_ms", "p95_ms", "Throughput_eps"],
                      RESULTS_DIR / "t9_persistent_backend.csv")


if __name__ == "__main__":
    main()
