"""
Statistical significance tests for key UAGCP claims.

Tests:
  1. FCR: UAGCP vs B0_NAIVE — Mann-Whitney U + Cliff's delta, one test per
     oracle-quality level (n=10 seeds each; pooling across CF levels violates
     exchangeability because base rates differ).
  2. CommittedCount: UAGCP vs ABL1_NO_IDEMPOTENCY under DUPLICATE_STORM_5X
  3. CP: UAGCP vs B0_NAIVE (Block B, deterministic)

Output: results/stats_summary.csv
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mann_whitney_u(x: list[float], y: list[float]) -> tuple[float, float]:
    """Two-sided Mann-Whitney U. Returns (U, p_value).
    Normal approximation valid for n > 8; no tie correction applied
    (results at U=0 are unambiguous regardless).
    """
    n1, n2 = len(x), len(y)
    u1 = sum(1 if xi > yj else 0.5 if xi == yj else 0
             for xi in x for yj in y)
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)
    mean_u = n1 * n2 / 2
    std_u  = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    if std_u == 0:
        return u_stat, 0.0
    z = (u_stat - mean_u) / std_u
    p = 2 * _norm_cdf(-abs(z))
    return u_stat, p


def cliffs_delta(x: list[float], y: list[float]) -> float:
    """Cliff's delta: effect size in [-1, 1]. >0 means x tends to exceed y."""
    comparisons = [(xi > yj) - (xi < yj) for xi in x for yj in y]
    return sum(comparisons) / len(comparisons) if comparisons else 0.0


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


def interpret_delta(d: float) -> str:
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.330:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def group(rows: list[dict], *keys: str) -> dict:
    out: dict = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(out)


def main() -> None:
    rows_a = load(RESULTS_DIR / "run_matrix_a.csv")
    rows_b = load(RESULTS_DIR / "run_matrix_b.csv")

    by_arm_fault_cf = group(rows_a, "arm", "fault_mode", "correct_fraction")
    by_arm_fault_b  = group(rows_b, "arm", "fault_mode")

    results: list[dict] = []

    # ------------------------------------------------------------------
    # 1. FCR: UAGCP vs B0_NAIVE — one test per oracle-quality level (n=10)
    #    Rationale: different CF levels have different base rates and are not
    #    exchangeable; pooling them in a single test conflates structure.
    # ------------------------------------------------------------------
    print("FCR: UAGCP vs B0_NAIVE (per oracle-quality level, n=10 each)")
    for cf in ["0.3", "0.5", "0.7", "0.9"]:
        uagcp_fcr = [float(r["false_commit_rate"])
                     for r in by_arm_fault_cf.get(("UAGCP",    "none", cf), [])]
        b0_fcr    = [float(r["false_commit_rate"])
                     for r in by_arm_fault_cf.get(("B0_NAIVE", "none", cf), [])]
        if not (uagcp_fcr and b0_fcr):
            continue
        u, p = mann_whitney_u(uagcp_fcr, b0_fcr)
        d = cliffs_delta(uagcp_fcr, b0_fcr)
        results.append({
            "comparison": f"UAGCP_FCR_vs_B0_NAIVE_FCR_cf{cf}",
            "correct_fraction": cf,
            "fault_mode": "none",
            "n_x": len(uagcp_fcr),
            "n_y": len(b0_fcr),
            "U_stat": round(u, 2),
            "p_value": f"{p:.2e}",
            "cliffs_delta": round(d, 4),
            "interpretation": interpret_delta(d),
        })
        print(f"  cf={cf}: U={u:.0f}  p={p:.2e}  delta={d:.4f} ({interpret_delta(d)})")

    # ------------------------------------------------------------------
    # 2. CommittedCount: UAGCP vs ABL1 under DUPLICATE_STORM_5X, cf=0.7
    # ------------------------------------------------------------------
    uagcp_cc = [float(r["committed_count"])
                for r in by_arm_fault_cf.get(("UAGCP",               "duplicate_storm_5x", "0.7"), [])]
    abl1_cc  = [float(r["committed_count"])
                for r in by_arm_fault_cf.get(("ABL1_NO_IDEMPOTENCY",  "duplicate_storm_5x", "0.7"), [])]

    if uagcp_cc and abl1_cc:
        u, p = mann_whitney_u(uagcp_cc, abl1_cc)
        d = cliffs_delta(uagcp_cc, abl1_cc)
        ratio = (sum(abl1_cc) / len(abl1_cc)) / max(sum(uagcp_cc) / len(uagcp_cc), 1)
        results.append({
            "comparison": "UAGCP_CommittedCount_vs_ABL1_5X_storm",
            "correct_fraction": "0.7",
            "fault_mode": "duplicate_storm_5x",
            "n_x": len(uagcp_cc),
            "n_y": len(abl1_cc),
            "U_stat": round(u, 2),
            "p_value": f"{p:.2e}",
            "cliffs_delta": round(d, 4),
            "interpretation": interpret_delta(d),
        })
        print(f"CommittedCount UAGCP vs ABL1 (5X storm): U={u:.0f}  p={p:.2e}  "
              f"delta={d:.4f} ({interpret_delta(d)})  ratio={ratio:.1f}x")

    # ------------------------------------------------------------------
    # 3. CP: UAGCP vs B0_NAIVE (Block B, NONE fault)
    # ------------------------------------------------------------------
    uagcp_cp = [float(r["contradiction_propagation"])
                for r in by_arm_fault_b.get(("UAGCP",    "none"), [])]
    b0_cp    = [float(r["contradiction_propagation"])
                for r in by_arm_fault_b.get(("B0_NAIVE", "none"), [])]

    if uagcp_cp and b0_cp:
        u, p = mann_whitney_u(uagcp_cp, b0_cp)
        d = cliffs_delta(uagcp_cp, b0_cp)
        results.append({
            "comparison": "UAGCP_CP_vs_B0_NAIVE_CP",
            "correct_fraction": "0.7",
            "fault_mode": "none",
            "n_x": len(uagcp_cp),
            "n_y": len(b0_cp),
            "U_stat": round(u, 2),
            "p_value": f"{p:.2e}",
            "cliffs_delta": round(d, 4),
            "interpretation": interpret_delta(d),
        })
        print(f"CP UAGCP vs B0_NAIVE: U={u:.0f}  p={p:.2e}  delta={d:.4f} ({interpret_delta(d)})")

    # Write output
    if not results:
        print("WARNING: no results — run_matrix_a.csv / run_matrix_b.csv missing or empty")
        return
    out_path = RESULTS_DIR / "stats_summary.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nStats summary → {out_path}")


if __name__ == "__main__":
    main()
