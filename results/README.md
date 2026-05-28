# Results CSV Mapping (UAGCP, IEEE BigData 2026 submission)

Aggregated CSVs in this directory are produced by `code/experiments/aggregate_results.py` from the raw per-seed `run_matrix_*.csv` files. Filenames carry historical numbering from earlier paper revisions and do not all map 1:1 to the current paper tables.

## Paper table to CSV mapping

| Paper table | CSV file | Notes |
|-------------|----------|-------|
| **T1** Routing-path performance + write quality | `t1_performance.csv` + `t2_quality.csv` | Merged into one table in the paper. Performance columns (thrpt, p50, p95, p99) from `t1_performance.csv`; FCR + TC columns from `t2_quality.csv`. Both share the same arms (UAGCP, B0_NAIVE, B1_THRESHOLD, ABL1, ABL2) at cf=0.7, fault=none, 10 seeds. |
| **T3** FCR by correct-fraction | `t5_fcr_by_cf.csv` | Note: file is named `t5_*` for historical reasons; current paper labels this as T3. Contains all four oracle-quality levels (0.30, 0.50, 0.70, 0.90). |
| **T6** Block B contradiction propagation | `t6_contradiction.csv` | Sourced from `run_matrix_b.csv`. Eight rows: UAGCP/ABL3/B0/ABL2 × {none, dup-storm}. |
| **T7** Block C history-query accuracy | `t7_history_accuracy.csv` | Five arms (UAGCP_BITEMPORAL, B1_BITEMPORAL, UAGCP, B1_THRESHOLD, B0_NAIVE) with accuracy + throughput columns. Sourced from `run_matrix_c_history.csv`. |
| **T8** Block D compensation | `t8_corrections.csv` | Two-row table: NO_COMP vs WITH_COMP. Sourced from `run_matrix_d_corrections.csv`. |
| **T9** Block E persistent backend | `t9_persistent_backend.csv` | Two-row table: in-memory vs sqlite_wal. Sourced from `persistent_backend_bench.csv` / `persistent_backend_bench_runs.csv` (per-repeat raw). |

## CSVs not directly mapped to current paper tables (supplementary / inlined-in-prose)

| CSV file | Status in current paper |
|----------|-------------------------|
| `t3_fault_tolerance.csv` | Was paper T5 in earlier revision. Removed as a standalone table; content is now inlined as a prose paragraph in Block A Results. The CSV is retained as the canonical fault-tolerance record. |
| `t4_ablation.csv` | Was paper T4 in earlier revision. Removed as a standalone table; key numbers (ABL1 5x-storm commit inflation 1452→7262, deferred queue 458→2220, ABL2 committed 1843, Def. corr = 0) are inlined as prose in Block A Results. CSV retained as canonical ablation record. |
| `t5_fcr_delta.csv` | Per-fault-mode FCR reduction percentages. Referenced indirectly via T3 reduction column and prose. |
| `t2b_temporal_consistency.csv` | Per-arm Temporal Consistency under late-arrival. Now folded into merged paper T1 TC column. |
| `stats_summary.csv` | Mann-Whitney U + Cliff's δ for all primary comparisons. Cited inline as "Mann-Whitney p < 2×10⁻⁴, Cliff's δ = -1.000". |
| `t7_llm_validation.csv`, `t7_persistent_backend.csv` | Cross-validation artifacts from earlier revisions. Not referenced in current paper. |
| `run_llm_validation*.csv` | LLM validation runs (auxiliary, not in main paper). |

## Raw per-seed data

| CSV file | Block |
|----------|-------|
| `run_matrix_a.csv` | Block A (5 arms × 6 fault modes × 4 CF × 10 seeds = 1200 runs) |
| `run_matrix_b.csv` | Block B (4 arms × 2 fault modes × 10 seeds = 80 runs) |
| `run_matrix_c_history.csv` | Block C (5 arms × 10 seeds = 50 runs) |
| `run_matrix_d_corrections.csv` | Block D (2 arms × 10 seeds = 20 runs) |
| `run_matrix_e_adjudication.csv` | Block E adjudication (auxiliary) |
| `persistent_backend_bench_runs.csv` | Block E (per-repeat: 2 backends × 3 repeats = 6 rows) |
| `persistent_backend_bench.csv` | Block E aggregated mean ± SD |

## NELL data snapshots

| CSV file | SHA-256 prefix (per paper Threats section) | Use |
|----------|--------------------------------------------|-----|
| `nell_beliefs.csv` | (capped 1115 beliefs) `b4713fd5` | Block A oracle ground truth |
| `nell_beliefs_1110.csv`, `nell_beliefs_1110_sr50r0.csv` | `6556c554` | Block C/D snapshot at iteration 1110 |
| `nell_beliefs_1115_sr50r0.csv` | `aa149749` | Block C/D snapshot at iteration 1115 |
| `nell_candidates_1110.csv`, `nell_candidates.csv` | `6bddc0b0` | NELL un-promoted candidates (CESV split) used as oracle-incorrect labels |

## Reproducing the aggregated CSVs

```bash
cd code
docker compose run eval  # runs the full matrix, regenerates run_matrix_*.csv
python experiments/aggregate_results.py  # rebuilds the t*_*.csv aggregates
python experiments/compute_stats.py  # rebuilds stats_summary.csv
```

All aggregations are deterministic given the raw `run_matrix_*.csv` inputs.
