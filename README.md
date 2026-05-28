# UAGCP: Uncertainty-Aware Graph Commit Protocol

Reference implementation and reproducibility harness for **"Toward an Uncertainty-Aware Commit Protocol for LLM-Guided Dynamic Knowledge Graph Writes"** (IEEE BigData 2026).

UAGCP is a write-path protocol for knowledge graphs whose candidate triples come from large language model (LLM) extraction pipelines. It routes each candidate through a confidence-gated lane, stamps it with bi-temporal history for idempotent replay, and compensates bad commits non-destructively. The protocol cuts false-commit rate by 79.8 percent against a naive baseline on a 1,200-run NELL evaluation while holding under five non-trivial fault modes.

## Authors

- Umur Inan: Solarity AI, New York, USA (umurinan@gmail.com, ORCID 0009-0005-0041-6502)
- Ata Turhan: Solarity AI, Dallas, USA (ata.turhan@solarityai.com, ORCID 0009-0003-7418-0112)

## What this repository contains

| Path | Purpose |
|------|---------|
| `src/uagcp/` | Protocol implementation: router, atomic persistence, bi-temporal model, compensator, replay rebuilder, eval harness |
| `experiments/` | Block A through E run matrices, NELL data fetchers, statistical tests, result aggregation |
| `tests/` | Unit and integration tests for every module |
| `results/` | Aggregated CSV outputs from every block, raw NELL snapshots, LLM-validation outputs |
| `docker-compose.yml` | Single-entrypoint reproducibility harness |
| `Dockerfile` | Python 3.11 base image with pinned dependencies |
| `requirements.txt` | Pinned runtime dependencies (NumPy, pandas, matplotlib, seaborn, pytest) |

## Quickstart

The entire evaluation runs inside Docker Compose. No external services are required for the core blocks.

```bash
git clone https://github.com/umur/uagcp-bigdata2026.git
cd uagcp-bigdata2026
docker compose run eval
```

Resource contract: 10 CPU cores, 32 GB RAM (matches the Apple M1 Pro environment used in the paper).

### Targets

| Command | What it runs |
|---------|--------------|
| `docker compose run eval` | Full suite: tests, Blocks A through E, aggregation, statistical tests |
| `docker compose run eval-tests` | Test suite only |
| `docker compose run eval-llm` | Block F LLM validation against a local Ollama (`qwen2.5-coder:7b`) |

Results land in `results/` on the host via a bind mount.

## Reproducing the headline result

Block A on NELL (1,200 runs, 10 seeds, N=2000/run, correct-fraction 0.70):

- False commit rate (FCR): 0.0606 ± 0.0050 for UAGCP versus 0.300 for the naive baseline (79.8 percent reduction)
- Holds under 2x and 5x duplicate storms, crash-restart, partial-write-fail, 20 percent late-arrival
- Routing-path throughput: 75.5k events/s at p95 commit latency 0.0160 ms (in-memory, no I/O)

Full per-block CSVs and the per-table mapping are in `results/README.md`.

## Repository layout

```
code/
├── src/uagcp/                  # Protocol implementation
│   ├── commit_router.py        # Confidence-gated lane routing
│   ├── atomic_persistence.py   # Single-writer log + outbox
│   ├── temporal_compensator.py # Non-destructive late-contradiction handler
│   ├── replay_rebuilder.py     # Content-addressed idempotent replay
│   ├── history_view.py         # Bi-temporal queries
│   ├── nell_loader.py          # NELL ESV/CESV split
│   ├── nell_workloads.py       # Workload generators
│   └── eval_harness.py         # Per-run driver
├── experiments/
│   ├── run_matrix.py           # Blocks A and B
│   ├── run_nell_history_matrix.py    # Block C
│   ├── run_nell_correction_matrix.py # Block D
│   ├── bench_persistent_backend.py   # Block E
│   ├── run_llm_validation.py   # Block F
│   ├── aggregate_results.py    # Per-table CSV generation
│   └── compute_stats.py        # Mann-Whitney, Cliff's delta
├── tests/                      # pytest suite
├── results/                    # Aggregated outputs
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Citing

If this work informs your research, please cite the paper:

```bibtex
@inproceedings{inan2026uagcp,
  title     = {Toward an Uncertainty-Aware Commit Protocol for LLM-Guided Dynamic Knowledge Graph Writes},
  author    = {Inan, Umur and Turhan, Ata},
  booktitle = {IEEE International Conference on Big Data},
  year      = {2026}
}
```

## License

MIT License. See `LICENSE`.
