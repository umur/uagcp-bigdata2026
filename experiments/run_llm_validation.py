"""
Block C: LLM Validation Experiment.

Scores 200 NELL triples (100 ESV beliefs + 100 CESV candidates) using
qwen2.5-coder:7b via Ollama, replaces NELL confidence with LLM confidence,
runs UAGCP and B0_NAIVE, compares FCR to NELL-proxy baseline.

Outputs:
  results/run_llm_validation.csv   — per-triple detail
  results/t7_llm_validation.csv    — summary table (T7)
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uagcp.atomic_persistence import AtomicPersistence, DuplicateKeyError
from src.uagcp.commit_router import CommitRouter
from src.uagcp.eval_harness import EvalHarness, FaultMode, Scenario, TrafficRegime
from src.uagcp.models import CandidateMutation, Policy, PreparedCommit, CommitLane, Provenance
from src.uagcp.nell_loader import NellLoader, _load_csv, _row_to_mutation
from src.uagcp.workload import LabeledMutation

RESULTS_DIR    = Path(__file__).parent.parent / "results"
BELIEFS_CSV    = RESULTS_DIR / "nell_beliefs.csv"
CANDIDATES_CSV = RESULTS_DIR / "nell_candidates.csv"

POLICY         = Policy(tau_l=0.4, tau_h=0.8, delta_w=0.2)
OLLAMA_URL     = "http://localhost:11434/api/generate"
OLLAMA_MODEL   = "qwen2.5-coder:7b"
FALLBACK_CONF  = 0.5
N_SAMPLE       = 200   # 100 beliefs + 100 candidates
# Multiple seeds for robust LLM validation. Seed 42 is the primary seed
# (results already cached in run_llm_validation.csv). Seeds 43–44 require
# Ollama to be running. Use --force to run all seeds from scratch.
SEEDS_LLM      = [42, 43, 44]


# ---------------------------------------------------------------------------
# Prompt utilities
# ---------------------------------------------------------------------------

def build_prompt(entity: str, relation: str, value: str) -> str:
    return (
        f"Rate the confidence (0.0 to 1.0) that this is a true fact: "
        f'"{entity}" {relation} "{value}". '
        f"Output a single float between 0.0 and 1.0 and nothing else."
    )


def parse_float_response(text: str, fallback: float = FALLBACK_CONF) -> float:
    text = text.strip()
    # Try direct parse first
    try:
        v = float(text)
        # If value looks like percentage (e.g. 95 → 0.95)
        if v > 1.0:
            v = v / 100.0
        return max(0.0, min(1.0, v))
    except ValueError:
        pass
    # Scan for first float-looking token in the text
    matches = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    for m in matches:
        try:
            v = float(m)
            if v > 1.0:
                v = v / 100.0
            return max(0.0, min(1.0, v))
        except ValueError:
            continue
    return fallback


def extract_triple_text(row: dict) -> tuple[str, str, str]:
    entity_name = _extract_readable_label(
        row.get("entity_label", ""), row.get("entity", "")
    )
    value_name = _extract_readable_label(
        row.get("value_label", ""), row.get("value", "")
    )
    relation_raw = row.get("relation", "")
    # Strip NELL prefix: "concept:companyceo" → "companyceo", "candidate:concept:X" → "X"
    relation_clean = re.sub(r"^(candidate:)?concept:", "", relation_raw)
    return entity_name, relation_clean, value_name


def _extract_readable_label(label_field: str, fallback_uri: str) -> str:
    # entity_label/value_label may be: quoted strings like '"Intuit" "INTUIT"'
    # or NELL internal metadata strings starting with "MBL-"
    if label_field.startswith("MBL-") or not label_field.strip():
        # Fall back to last component of NELL URI
        return fallback_uri.split(":")[-1].replace("_", " ")
    # Extract first quoted token
    m = re.search(r'"([^"]+)"', label_field)
    if m:
        return m.group(1)
    return label_field.split()[0] if label_field.split() else fallback_uri.split(":")[-1]


# ---------------------------------------------------------------------------
# Ollama scorer
# ---------------------------------------------------------------------------

@dataclass
class ScoredTriple:
    triple_id: str
    entity: str
    relation: str
    value: str
    nell_confidence: float
    llm_confidence: float
    oracle_correct: bool
    token_count: int
    fallback_used: bool


def call_ollama(prompt: str, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL) -> tuple[str, int]:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 16},
    }).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    text = data.get("response", "")
    tokens = data.get("eval_count", 0) + data.get("prompt_eval_count", 0)
    return text, tokens


def score_triples(
    correct_rows: list[dict],
    incorrect_rows: list[dict],
    seed: int = 42,
    model: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> list[ScoredTriple]:
    import random
    results: list[ScoredTriple] = []
    all_labeled = [(r, True) for r in correct_rows] + [(r, False) for r in incorrect_rows]
    total = len(all_labeled)

    rng_jitter = random.Random(seed + 99)  # deterministic jitter matching NellLoader
    for i, (row, oracle_correct) in enumerate(all_labeled):
        entity, relation, value = extract_triple_text(row)
        prompt = build_prompt(entity, relation, value)
        base_conf = float(row.get("confidence", 0.5))
        nell_conf = max(0.001, min(0.999, base_conf + rng_jitter.gauss(0, 0.02)))

        fallback_used = False
        try:
            raw_text, tokens = call_ollama(prompt, model=model, url=ollama_url)
            llm_conf = parse_float_response(raw_text)
            if raw_text.strip() == "" or re.fullmatch(r"[\s]*", raw_text):
                llm_conf = FALLBACK_CONF
                fallback_used = True
        except Exception:
            llm_conf = FALLBACK_CONF
            tokens = 0
            fallback_used = True

        results.append(ScoredTriple(
            triple_id=f"t{i:04d}",
            entity=entity,
            relation=relation,
            value=value,
            nell_confidence=nell_conf,
            llm_confidence=llm_conf,
            oracle_correct=oracle_correct,
            token_count=tokens,
            fallback_used=fallback_used,
        ))
        label = "C" if oracle_correct else "W"
        fb = " [FALLBACK]" if fallback_used else ""
        print(
            f"  [{i+1:3d}/{total}] {label}  NELL={nell_conf:.3f}  "
            f"LLM={llm_conf:.3f}  {entity[:25]:<25}{fb}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Run through UAGCP and B0_NAIVE
# ---------------------------------------------------------------------------

def _make_labeled(scored: ScoredTriple, use_llm_conf: bool) -> LabeledMutation:
    conf = scored.llm_confidence if use_llm_conf else scored.nell_confidence
    uncertainty_width = max(0.01, (1.0 - conf) * 0.4)
    mut = CandidateMutation(
        mutation_id=scored.triple_id,
        s=scored.entity,
        r=scored.relation,
        o=scored.value,
        confidence=conf,
        uncertainty_width=uncertainty_width,
        provenance=Provenance(
            source_id="nell_llm",
            model_version=OLLAMA_MODEL,
            prompt_hash=scored.triple_id,
            evidence_refs=[],
        ),
    )
    return LabeledMutation(mutation=mut, oracle_correct=scored.oracle_correct)


def run_arm(scored_triples: list[ScoredTriple], arm: str, use_llm_conf: bool,
            seed: int = 42) -> dict:
    labeled = [_make_labeled(s, use_llm_conf) for s in scored_triples]
    scenario = Scenario(arm=arm, fault_mode=FaultMode.NONE,
                        traffic_regime=TrafficRegime.STEADY, lateness_level="low")
    harness = EvalHarness(policy=POLICY, seed=seed)
    result = harness.run_labeled(scenario, labeled)
    return {
        "arm": arm,
        "conf_source": "llm" if use_llm_conf else "nell",
        "seed": seed,
        "n_triples": len(scored_triples),
        "fcr": round(result.false_commit_rate, 6),
        "committed": result.committed_count,
        "deferred": result.deferred_count,
        "aborted": result.aborted_count,
    }


# ---------------------------------------------------------------------------
# Recompute summary from existing CSV (no Ollama calls)
# ---------------------------------------------------------------------------

def recompute_summary_from_csv(detail_path: Path, seed: int = 42) -> list[ScoredTriple]:
    """Read saved CSV and apply jitter to nell_confidence for apples-to-apples comparison."""
    import random
    rng_jitter = random.Random(seed + 99)
    scored: list[ScoredTriple] = []
    with open(detail_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_nell = float(row["nell_confidence"])
            # Re-apply same jitter used by NellLoader._row_to_mutation
            nell_conf = max(0.001, min(0.999, base_nell + rng_jitter.gauss(0, 0.02)))
            scored.append(ScoredTriple(
                triple_id=row["triple_id"],
                entity=row["entity"],
                relation=row["relation"],
                value=row["value"],
                nell_confidence=nell_conf,
                llm_confidence=float(row["llm_confidence"]),
                oracle_correct=row["oracle_correct"] == "True",
                token_count=int(row["token_count"]),
                fallback_used=row["fallback_used"] == "True",
            ))
    return scored


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import random
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Multi-seed: each seed draws a fresh 200-triple sample and scores it.
    # Seed 42 is loaded from cache if available; seeds 43+ require Ollama.
    all_scored: dict[int, list[ScoredTriple]] = {}
    force = "--force" in sys.argv

    for seed_idx, seed in enumerate(SEEDS_LLM):
        detail_path = RESULTS_DIR / f"run_llm_validation_seed{seed}.csv"
        # Backwards-compatible: seed 42 may be stored without the seed suffix.
        legacy_path = RESULTS_DIR / "run_llm_validation.csv"
        cached_path = legacy_path if (seed == 42 and legacy_path.exists() and not detail_path.exists()) else detail_path

        if cached_path.exists() and not force:
            print(f"[seed={seed}] Detail CSV found — recomputing from cache …", flush=True)
            scored = recompute_summary_from_csv(cached_path, seed=seed)
        else:
            print(f"[seed={seed}] Loading NELL data …", flush=True)
            correct_rows   = _load_csv(BELIEFS_CSV)
            incorrect_rows = _load_csv(CANDIDATES_CSV)
            rng = random.Random(seed)
            sample_correct   = rng.choices(correct_rows,   k=N_SAMPLE // 2)
            sample_incorrect = rng.choices(incorrect_rows, k=N_SAMPLE // 2)

            print(f"[seed={seed}] Scoring {N_SAMPLE} triples with {OLLAMA_MODEL} …", flush=True)
            t0 = time.time()
            scored = score_triples(sample_correct, sample_incorrect, seed=seed)
            elapsed = time.time() - t0
            fallback_count = sum(1 for s in scored if s.fallback_used)
            print(f"[seed={seed}] Done in {elapsed:.1f}s. Fallbacks: {fallback_count}/{N_SAMPLE}")

            with open(detail_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "triple_id", "entity", "relation", "value",
                    "nell_confidence", "llm_confidence", "oracle_correct",
                    "token_count", "fallback_used",
                ])
                for s in scored:
                    w.writerow([
                        s.triple_id, s.entity, s.relation, s.value,
                        s.nell_confidence, s.llm_confidence, s.oracle_correct,
                        s.token_count, s.fallback_used,
                    ])
            print(f"[seed={seed}] Detail CSV → {detail_path}")

        all_scored[seed] = scored

    # Summary rows (T7): per-seed per-arm per-conf-source
    summary_rows: list[dict] = []
    for seed, scored in all_scored.items():
        token_counts  = sorted(s.token_count for s in scored)
        token_p50 = token_counts[len(token_counts) // 2]
        token_p95 = token_counts[int(len(token_counts) * 0.95)]
        fallback_count = sum(1 for s in scored if s.fallback_used)

        for arm in ("UAGCP", "B0_NAIVE"):
            for use_llm in (True, False):
                row = run_arm(scored, arm, use_llm_conf=use_llm, seed=seed)
                row["token_p50"]      = token_p50
                row["token_p95"]      = token_p95
                row["fallback_count"] = fallback_count
                summary_rows.append(row)
                tag = "LLM" if use_llm else "NELL"
                print(f"  seed={seed}  {arm:<22} [{tag}]  FCR={row['fcr']:.6f}  "
                      f"committed={row['committed']}  deferred={row['deferred']}")

    summary_path = RESULTS_DIR / "t7_llm_validation.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Summary CSV → {summary_path}")


if __name__ == "__main__":
    main()
