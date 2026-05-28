"""
Public-dataset workloads derived from NELL snapshots (no synthetic triple generation).
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from src.uagcp.models import CandidateMutation, Provenance
from src.uagcp.workload import LabeledMutation


@dataclass(frozen=True)
class NellTriple:
    s: str
    r: str
    o: str
    confidence: float
    oracle_correct: bool


class NellSnapshotIndex:
    def __init__(self, beliefs_csv: Path, candidates_csv: Path) -> None:
        self._triples_by_sr: dict[tuple[str, str], list[NellTriple]] = {}
        self._load(beliefs_csv, oracle_correct=True)
        self._load(candidates_csv, oracle_correct=False)

    def _load(self, path: Path, oracle_correct: bool) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                s = row.get("entity", "")
                rel = row.get("relation", "")
                o = row.get("value", "")
                try:
                    conf = float(row.get("confidence", "0"))
                except ValueError:
                    continue
                key = (s, rel)
                self._triples_by_sr.setdefault(key, []).append(
                    NellTriple(s=s, r=rel, o=o, confidence=conf, oracle_correct=oracle_correct)
                )

    def sample_contradiction_stream(
        self,
        seed: int,
        n_pairs: int,
    ) -> list[LabeledMutation]:
        """
        Build a stream containing n_pairs contradiction pairs from public NELL data.

        A contradiction pair is two different objects o1 != o2 for the same (s,r).
        The stream order is [first, second] for each pair, then globally shuffled
        at the pair level to avoid trivial adjacency across unrelated keys.
        """
        rng = random.Random(seed)
        eligible = [
            (sr, vals)
            for sr, vals in self._triples_by_sr.items()
            if len({t.o for t in vals}) >= 2
        ]
        chosen = rng.sample(eligible, k=min(n_pairs, len(eligible)))

        stream: list[LabeledMutation] = []
        for i, ((_s, _r), vals) in enumerate(chosen):
            # Pick two different objects for the same (s,r)
            a = rng.choice(vals)
            b = rng.choice(vals)
            tries = 0
            while b.o == a.o and tries < 10:
                b = rng.choice(vals)
                tries += 1
            if b.o == a.o:
                continue

            for j, t in enumerate([a, b]):
                mid = f"nell_cp_{seed}_{i:05d}_{j}"
                stream.append(
                    LabeledMutation(
                        mutation=CandidateMutation(
                            mutation_id=mid,
                            s=t.s,
                            r=t.r,
                            o=t.o,
                            confidence=float(t.confidence),
                            uncertainty_width=0.0,
                            provenance=Provenance(
                                source_id="nell",
                                model_version="nell-08m",
                                prompt_hash=mid,
                                evidence_refs=[],
                            ),
                        ),
                        oracle_correct=t.oracle_correct,
                    )
                )

        # Shuffle at the pair granularity while preserving within-pair order.
        pairs = [stream[i : i + 2] for i in range(0, len(stream), 2)]
        rng.shuffle(pairs)
        out: list[LabeledMutation] = []
        for p in pairs:
            out.extend(p)
        return out

