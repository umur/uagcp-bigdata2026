"""
Synthetic workload generator with oracle labels.
Produces CandidateMutation streams where ground truth (oracle_correct) is
known at generation time, enabling FalseCommitRate and ContradictionPropagation
computation without a real LLM.

Confidence distribution design:
  - Correct mutations:   Beta(8, 2)  → mean ≈ 0.80, concentrated high
  - Incorrect mutations: Beta(2, 5)  → mean ≈ 0.29, concentrated low
  - Uncertain mutations: Beta(4, 4)  → mean ≈ 0.50, near threshold
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from src.uagcp.models import CandidateMutation, Provenance


@dataclass
class LabeledMutation:
    mutation: CandidateMutation
    oracle_correct: bool
    contradicts_mutation_id: Optional[str] = None  # set for late contradiction events
    valid_time: Optional[datetime] = None           # set for late-arriving events


@dataclass(frozen=True)
class HistoryQuery:
    s: str
    r: str
    query_valid_time: datetime
    expected_o: str


class WorkloadGenerator:
    def __init__(
        self,
        seed: int,
        n_mutations: int,
        correct_fraction: float = 0.70,
        contradiction_fraction: float = 0.0,
    ) -> None:
        self._rng = random.Random(seed)
        self.n_mutations = n_mutations
        self.correct_fraction = correct_fraction
        self.contradiction_fraction = contradiction_fraction

    def generate(self) -> list[LabeledMutation]:
        result: list[LabeledMutation] = []
        committed_ids: list[str] = []
        committed_sro: dict[str, tuple[str, str, str]] = {}

        for i in range(self.n_mutations):
            oracle_correct = self._rng.random() < self.correct_fraction
            confidence = self._sample_confidence(oracle_correct)
            uncertainty_width = max(0.01, (1.0 - confidence) * 0.4 + self._rng.gauss(0, 0.02))
            mutation_id = f"m{i:05d}"

            s = f"E{i % 50}"
            r = "relatedTo"
            o = f"E{(i + 1) % 50}"

            # When contradicting a prior mutation, reuse its (s, r) with a new o
            contradicts = None
            if committed_ids and self._rng.random() < self.contradiction_fraction:
                contradicts = self._rng.choice(committed_ids)
                orig_s, orig_r, _ = committed_sro[contradicts]
                s, r = orig_s, orig_r
                o = f"CONTRA{i}"  # guaranteed different from any E{k} value

            mutation = CandidateMutation(
                mutation_id=mutation_id,
                s=s,
                r=r,
                o=o,
                confidence=min(1.0, max(0.0, confidence)),
                uncertainty_width=min(1.0, max(0.01, uncertainty_width)),
                provenance=Provenance(
                    source_id="synthetic",
                    model_version="sim-v1",
                    prompt_hash=f"ph{i:05d}",
                    evidence_refs=[f"evt{i:05d}"],
                ),
            )

            result.append(LabeledMutation(
                mutation=mutation,
                oracle_correct=oracle_correct,
                contradicts_mutation_id=contradicts,
            ))
            committed_ids.append(mutation_id)
            committed_sro[mutation_id] = (s, r, o)

        return result

    def _sample_confidence(self, oracle_correct: bool) -> float:
        if oracle_correct:
            return self._beta(8, 2)
        return self._beta(2, 5)

    def _beta(self, alpha: float, beta: float) -> float:
        # Python's random.betavariate
        return self._rng.betavariate(alpha, beta)
