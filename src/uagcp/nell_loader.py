"""
Loads NELL ESV (beliefs) and CESV (candidates) CSVs and produces a
LabeledMutation stream with oracle labels.

ESV rows  → oracle_correct=True  (promoted beliefs, conf ~0.9–1.0)
CESV rows → oracle_correct=False (candidates not promoted, conf ~0.5–0.8)

NELL provides confidence but does not provide uncertainty intervals; for protocol runs
we treat uncertainty_width as 0.0 (width gate disabled) to avoid introducing
synthetic uncertainty fields.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from src.uagcp.models import CandidateMutation, Provenance
from src.uagcp.workload import LabeledMutation


class NellLoader:
    def __init__(self, beliefs_csv: Path, candidates_csv: Path) -> None:
        self._correct = _load_csv(beliefs_csv)
        self._incorrect = _load_csv(candidates_csv)

    def sample(
        self,
        n: int,
        seed: int,
        correct_fraction: float,
    ) -> list[LabeledMutation]:
        rng = random.Random(seed)
        n_correct = round(n * correct_fraction)
        n_incorrect = n - n_correct

        correct_rows = rng.choices(self._correct, k=n_correct)
        incorrect_rows = rng.choices(self._incorrect, k=n_incorrect)

        result: list[LabeledMutation] = []
        for i, row in enumerate(correct_rows):
            mid = f"nell_c_{seed}_{i}"
            result.append(LabeledMutation(
                mutation=_row_to_mutation(row, mid),
                oracle_correct=True,
            ))
        for i, row in enumerate(incorrect_rows):
            mid = f"nell_w_{seed}_{i}"
            result.append(LabeledMutation(
                mutation=_row_to_mutation(row, mid),
                oracle_correct=False,
            ))

        rng.shuffle(result)
        return result


def _load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row_to_mutation(row: dict, mutation_id: str) -> CandidateMutation:
    confidence = float(row["confidence"])
    # NELL provides no uncertainty interval; use a small constant width so the
    # width gate is effectively disabled without fabricating per-example widths.
    uncertainty_width = 0.01

    return CandidateMutation(
        mutation_id=mutation_id,
        s=row.get("entity", ""),
        r=row.get("relation", ""),
        o=row.get("value", ""),
        confidence=confidence,
        uncertainty_width=uncertainty_width,
        provenance=Provenance(
            source_id="nell",
            model_version="nell-08m",
            prompt_hash=mutation_id,
            evidence_refs=[],
        ),
    )
