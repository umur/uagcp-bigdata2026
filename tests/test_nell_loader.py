"""
Tests for NellLoader — loads ESV + CESV files and produces a mixed
LabeledMutation stream with oracle labels.
"""
from pathlib import Path
import pytest
from src.uagcp.nell_loader import NellLoader

BELIEFS_CSV    = Path("results/nell_beliefs.csv")
CANDIDATES_CSV = Path("results/nell_candidates.csv")


@pytest.fixture(scope="module")
def loader():
    return NellLoader(beliefs_csv=BELIEFS_CSV, candidates_csv=CANDIDATES_CSV)


class TestNellLoader:
    def test_loader_initialises(self, loader):
        assert loader is not None

    def test_sample_returns_requested_count(self, loader):
        batch = loader.sample(n=1000, seed=1001, correct_fraction=0.70)
        assert len(batch) == 1000

    def test_oracle_fraction_close_to_requested(self, loader):
        batch = loader.sample(n=2000, seed=1001, correct_fraction=0.70)
        correct = sum(1 for m in batch if m.oracle_correct)
        assert 1200 <= correct <= 1600  # 70% ± 20%

    def test_esv_rows_labeled_correct(self, loader):
        batch = loader.sample(n=500, seed=1001, correct_fraction=1.0)
        assert all(m.oracle_correct for m in batch)

    def test_cesv_rows_labeled_incorrect(self, loader):
        batch = loader.sample(n=500, seed=1001, correct_fraction=0.0)
        assert all(not m.oracle_correct for m in batch)

    def test_correct_mutations_have_higher_mean_confidence(self, loader):
        batch = loader.sample(n=2000, seed=1001, correct_fraction=0.5)
        correct_conf = [m.mutation.confidence for m in batch if m.oracle_correct]
        wrong_conf   = [m.mutation.confidence for m in batch if not m.oracle_correct]
        assert sum(correct_conf)/len(correct_conf) > sum(wrong_conf)/len(wrong_conf)

    def test_all_confidences_in_unit_interval(self, loader):
        batch = loader.sample(n=500, seed=1001, correct_fraction=0.7)
        for lm in batch:
            assert 0.0 < lm.mutation.confidence < 1.0

    def test_uncertainty_width_positive(self, loader):
        batch = loader.sample(n=500, seed=1001, correct_fraction=0.7)
        for lm in batch:
            assert lm.mutation.uncertainty_width > 0

    def test_mutation_ids_unique_within_sample(self, loader):
        batch = loader.sample(n=500, seed=1001, correct_fraction=0.7)
        ids = [lm.mutation.mutation_id for lm in batch]
        assert len(set(ids)) == 500

    def test_same_seed_produces_identical_sample(self, loader):
        b1 = loader.sample(n=200, seed=42, correct_fraction=0.7)
        b2 = loader.sample(n=200, seed=42, correct_fraction=0.7)
        assert [m.mutation.confidence for m in b1] == [m.mutation.confidence for m in b2]

    def test_different_seeds_produce_different_samples(self, loader):
        b1 = loader.sample(n=200, seed=1001, correct_fraction=0.7)
        b2 = loader.sample(n=200, seed=1002, correct_fraction=0.7)
        assert [m.mutation.confidence for m in b1] != [m.mutation.confidence for m in b2]
