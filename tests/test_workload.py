"""
Tests for WorkloadGenerator — synthetic mutation stream with oracle labels.
"""
import pytest
from src.uagcp.workload import WorkloadGenerator, LabeledMutation


class TestWorkloadGenerator:
    def test_generates_requested_count(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=100,
                               correct_fraction=0.7)
        batch = wg.generate()
        assert len(batch) == 100

    def test_oracle_fraction_approximately_correct(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=1000,
                               correct_fraction=0.7)
        batch = wg.generate()
        correct_count = sum(1 for m in batch if m.oracle_correct)
        assert 600 <= correct_count <= 800  # ~70% ± 10%

    def test_correct_mutations_have_higher_mean_confidence(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=500,
                               correct_fraction=0.5)
        batch = wg.generate()
        correct_conf = [m.mutation.confidence for m in batch if m.oracle_correct]
        wrong_conf = [m.mutation.confidence for m in batch if not m.oracle_correct]
        assert sum(correct_conf) / len(correct_conf) > sum(wrong_conf) / len(wrong_conf)

    def test_all_confidences_in_unit_interval(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=200,
                               correct_fraction=0.7)
        batch = wg.generate()
        for lm in batch:
            assert 0.0 <= lm.mutation.confidence <= 1.0

    def test_mutation_ids_are_unique(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=100,
                               correct_fraction=0.7)
        batch = wg.generate()
        ids = [lm.mutation.mutation_id for lm in batch]
        assert len(set(ids)) == 100

    def test_same_seed_produces_same_stream(self):
        batch1 = WorkloadGenerator(seed=42, n_mutations=50, correct_fraction=0.7).generate()
        batch2 = WorkloadGenerator(seed=42, n_mutations=50, correct_fraction=0.7).generate()
        confs1 = [m.mutation.confidence for m in batch1]
        confs2 = [m.mutation.confidence for m in batch2]
        assert confs1 == confs2

    def test_different_seeds_produce_different_streams(self):
        batch1 = WorkloadGenerator(seed=1001, n_mutations=50, correct_fraction=0.7).generate()
        batch2 = WorkloadGenerator(seed=1002, n_mutations=50, correct_fraction=0.7).generate()
        confs1 = [m.mutation.confidence for m in batch1]
        confs2 = [m.mutation.confidence for m in batch2]
        assert confs1 != confs2

    def test_labeled_mutation_carries_oracle_label(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=10, correct_fraction=1.0)
        batch = wg.generate()
        assert all(lm.oracle_correct for lm in batch)

    def test_contradiction_pairs_flagged(self):
        wg = WorkloadGenerator(seed=1001, n_mutations=100,
                               correct_fraction=0.7,
                               contradiction_fraction=0.1)
        batch = wg.generate()
        contradictions = [lm for lm in batch if lm.contradicts_mutation_id is not None]
        assert len(contradictions) > 0

    def test_contradicting_mutations_share_s_r_but_differ_on_o(self):
        """Contradicting mutations must use same (s, r) as original but different o."""
        wg = WorkloadGenerator(seed=1001, n_mutations=200,
                               correct_fraction=0.7,
                               contradiction_fraction=0.2)
        batch = wg.generate()
        id_map = {lm.mutation.mutation_id: lm.mutation for lm in batch}
        contradictions = [lm for lm in batch if lm.contradicts_mutation_id is not None]
        assert len(contradictions) > 0
        for lm in contradictions:
            orig = id_map[lm.contradicts_mutation_id]
            assert lm.mutation.s == orig.s, "contradicting mutation must share s"
            assert lm.mutation.r == orig.r, "contradicting mutation must share r"
            assert lm.mutation.o != orig.o, "contradicting mutation must differ on o"
