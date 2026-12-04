"""V12 baseline-mutation kill-guards for experiment_suggester survivors.

Covers the three surviving sites sampled by the V12 gate (seed derived from
the baseline relative path, max_mutants 6):
- src/aurelius/agent/experiment_suggester.py:581 [break_return]
  `return list(candidates)` -> `return None` in _harvest_from_top_candidates
- src/aurelius/agent/experiment_suggester.py:1021 [arithmetic]
  `abs(p - c)` -> `abs(p + c)` in _pool_normalised_diff
- src/aurelius/agent/experiment_suggester.py:1475 [break_return]
  `return raw_score / (1.0 + raw_score)` -> `return None` in bald_acquisition_score

Each test FAILS on the mutant and PASSES on the clean tree. Deterministic,
no network, no heavy pipeline.
"""
from __future__ import annotations

from unittest import mock

from rdkit import Chem


class TestHarvestEarlyReturnPin:
    def test_empty_pool_returns_empty_list(self):
        from aurelius.agent.experiment_suggester import (
            _harvest_from_top_candidates,
        )

        got = _harvest_from_top_candidates([], top_n=5, max_products=10)
        assert got == []
        assert isinstance(got, list)

    def test_singleton_pool_returns_copy(self):
        from aurelius.agent.experiment_suggester import (
            _harvest_from_top_candidates,
        )

        got = _harvest_from_top_candidates(["CCO"], top_n=5, max_products=10)
        assert got == ["CCO"]
        assert isinstance(got, list)


class TestPoolNormalisedDiffPin:
    def test_identical_arrays_give_zeros(self):
        from aurelius.agent.experiment_suggester import _pool_normalised_diff

        got = _pool_normalised_diff([1.0, 2.0], [1.0, 2.0])
        assert got == [0.0, 0.0]

    def test_spread_signal_exact_ratio(self):
        from aurelius.agent.experiment_suggester import _pool_normalised_diff

        got = _pool_normalised_diff([0.0, 10.0], [1.0, 1.0])
        assert len(got) == 2
        # Clean: diffs [1.0, 9.0] -> [1/9, 1.0]. Mutant (+): [1.0, 11.0].
        assert abs(got[0] - (1.0 / 9.0)) < 1e-9
        assert abs(got[1] - 1.0) < 1e-12


class TestBaldNormalisationPin:
    def test_bald_returns_normalised_std(self):
        import aurelius.scoring.oracle.mlx_surrogate as mlx
        from aurelius.agent.experiment_suggester import bald_acquisition_score

        mol = Chem.MolFromSmiles("CCO")
        assert mol is not None
        with mock.patch.object(
            mlx, "predict_deltas_batch_mlx", return_value=(None, [0.5])
        ):
            score = bald_acquisition_score(mol, object())
        assert isinstance(score, float)
        assert abs(score - (0.5 / 1.5)) < 1e-12
        assert 0.0 < score < 1.0
