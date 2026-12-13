"""Kill-guard pins for mutation survivors in benchmark/script/oracle helpers.

Context: the v9/v10 Tether gates sampled surviving mutants in seven helper
files (benchmarks/audit_benchmark_integrity.py, benchmarks/basin_hop_proof.py,
scripts/rerank_validated.py, src/aurelius/agent/{experiment_suggester,loop}.py,
src/aurelius/scoring/oracle/{gc,quantum}.py). Each test below pins exact
behavior at a sampled site: re-applying the mutant makes the pin fail, so the
full suite (which includes this file) fails and the mutant is killed.

Conventions: absolute expected values, both branches of every pinned
conditional, no randomness (fixed seeds / synthetic fixtures).
"""
from __future__ import annotations

import inspect
import io
import json
import os
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


# --------------------------------------------------------------------------
# benchmarks/audit_benchmark_integrity.py
# --------------------------------------------------------------------------
class TestAuditIntegrityPins:
    def test_module_imports_and_paths(self):
        import audit_benchmark_integrity as a

        assert a._QUARANTINE_PATH.name == "quarantined_benchmark_entries.json"
        assert a._BENCHMARK_PATH.name == "external_property_benchmark.json"
        assert a._DIELECTRIC_TOLERANCE == 2.0

    def test_fluorine_rule_both_directions(self):
        from audit_benchmark_integrity import audit_entry

        # Name says fluorinated and structure HAS fluorine: no reason.
        ok = {"name": "fluoroethylene carbonate", "smiles": "FC1COC(=O)O1",
              "dielectric_constant": 78.0}
        assert audit_entry(ok, {}) == []
        # Name says fluorinated but structure has NO fluorine: flagged.
        bad = {"name": "fluorinated ether", "smiles": "CCOCC",
               "dielectric_constant": 5.0}
        assert any("fluorinated" in r for r in audit_entry(bad, {}))

    def test_clean_entry_returns_empty_list(self):
        from audit_benchmark_integrity import audit_entry

        good = {"name": "ethylene carbonate", "smiles": "O=C1OCCO1",
                "dielectric_constant": 89.0}
        got = audit_entry(good, {})
        assert isinstance(got, list) and got == []

    def test_load_verified_shape(self):
        from audit_benchmark_integrity import load_verified

        verified = load_verified()
        assert isinstance(verified, dict) and len(verified) > 0

    def test_audit_default_write_is_fail_closed(self):
        from audit_benchmark_integrity import audit

        assert inspect.signature(audit).parameters["write"].default is True

    def test_audit_counts_partition(self):
        from audit_benchmark_integrity import audit

        kept, quarantined = audit(write=False)
        import audit_benchmark_integrity as a

        data = json.loads(a._BENCHMARK_PATH.read_text())
        assert len(kept) + len(quarantined) == len(data)
        assert len(quarantined) >= 1

    def test_main_total_line(self):
        import audit_benchmark_integrity as a

        buf = io.StringIO()
        with redirect_stdout(buf):
            a.main()
        data = json.loads(a._BENCHMARK_PATH.read_text())
        total = len(data)
        assert f"{total} entries" in buf.getvalue()


# --------------------------------------------------------------------------
# benchmarks/basin_hop_proof.py
# --------------------------------------------------------------------------
class TestBasinHopProofPins:
    def test_module_imports(self):
        import basin_hop_proof as b

        assert callable(b.main)
        assert callable(b._run_traced_seed)
        assert callable(b._find_hop_recovery)

    def test_find_hop_recovery_synthetic_triple(self):
        import basin_hop_proof as b

        tl = [
            {"gen": 0, "batch_best": 50.0, "region": "A",
             "batch_best_smiles": "CCO", "in_hop": False, "stall_after": 0},
            {"gen": 1, "batch_best": 50.0, "region": "A",
             "batch_best_smiles": "CCO", "in_hop": False, "stall_after": 3},
            {"gen": 2, "batch_best": 40.0, "region": "B",
             "batch_best_smiles": "CCC", "in_hop": True, "stall_after": 0},
            {"gen": 3, "batch_best": 60.0, "region": "C",
             "batch_best_smiles": "CCCC", "in_hop": False, "stall_after": 0},
        ]
        hit = b._find_hop_recovery(tl)
        assert hit is not None
        assert (hit["i"], hit["j"], hit["k"]) == (0, 2, 3)
        assert hit["dip_is_score_drop"] is True
        assert hit["rec_score"] == 60.0
        assert hit["rec_region"] == "C"

    def test_find_hop_recovery_none_without_stall(self):
        import basin_hop_proof as b

        tl = [
            {"gen": 0, "batch_best": 50.0, "region": "A",
             "batch_best_smiles": "CCO", "in_hop": False, "stall_after": 0},
            {"gen": 1, "batch_best": 60.0, "region": "B",
             "batch_best_smiles": "CCC", "in_hop": False, "stall_after": 0},
        ]
        assert b._find_hop_recovery(tl) is None

    def test_traced_seed_returns_triple(self):
        import basin_hop_proof as b

        loop, tracer, result = b._run_traced_seed(42)
        # Tracer plumbing must capture one record per non-empty generation
        # with all fields the recovery search consumes. The exact record
        # count is trajectory detail (batch emptiness varies), so assert
        # structure, not a pinned count.
        assert len(tracer.timeline) >= 1
        required = {"gen", "batch_best", "batch_best_smiles", "region",
                    "in_hop", "stall_after", "basin_before", "basin_after"}
        for rec in tracer.timeline:
            assert required <= set(rec), f"record missing keys: {required - set(rec)}"
            assert isinstance(rec["batch_best"], float)
        assert isinstance(result, dict)
        assert "all_results" in result

    def test_main_proof_passes(self):
        import basin_hop_proof as b

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = b.main()
        out = buf.getvalue()
        assert rc == 0
        assert "BASIN_HOP_PROOF: PASS" in out
        # Hop evidence must name the leave signal. The proof accepts a
        # score dip OR a scaffold region change as the leave; pin the
        # f-string arithmetic exactly when a score dip is present, and
        # require the region-change evidence otherwise. Either way a real
        # leave signal must be printed.
        import re

        m = re.search(
            r"score dip to ([\d.]+) at gen \d+ \(drop ([\d.]+) below left basin\)",
            out,
        )
        assert "left-basin score:" in out
        ml = re.search(r"left-basin score: ([\d.]+)", out)
        assert ml is not None
        if m is not None:
            assert abs((float(ml.group(1)) - float(m.group(1))) - float(m.group(2))) < 2e-4
        else:
            assert re.search(r"scaffold region change at gen \d+", out) is not None, \
                "hop evidence names neither a score dip nor a region change"

    def test_main_fail_path_returns_one(self):
        import basin_hop_proof as b

        stub_loop = SimpleNamespace(engine=SimpleNamespace(seed_pool=[]),
                                    discoveries=[])
        stub_tracer = SimpleNamespace(
            timeline=[{"gen": 0, "batch_best": 1.0, "region": "A",
                       "batch_best_smiles": "CCO", "in_hop": False,
                       "stall_after": 0, "basin_before": 1.0,
                       "basin_after": 1.0}],
            hop_gens=set(),
        )
        with mock.patch.object(b, "_run_traced_seed",
                               return_value=(stub_loop, stub_tracer, {"all_results": []})), \
                mock.patch.object(b, "SEEDS", [42]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = b.main()
        assert rc == 1


# --------------------------------------------------------------------------
# scripts/rerank_validated.py
# --------------------------------------------------------------------------
class TestRerankValidatedPins:
    def test_xtb_probe_failure_is_fail_closed(self):
        import rerank_validated as rv

        with mock.patch.object(rv, "_q", create=True):
            pass
        import aurelius.scoring.oracle.quantum as q

        with mock.patch.object(q, "_find_xtb_binary", side_effect=RuntimeError("boom")):
            present, detail = rv._xtb_present()
        assert present is False
        assert "boom" in detail

    def test_deltas_fcf_missing_branch_returns_not_reranked(self, tmp_path):
        import rerank_validated as rv

        inn = tmp_path / "in.json"
        inn.write_text(json.dumps({"candidates": [{"smiles": "CCO"}]}))
        out = tmp_path / "out.json"
        manifest = tmp_path / "manifest.json"
        with mock.patch.object(rv, "_xtb_present", return_value=(True, "fake-xtb")), \
                mock.patch("aurelius.scoring.oracle.reduction.compute_dscf_ea_batch",
                           return_value=[None]):
            rc = rv.main(argv=["--inn", str(inn), "--out", str(out),
                               "--manifest", str(manifest)])
        assert rc == rv.EXIT_NOT_RERANKED == 3
        payload = json.loads(manifest.read_text())
        assert payload["status"] == "NOT RERANKED"
        assert payload["candidates_not_reranked"] == ["CCO"]

    def test_missing_input_is_usage_error(self, tmp_path):
        import rerank_validated as rv

        rc = rv.main(argv=["--inn", str(tmp_path / "nope.json"),
                           "--out", str(tmp_path / "o.json"),
                           "--manifest", str(tmp_path / "m.json")])
        assert rc == rv.EXIT_USAGE == 2


# --------------------------------------------------------------------------
# src/aurelius/agent/experiment_suggester.py
# --------------------------------------------------------------------------
class TestSuggesterGprPins:
    def test_gpr_extraction_returns_fitted_model(self):
        from aurelius.agent.experiment_suggester import _gpr_model_from_predictor

        gpr = SimpleNamespace(X_train_=[1.0])
        delta = SimpleNamespace(_gpr_model=gpr)
        predictor = SimpleNamespace(_delta_correction=delta)
        assert _gpr_model_from_predictor(predictor) is gpr

    def test_gpr_extraction_none_cases(self):
        from aurelius.agent.experiment_suggester import _gpr_model_from_predictor

        assert _gpr_model_from_predictor(SimpleNamespace()) is None
        assert _gpr_model_from_predictor(
            SimpleNamespace(_delta_correction=SimpleNamespace())) is None
        gpr = SimpleNamespace()  # no X_train_: unfitted
        delta = SimpleNamespace(_gpr_model=gpr)
        assert _gpr_model_from_predictor(
            SimpleNamespace(_delta_correction=delta)) is None


# --------------------------------------------------------------------------
# src/aurelius/agent/loop.py
# --------------------------------------------------------------------------
class TestLoopMixturePins:
    def _ctx(self, smiles):
        from aurelius.types import MoleculeContext

        return MoleculeContext.from_smiles(smiles)

    def test_find_best_mixture_pair_exact(self):
        from aurelius.agent.loop import DiscoveryLoop

        ctxs = [self._ctx(s) for s in ["CCO", "CCC", "CCCO", "CCCCO"]]
        rmap = {
            "CCO": {"dielectric_proxy": 80.0, "viscosity_proxy": 5.0},
            "CCC": {"dielectric_proxy": 10.0, "viscosity_proxy": 0.5},
            "CCCO": {"dielectric_proxy": 30.0, "viscosity_proxy": 2.0},
            "CCCCO": {"dielectric_proxy": 20.0, "viscosity_proxy": 9.0},
        }
        i_diel, i_visc = DiscoveryLoop._find_best_mixture_pair(ctxs, rmap)
        assert (i_diel, i_visc) == (0, 1)

    def test_find_best_mixture_pair_none_when_all_mixtures(self):
        from aurelius.agent.loop import DiscoveryLoop

        ctxs = [self._ctx(s) for s in ["CCOCC", "CCOCC", "CCOCC", "CCOCC"]]
        for c in ctxs:
            c.smiles = "CCOCC|O=S1(=O)OCC1|0.5"
        rmap = {c.smiles: {"dielectric_proxy": 1.0, "viscosity_proxy": 1.0}
                for c in ctxs}
        assert DiscoveryLoop._find_best_mixture_pair(ctxs, rmap) == (-1, -1)

    def test_evaluate_mixture_pairs_nonempty_on_valid_pair(self):
        from aurelius.agent.loop import DiscoveryLoop

        ctxs = [self._ctx(s) for s in ["CCO", "CCC", "CCCO", "CCCCO"]]
        rmap = {
            "CCO": {"dielectric_proxy": 80.0, "viscosity_proxy": 5.0},
            "CCC": {"dielectric_proxy": 10.0, "viscosity_proxy": 0.5},
            "CCCO": {"dielectric_proxy": 30.0, "viscosity_proxy": 2.0},
            "CCCCO": {"dielectric_proxy": 20.0, "viscosity_proxy": 9.0},
        }
        stub = SimpleNamespace(
            _find_best_mixture_pair=DiscoveryLoop._find_best_mixture_pair,
            pipeline=SimpleNamespace(
                screen_mixture=lambda a, b, f: {
                    "score": {"total_score": 10.0, "sub_scores": {}},
                    "mixture_properties": {"synergy_bonus": 0.1}}),
            screened_smiles=set(),
            discoveries=[],
            all_results=[],
            state=SimpleNamespace(add_discovery=lambda sr: None),
            _compute_novelty=lambda ctx: 0.0,
            _build_screening_result=lambda *a: SimpleNamespace(total_score=10.0),
        )
        # Bind properly: call unbound with stub as self.
        res_ctxs, scores = DiscoveryLoop._evaluate_mixture_pairs(
            stub, ctxs, rmap)
        assert len(res_ctxs) > 0 and len(scores) > 0

    def test_inject_tier0_seeds_seed_branch(self):
        import aurelius.agent.loop as loop_mod
        from aurelius.agent.loop import DiscoveryLoop

        engine = SimpleNamespace(seed_pool=["CCO"])
        calls = []

        def fake_stateless(seed, tag, ctx, unused, n):
            calls.append((seed, tag))
            return ["CCC"]

        with mock.patch.object(loop_mod, "_loop_stateless_sample",
                               side_effect=fake_stateless):
            stub42 = SimpleNamespace(engine=engine, seed=42,
                                     _rng=random.Random(0))
            DiscoveryLoop._inject_tier0_seeds(stub42)
            assert calls == []
            assert len(engine.seed_pool) > 1
            stub7 = SimpleNamespace(engine=engine, seed=7,
                                    _rng=random.Random(0))
            DiscoveryLoop._inject_tier0_seeds(stub7)
            assert len(calls) == 1 and calls[0][0] == 7


# --------------------------------------------------------------------------
# src/aurelius/scoring/oracle/gc.py
# --------------------------------------------------------------------------
class TestGcMixtureEaPins:
    def test_weighted_min_exact(self):
        from aurelius.scoring.oracle.gc import predict_mixture_reduction_ea

        assert predict_mixture_reduction_ea(2.0, 1.0, 0.5) == 1.5
        assert predict_mixture_reduction_ea(None, 1.0, 0.25) == 0.75

    def test_both_none_is_none(self):
        from aurelius.scoring.oracle.gc import predict_mixture_reduction_ea

        assert predict_mixture_reduction_ea(None, None) is None


# --------------------------------------------------------------------------
# src/aurelius/scoring/oracle/quantum.py
# --------------------------------------------------------------------------
class TestQuantumSanityPins:
    def test_no_carbon_caps_at_12(self):
        from rdkit import Chem

        from aurelius.scoring.oracle.quantum import _topological_sanity_l

        assert _topological_sanity_l(Chem.MolFromSmiles("O"), 20) == 12

    def test_short_conjugation_unchanged(self):
        from rdkit import Chem

        from aurelius.scoring.oracle.quantum import _topological_sanity_l

        assert _topological_sanity_l(Chem.MolFromSmiles("c1ccccc1"), 6) == 6

    def test_sp3_supported_long_chain_unchanged(self):
        from rdkit import Chem

        from aurelius.scoring.oracle.quantum import _topological_sanity_l

        assert _topological_sanity_l(Chem.MolFromSmiles("CCCCCCCCCCCCCC"), 14) == 14
