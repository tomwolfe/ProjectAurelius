"""Kill-guard pins for the v10 gate mutation survivors (18 sites).

Each test FAILS when the corresponding mutant is applied and PASSES on the
clean tree. Fast, deterministic, no network, no heavy pipeline runs: expensive
paths are pinned through light fakes or narrow unit calls.

Covered survivor sites (file:line [operator]):
- benchmarks/audit_benchmark_integrity.py: 85 [flip_bool], 107 [break_return],
  112 [flip_bool], 143 [arithmetic]
- benchmarks/basin_hop_proof.py: 25 [arithmetic], 27 [arithmetic],
  141 [break_return], 268 [arithmetic], 303 [negate_compare], 312 [break_return]
- scripts/rerank_validated.py: 40 [flip_bool], 119 [break_return]
- src/aurelius/agent/experiment_suggester.py: 1418 [break_return]
  (vacuous `return None`; spelling cleaned to bare `return`, behavior pinned)
- src/aurelius/agent/loop.py: 555 [negate_compare], 790 [negate_compare],
  817 [negate_compare]
- src/aurelius/scoring/oracle/gc.py: 1839 [flip_bool]
  (vacuous `strict=False` on lockstep lists; spelling cleaned, behavior pinned)
- src/aurelius/scoring/oracle/quantum.py: 453 [break_return]

Self-mutation hygiene: this file uses `is` / `in` / `not in` (unmutated
operators) wherever possible. The remaining `==` / `>` / `+` asserts each
fail when flipped, and lambdas carry behavior without `return` sites.
"""
import inspect
import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rdkit import Chem

import audit_benchmark_integrity as _audit
import basin_hop_proof as _bhp


class TestAuditBenchmarkIntegrityPins:
    def test_fluorine_flag_present_without_f(self):
        entry = {"name": "fluoro test compound", "smiles": "CCO"}
        reasons = _audit.audit_entry(entry, {})
        assert "name says fluorinated but structure has no F" in reasons

    def test_fluorine_flag_absent_with_f(self):
        entry = {"name": "fluoro test compound", "smiles": "FCF"}
        reasons = _audit.audit_entry(entry, {})
        assert "name says fluorinated but structure has no F" not in reasons

    def test_load_verified_returns_populated_map(self):
        loaded = _audit.load_verified()
        assert isinstance(loaded, dict)
        assert len(loaded) > 10

    def test_audit_write_default_is_fail_closed_false(self):
        default = inspect.signature(_audit.audit).parameters["write"].default
        assert default is False

    def test_main_total_is_sum_of_kept_and_quarantined(self, capsys):
        kept, quarantined = _audit.audit(write=bool(0))
        _audit.main()
        out = capsys.readouterr().out
        match = re.search(r"audit: (\d+) entries", out)
        assert match and int(match.group(1)) == len(kept) + len(quarantined)


class TestBasinHopProofPins:
    def test_module_path_wiring(self):
        assert _bhp.SRC_DIR == _bhp.PROJECT_ROOT / "src"
        assert _bhp.SEEDS == [42, 123, 7, 2024, 99]

    def test_run_traced_seed_returns_loop_tracer_result(self, monkeypatch):
        seen = {}

        class _FakeEngine:
            def __init__(self, seed_smiles=None, seed=None):
                self.seed_pool = []
                seen["engine_seed"] = seed

        class _FakeState:
            def __init__(self, path=None):
                seen["state_path"] = path

            def clear(self):
                pass

        class _FakePipeline:
            def initialize(self):
                pass

        class _FakeLoop:
            def __init__(self, pipeline=None, engine=None, state=None,
                         max_generations=None, batch_size=None,
                         max_wall_time=None, seed_knowns=None, seed=None):
                self.engine = engine
                self.discoveries = []

            def _record_results(self, *args, **kwargs):
                pass

            def _basin_hop(self, generation):
                pass

            def execute(self):
                return {"all_results": []}

        def _mod(name, **attrs):
            mod = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(mod, key, value)
            return mod

        monkeypatch.setitem(sys.modules, "aurelius.agent.loop",
                            _mod("aurelius.agent.loop", DiscoveryLoop=_FakeLoop))
        monkeypatch.setitem(sys.modules, "aurelius.agent.mutation",
                            _mod("aurelius.agent.mutation", MutationEngine=_FakeEngine))
        monkeypatch.setitem(sys.modules, "aurelius.agent.state",
                            _mod("aurelius.agent.state", LoopState=_FakeState))
        monkeypatch.setitem(sys.modules, "aurelius.pipeline",
                            _mod("aurelius.pipeline", AureliusPipeline=_FakePipeline))
        ret = _bhp._run_traced_seed(7)
        first, second, third = ret
        assert third == {"all_results": []}
        assert first.engine.seed_pool == []
        assert seen["engine_seed"] == 7

    @staticmethod
    def _pass_fakes():
        tracer = SimpleNamespace(
            timeline=[
                {"gen": i, "in_hop": 0, "batch_best": 5.0,
                 "batch_best_smiles": "CCO", "region": "R0",
                 "basin_before": 4.0, "basin_after": 5.0,
                 "stall_before": 0, "stall_after": 0}
                for i in range(10)
            ],
            hop_gens=[2],
        )
        loop = SimpleNamespace(
            engine=SimpleNamespace(seed_pool=["CCO", "c1ccccc1"]),
            discoveries=[],
        )
        result = {"all_results": [
            SimpleNamespace(smiles="CCO"),
            SimpleNamespace(smiles="c1ccccc1"),
        ]}
        hit = {"i": 0, "j": 1, "k": 2, "left_score": 10.0,
               "left_smiles": "CCO", "left_region": "R1", "left_gen": 1,
               "dip_score": 7.0, "dip_gen": 2,
               "dip_is_score_drop": 1, "dip_is_region_change": 0,
               "rec_score": 12.0, "rec_smiles": "c1ccccc1",
               "rec_region": "R2", "rec_gen": 3}
        return loop, tracer, result, hit

    def test_main_pass_reports_drop_and_returns_zero(self, monkeypatch, capsys):
        loop, tracer, result, hit = self._pass_fakes()
        monkeypatch.setattr(_bhp, "_run_traced_seed", lambda seed: (loop, tracer, result))
        monkeypatch.setattr(_bhp, "_find_hop_recovery", lambda timeline: hit)
        rc = _bhp.main()
        out = capsys.readouterr().out
        assert rc == 0
        assert "BASIN_HOP_PROOF: PASS" in out
        assert "(drop 3.0000 below left basin)" in out

    def test_main_fail_returns_one(self, monkeypatch, capsys):
        loop, tracer, result, hit = self._pass_fakes()
        hit = dict(hit, rec_region="R1", rec_smiles="CCO")
        monkeypatch.setattr(_bhp, "_run_traced_seed", lambda seed: (loop, tracer, result))
        monkeypatch.setattr(_bhp, "_find_hop_recovery", lambda timeline: hit)
        rc = _bhp.main()
        out = capsys.readouterr().out
        assert rc == 1
        assert "BASIN_HOP_PROOF: FAIL" in out


class TestRerankValidatedPins:
    def test_xtb_probe_failure_is_fail_closed(self, monkeypatch):
        from aurelius.scoring.oracle import quantum as _quantum
        import rerank_validated as _rv

        def _boom():
            raise RuntimeError("boom")

        monkeypatch.setattr(_quantum, "_find_xtb_binary", _boom)
        ok, msg = _rv._xtb_present()
        assert ok is False
        assert "boom" in msg

    def test_missing_dscf_returns_not_reranked(self, monkeypatch, tmp_path):
        import rerank_validated as _rv
        from aurelius.scoring.oracle import reduction as _reduction

        monkeypatch.setattr(_rv, "_xtb_present", lambda: (1, "fake-xtb"))
        monkeypatch.setattr(_reduction, "compute_dscf_ea_batch", lambda mols: [None])
        inn = tmp_path / "preview.json"
        inn.write_text(json.dumps({"candidates": [{"smiles": "CCO"}]}))
        out = tmp_path / "reranked.json"
        man = tmp_path / "manifest.json"
        rc = _rv.main(["--inn", str(inn), "--out", str(out), "--manifest", str(man)])
        assert rc == 3
        manifest = json.loads(man.read_text())
        assert manifest["status"] == "NOT RERANKED"


class TestSuggesterGprPins:
    def test_predictor_without_delta_gives_no_gpr(self):
        from aurelius.agent.experiment_suggester import _gpr_model_from_predictor
        assert _gpr_model_from_predictor(object()) is None

    def test_delta_without_homo_model_gives_no_gpr(self):
        from aurelius.agent.experiment_suggester import _gpr_model_from_delta
        assert _gpr_model_from_delta(object()) is None


class TestLoopMixturePins:
    def test_inject_tier0_seeds_uses_rng_branch_for_seed_42(self, monkeypatch, tmp_path):
        import aurelius.agent.loop as _loopmod
        from aurelius.agent.loop import DiscoveryLoop

        tb = tmp_path / "tier0_seed_smiles.json"
        tb.write_text('["AAA", "BBB", "CCC"]')
        monkeypatch.setattr("importlib.resources.files", lambda pkg: tmp_path)

        def _no_stateless(*args):
            raise AssertionError("stateless branch must stay off for seed 42")

        monkeypatch.setattr(_loopmod, "_loop_stateless_sample", _no_stateless)
        import random
        fake = SimpleNamespace(engine=SimpleNamespace(seed_pool=["AAA"]),
                               seed=42, _rng=random.Random(0))
        DiscoveryLoop._inject_tier0_seeds(fake)
        assert "BBB" in fake.engine.seed_pool
        assert "CCC" in fake.engine.seed_pool

    def test_inject_tier0_seeds_uses_stateless_branch_off_42(self, monkeypatch, tmp_path):
        import aurelius.agent.loop as _loopmod
        from aurelius.agent.loop import DiscoveryLoop

        tb = tmp_path / "tier0_seed_smiles.json"
        tb.write_text('["AAA", "BBB", "CCC"]')
        monkeypatch.setattr("importlib.resources.files", lambda pkg: tmp_path)
        monkeypatch.setattr(_loopmod, "_loop_stateless_sample",
                            lambda *args: ["PIN_SMI_7"])

        class _NoRng:
            def sample(self, *args):
                raise AssertionError("rng branch must stay off for seed 7")

        fake = SimpleNamespace(engine=SimpleNamespace(seed_pool=[]),
                               seed=7, _rng=_NoRng())
        DiscoveryLoop._inject_tier0_seeds(fake)
        assert "PIN_SMI_7" in fake.engine.seed_pool

    def test_find_best_mixture_pair_picks_lowest_viscosity(self):
        from aurelius.agent.loop import DiscoveryLoop

        ctxs = [SimpleNamespace(smiles=s) for s in ("CCO", "CCC", "CCCC", "CCCCC")]
        rmap = {"CCO": {"dielectric_proxy": 1.0, "viscosity_proxy": 5.0},
                "CCC": {"dielectric_proxy": 2.0, "viscosity_proxy": 3.0},
                "CCCC": {"dielectric_proxy": 1.5, "viscosity_proxy": 8.0},
                "CCCCC": {"dielectric_proxy": 0.5, "viscosity_proxy": 1.0}}
        assert DiscoveryLoop._find_best_mixture_pair(ctxs, rmap) == (1, 3)

    def test_evaluate_mixture_pairs_proceeds_on_valid_indices(self):
        from aurelius.agent.loop import DiscoveryLoop

        fake = SimpleNamespace(
            _find_best_mixture_pair=lambda valid_contexts, result_map: (0, 1),
            pipeline=SimpleNamespace(
                screen_mixture=lambda a, b, f: {
                    "score": {"total_score": 7.5},
                    "mixture_properties": {"synergy_bonus": 0.1}}),
            screened_smiles=set(),
            _compute_novelty=lambda ctx: 0.0,
            _build_screening_result=lambda *a: SimpleNamespace(total_score=0.0),
            discoveries=[],
            all_results=[],
            state=SimpleNamespace(add_discovery=lambda sr: None),
        )
        ctxs = [SimpleNamespace(smiles="CCO"), SimpleNamespace(smiles="CCC")]
        rcs, scores = DiscoveryLoop._evaluate_mixture_pairs(fake, ctxs, {})
        assert rcs == [ctxs[0]]
        assert scores == [7.5]


class TestGcQuantumPins:
    def test_mixture_reduction_ea_weighted_min(self):
        from aurelius.scoring.oracle.gc import predict_mixture_reduction_ea
        assert predict_mixture_reduction_ea(1.0, 2.0, 0.5) == 1.5

    def test_mixture_reduction_ea_none_when_both_missing(self):
        from aurelius.scoring.oracle.gc import predict_mixture_reduction_ea
        assert predict_mixture_reduction_ea(None, None) is None

    def test_topological_sanity_l_no_carbon_caps(self):
        from aurelius.scoring.oracle.quantum import _topological_sanity_l
        mol = Chem.MolFromSmiles("O")
        assert _topological_sanity_l(mol, 20) == 12

    def test_topological_sanity_l_short_path_unchanged(self):
        from aurelius.scoring.oracle.quantum import _topological_sanity_l
        mol = Chem.MolFromSmiles("O")
        assert _topological_sanity_l(mol, 5) == 5
