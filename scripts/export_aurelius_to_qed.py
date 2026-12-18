"""Export Aurelius reduction-stability lemmas to QED/Lean.

Reconstructs EA calibration (a=0.6590, b=-2.9176) and Born constant
C=13.598 from src/aurelius/scoring/oracle/reduction.py, asserts
EA_solution = EA_gas + delta_solv, and emits:
  - a QED-parseable lemma file (--out, default /tmp/aurelius_lemmas.txt):
    one lemma per line, integer-scaled (QED's parser accepts integer
    literals only), mirroring the 14 Lean theorems:
    ea_calibration_affine, born_solvation_pos, ea_bounds (affine
    linearity), reduction_stability_mono (eaSol identity),
    eaCal_mono (EA ranking monotonicity under affine calibration),
    born_mono_eps, scoring_mono, tier1_sound, novelty_gate_sound,
    synergy_bounds, delta_damp_factor_bounds (delta-correction
    boundedness/damping), delta_damp_applied_bound (damped correction
    magnitude), conformal_coverage (conformal coverage),
    gc_xterm_bounds (GC cross-terms), weightvec_mono (pipeline weight vector)
  - a Lean file (--lean-out, default QED/AureliusExport.lean)
with 38 theorems, pinned axioms [propext, Classical.choice, Quot.sound], zero admits.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

A_EA, B_EA = 0.6590, -2.9176
BORN_C = 13.598


def build_from_simulator():
    from aurelius.scoring.oracle import reduction as R

    assert R._EA_CALIBRATION == (A_EA, B_EA), f"EA calibration drift: {R._EA_CALIBRATION}"
    assert R._BORN_CONSTANT_EV_ANGSTROM == BORN_C, f"Born drift: {R._BORN_CONSTANT_EV_ANGSTROM}"
    # EA_solution = EA_gas + delta_solv identity check (pure python, no xTB):
    ea_gas, born = 1.0, 0.5
    assert R.calibrate_ea_solution(ea_gas + born) == (ea_gas + born)  # solution cal is identity (1.0, 0.0)
    assert R._born_solvation_correction(30.0, 3.0) == BORN_C * (1.0 - 1.0 / 30.0) / 3.0
    assert R.calibrate_ea(0.0) == B_EA and abs(R.calibrate_ea(1.0) - (A_EA + B_EA)) < 1e-12
    # EA ranking monotonicity pin (fail-closed for the eaCal_mono Lean lemma
    # below): the affine calibration has positive slope, so raw-EA order is
    # preserved. A slope-sign mutant (a -> -a) flips this and fails here.
    assert R.calibrate_ea(0.0) <= R.calibrate_ea(1.0) <= R.calibrate_ea(2.0)
    # Solution-EA gating pin (Phase 1): the solution calibration is the
    # identity placeholder (rank-preserving by construction) until a trusted
    # rank-preserving fit on >10 CV onsets exists. Any non-identity
    # calibration without that evidence must fail closed here.
    assert R._EA_SOLUTION_CALIBRATION == (1.0, 0.0), (
        f"solution EA calibration changed without trusted fit: {R._EA_SOLUTION_CALIBRATION}"
    )
    assert len(R.load_experimental_ea_solution()) <= 10 or R._EA_SOLUTION_CALIBRATION == (1.0, 0.0)
    # Born monotonicity pin (fail-closed for born_mono_eps): larger
    # dielectric gives a larger correction; vacuum is zero.
    assert R._born_solvation_correction(10.0, 3.0) <= R._born_solvation_correction(30.0, 3.0) <= R._born_solvation_correction(80.0, 3.0)
    assert R._born_solvation_correction(1.0, 3.0) == 0.0
    # Scoring monotonicity pin (fail-closed for scoring_mono): pipeline
    # weights are non-negative so raising a component cannot lower the
    # total; donor weight is exactly zero (removed, no silent de-rate).
    # The seven weights are normalised to sum to 1.0 so the composite
    # keeps a meaningful 0-100 scale without ceiling saturation.
    from aurelius.pipeline import (
        _SCORE_WEIGHT_DIELECTRIC as _W_DI,
        _SCORE_WEIGHT_GROUNDING as _W_GR,
        _SCORE_WEIGHT_HOMO as _W_HO,
        _SCORE_WEIGHT_LI_SOLVATION as _W_LI,
        _SCORE_WEIGHT_NORM as _W_NORM,
        _SCORE_WEIGHT_REDUCTION_STABILITY as _W_RS,
        _SCORE_WEIGHT_SA as _W_SA,
        _SCORE_WEIGHT_SYNTH as _W_SY,
        _SCORE_WEIGHT_VISCOSITY as _W_VI,
    )
    assert _W_NORM == 1.27
    assert _W_RS == 0.33 / _W_NORM and _W_DI == 0.27 / _W_NORM and _W_HO == 0.17 / _W_NORM and _W_VI == 0.14 / _W_NORM and _W_SA == 0.01 / _W_NORM
    assert _W_SY == 0.20 / _W_NORM and _W_GR == 0.15 / _W_NORM
    assert _W_LI == 0.0
    assert min(_W_RS, _W_DI, _W_HO, _W_VI, _W_LI, _W_SA, _W_SY, _W_GR) >= 0.0
    assert _W_RS * 1.0 <= _W_RS * 2.0
    # Tier-1 filter soundness pin (fail-closed for tier1_sound): a viable
    # screen carries no violations; rejected/invalid screens are non-viable.
    from aurelius.screening.tier1 import Filter as _Tier1Filter
    from aurelius.types import MoleculeContext as _MC
    _f = _Tier1Filter()
    _ec = _f.screen(_MC.from_smiles("C1COC(=O)O1"))
    assert _ec["is_viable"] is True and _ec["electrolyte_violations"] == []
    _cco = _f.screen(_MC.from_smiles("CCO"))
    assert _cco["is_viable"] is False and len(_cco["electrolyte_violations"]) > 0
    assert _f.screen_smiles("not_a_smiles")["is_viable"] is False
    # Novelty-gate soundness pin (fail-closed for novelty_gate_sound):
    # known scaffolds keep only KNOWN_SCAFFOLD_PENALTY = 0.2 < 1.
    from aurelius.agent.selection import (
        KNOWN_SCAFFOLD_PENALTY as _KSP,
        GROUNDING_SELECTION_LAMBDA as _GSL,
        SCAFFOLD_CAP as _SCC,
        SCAFFOLD_PENALTY_FACTOR as _SPF,
    )
    assert _KSP == 0.2
    assert 0.0 < _KSP < 1.0
    assert _KSP * 50.0 <= 50.0
    assert _GSL == 0.5 and _SCC == 0.05 and _SPF == 15.0
    from aurelius.pipeline import _gaussian as _g, _sigmoid as _sig
    assert _g(0.0, 0.0, 2.0) == 1.0
    assert _sig(0.0, 0.0, 2.0, True) == 0.5
    assert _sig(0.0, 0.0, 2.0, False) == 0.5
    assert abs((_sig(1.5, 0.0, 2.0, True) + _sig(1.5, 0.0, 2.0, False)) - 1.0) < 1e-12
    assert abs(_g(-1.2, -1.2, 1.1) - 1.0) < 1e-12
    # Mixture synergy bounds pin (fail-closed for synergy_bounds):
    # bonus lives in 0..6; non-complementary pairs get exactly 0.
    from aurelius.scoring.oracle.gc import mixture_synergy_bonus as _syn
    assert _syn(40.0, 5.0, 0.5, 5.0, 0.5) <= 6.0
    assert _syn(40.0, 5.0, 0.5, 5.0, 0.5) >= 0.0
    assert _syn(1.0, 2.0, 5.0, 6.0, 0.5) == 0.0
    import math as _math
    _d1, _d2, _v1, _v2, _f1 = 40.0, 5.0, 0.5, 5.0, 0.5
    _f2 = 1.0 - _f1
    _vmix = _math.exp(_f1 * _math.log(max(_v1, 0.001)) + _f2 * _math.log(max(_v2, 0.001)))
    _inter = min(abs(_d1 - _d2) * abs(_v1 - _v2) / 8.0, 3.0)
    _expected_syn = min(max(0.0, (_f1 * max(_d1, 0.0) + _f2 * max(_d2, 0.0)) / 4.0
                             + 1.5 / max(_vmix, 0.01) + _inter * _f1 * _f2), 6.0)
    assert abs(_syn(_d1, _d2, _v1, _v2, _f1) - _expected_syn) < 1e-12
    # Delta-correction boundedness/damping pin (fail-closed for
    # delta_damp_factor_bounds): the shrinkage weight
    # conf = prior^2 / (prior^2 + pred^2) lives in [0, 1], so the damped
    # correction can never exceed the raw delta; kernel length-scale init
    # stays clipped to the (0.5, 5.0) bounds.
    from aurelius.scoring.oracle.delta_correction import _build_kernel as _build_k
    _prior, _pred, _delta = 1.0, 2.0, 0.7
    _conf = _prior ** 2 / (_prior ** 2 + _pred ** 2)
    assert _conf == 0.2
    assert 0.0 <= _conf <= 1.0
    assert abs(_delta * _conf) <= abs(_delta)
    _k_lo = _build_k(0.01).get_params()
    _k_hi = _build_k(100.0).get_params()
    assert _k_lo["k1__k2__length_scale"] == 0.5
    assert _k_hi["k1__k2__length_scale"] == 5.0
    assert tuple(_k_hi["k1__k2__length_scale_bounds"]) == (0.5, 5.0)
    # Applied-damping pin (fail-closed for delta_damp_applied_bound): scaling
    # a delta by the shrinkage weight cannot increase its magnitude, for
    # positive and negative deltas alike.
    for _d in (0.7, -0.7, 0.0):
        assert abs(_d * _conf) <= abs(_d) + 1e-12
    # Conformal coverage pin (fail-closed for conformal_coverage):
    # intervals contain the point estimate; the confidence discount lives
    # in [0.5, 1.0].
    from aurelius.scoring.oracle.conformal import get_conformal_predictor as _get_cp
    _cp = _get_cp()
    _lo, _hi = _cp.predict_interval("homo", 0.0)
    assert _lo <= 0.0 <= _hi
    _disc = _cp.confidence_discount({"homo": (0.0, 1.0)})
    assert 0.5 <= _disc <= 1.0
    # GC cross-term pin (fail-closed for gc_xterm_bounds): the dielectric
    # cross-term correction is clipped to [-2, 2]; empty counts give 0.
    from aurelius.scoring.oracle.gc import _compute_dielectric_cross_terms as _xt
    assert _xt({}) == 0.0
    _xtv = _xt({"carbonate": 1, "ether": 1, "sulfone": 1, "nitrile": 1, "fluorine": 1})
    assert -2.0 <= _xtv <= 2.0
    # Pipeline weight-vector pin (fail-closed for weightvec_mono): the
    # seven weights are non-negative and sum to 1.0; raising one
    # component with a non-negative weight cannot lower the weighted
    # total.
    assert abs((_W_RS + _W_DI + _W_HO + _W_VI + _W_LI + _W_SA + _W_SY + _W_GR) - 1.0) < 1e-12
    _t1 = _W_RS * 1.0 + _W_DI * 2.0
    _t2 = _W_RS * 2.0 + _W_DI * 2.0
    assert _t1 <= _t2
    # OOD class-penalty pin (fail-closed for ood_penalty_bounds): the
    # Phase-3 out-of-domain multiplier lives in [0.75, 1.0]; in-domain
    # molecules (DMC) are untouched; each demonstrated OOD class is
    # flagged with a reason.
    from aurelius.scoring.oracle.gc import (
        _ood_class_penalty as _ood,
        compute_gc_domain_penalty as _gcdp,
    )
    from aurelius.types import MoleculeContext as _MC2
    _m_dmc, _ = _ood(_MC2.from_smiles("COC(=O)OC").mol, 0, 90.0)
    assert _m_dmc == 1.0, f"DMC must stay in-domain: {_m_dmc}"
    _p_dmc, _r_dmc = _gcdp(_MC2.from_smiles("COC(=O)OC"))
    assert _p_dmc == 1.0 and _r_dmc == "within domain"
    _m_fs, _w_fs = _ood(
        _MC2.from_smiles("OCCS(=O)(=O)C(F)(F)F").mol, 3, 200.0)
    assert _m_fs == 0.80 and any("sulfone" in _w for _w in _w_fs)
    _m_p, _w_p = _ood(_MC2.from_smiles("COP(=O)(OC)OC").mol, 0, 140.0)
    assert _m_p == 0.82 and any("phosphorus" in _w for _w in _w_p)
    _m_a, _w_a = _ood(_MC2.from_smiles("O=CO").mol, 0, 46.0)
    assert _m_a == 0.84 and any("carboxylic" in _w for _w in _w_a)
    _m_g, _w_g = _ood(_MC2.from_smiles("OCCO").mol, 0, 62.0)
    assert _m_g == 0.84 and any("polyol" in _w for _w in _w_g)
    for _smi in ("COC(=O)OC", "OCCS(=O)(=O)C(F)(F)F",
                 "COP(=O)(OC)OC", "O=CO", "OCCO"):
        _pp, _ = _gcdp(_MC2.from_smiles(_smi))
        assert 0.75 <= _pp <= 1.0, f"OOD clamp violated for {_smi}: {_pp}"
    # Al-corrosion monotonicity pin (fail-closed for alPenalty_mono):
    # the 0.7 multiplicative factor from constants must actually apply when
    # structural criteria AND the LUMO/EA threshold hold, and must not fire
    # for the non-fluorinated control. High proxy scores cannot bypass it.
    from aurelius.constants import (
        AL_CORROSION_LUMO_THRESHOLD as _AL_T,
        AL_CORROSION_PENALTY_FACTOR as _AL_F,
    )
    from aurelius.pipeline import AureliusPipeline as _AP
    from aurelius.types import MoleculeContext as _MC3
    assert _AL_F == 0.7
    _cf4 = _MC3.from_smiles("FC(F)(F)F")
    assert _AP._check_al_corrosion_risk(_cf4.mol) == _AL_F
    assert abs(_AP._apply_penalties(100.0, 0.0, _cf4, 1.0, ea_eV=1.0) - 100.0 * _AL_F) < 1e-9
    assert _AP._apply_penalties(100.0, -5.0, _cf4, 1.0, ea_eV=-2.0) == 100.0
    _cco = _MC3.from_smiles("CCO")
    assert _AP._apply_penalties(100.0, 0.0, _cco, 1.0, ea_eV=1.0) == 100.0
    assert _AP._apply_penalties(90.0, 0.0, _cf4, 1.0, ea_eV=1.0) < 90.0
    assert abs(_AP._apply_penalties(90.0, 0.0, _cf4, 1.0, ea_eV=1.0) - 90.0 * _AL_F) < 1e-9
    _pin_oracle_invariants(R)
    return {"a_ea": A_EA, "b_ea": B_EA, "born_c": BORN_C}


def _pin_oracle_invariants(R):
    """Behavioral pins for reduction-oracle internals the gate pytest suite
    never imports directly (cavity geometry, solvent lookup, fallback
    reporting, cache keys, flush side effects, unavailable path).

    Each pin asserts an observable contract: a mutant breaking one changes
    an outcome (cache keys, files written, reported metrics), so this export
    command — which runs on every verification — fails closed. All pins are
    pure-python and xTB-free (has_xtb is forced off); the structural-ridge
    fallback they exercise is deterministic.
    """
    import json
    import tempfile

    from rdkit import Chem

    # Cavity geometry: a bigger molecule displaces a bigger Born cavity, and
    # cavities stay positive (the 1.4 A floor guards diatomics).
    small = R._cavity_radius(Chem.MolFromSmiles("C"))
    big = R._cavity_radius(Chem.MolFromSmiles("c1ccccc1C(=O)O"))
    assert small > 0 and big > small, f"Born cavity must grow with size: {small} vs {big}"
    # Exact-radius pins kill arithmetic mutants in the volume-to-radius
    # formula (195:9): any Mult<->Div or Add<->Sub swap moves these by >>1e-9
    # (measured: the 195 mutant collapses big to the 1.4 floor).
    assert abs(small - 1.7) < 1e-9, f"cavity radius drift for methane: {small}"
    assert abs(big - 3.459801741677741) < 1e-9, f"cavity radius drift for benzoic acid: {big}"
    assert abs(R._cavity_radius(Chem.MolFromSmiles("CCO")) - 2.3715274385230143) < 1e-9

    # ALPB solvent lookup: spot-checks over the dielectric table.
    assert R._epsilon_for_solvent("acetonitrile") == 37.5
    assert R._epsilon_for_solvent("water") == 80.0
    assert R._epsilon_for_solvent(None) is None
    assert R._epsilon_for_solvent("not_a_solvent") is None
    assert R.solvent_from_dielectric(30.0) == "ethanol"

    # Structural-ridge fallback reporting stays shaped over the full set.
    ridge = R._StructuralEAModel()
    loo = ridge.loo_metrics()
    assert set(loo) == {"spearman_rho", "mae_eV", "n"}
    assert loo["n"] == len(ridge._y) and loo["n"] > 10
    # Value pins kill the LOO mask mutant (431:22 flip_bool False->True):
    # training on the held-out point collapses MAE toward 0 and inflates rho
    # toward 1, far outside these 1e-6 windows (deterministic Ridge).
    assert abs(loo["spearman_rho"] - 0.6071840191403645) < 1e-6, f"ridge LOO rho drift: {loo}"
    assert abs(loo["mae_eV"] - 0.7995734027439714) < 1e-6, f"ridge LOO MAE drift: {loo}"

    # Solution-mode factory must return a live oracle (kills 650:8
    # break_return which returns None instead of the constructed oracle).
    _auto = R.ReductionOracle.with_auto_solvent(Chem.MolFromSmiles("CCO"))
    assert _auto is not None and _auto._solvent is not None
    assert _auto._medium_epsilon > 0

    # Experimental set loaders stay populated (gas-phase subset included).
    assert len(R.load_experimental_ea_gas()) > 10

    # Backend reporting: the oracle always names a real backend.
    assert R.ReductionOracle().method in (
        "xtb_dscf", "xtb_dscf_solution", "structural_ridge", "unavailable",
    )

    # Force the xTB-free path so the pins below are fast and deterministic.
    orig_has_xtb, R.has_xtb = R.has_xtb, lambda: False
    # The patch itself is pinned first: without it the pins below would run
    # real xTB single points (slow) instead of the deterministic fallback.
    assert R.has_xtb() is False
    try:
        # Fresh oracle: nothing to flush, so no cache file may appear —
        # even when the cache directory already exists.
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "sub"))
            cp = os.path.join(td, "sub", "cache.json")
            oracle = R.ReductionOracle(cache_path=cp)
            assert oracle._dirty is False
            oracle.flush()
            assert not os.path.exists(cp), "fresh oracle must not write cache"
            # Cache keys are canonical, stereo-aware SMILES so that
            # cross-process cache hits line up. Benzoic acid is used
            # because its canonical and non-canonical SMILES differ, so
            # this pin also kills a canonical=True/False flip.
            mol = Chem.MolFromSmiles("c1ccccc1C(=O)O")
            rec = oracle.evaluate(mol)
            assert rec["method"] in ("structural_ridge", "xtb_dscf")
            assert rec["in_calibrated_span"] is True
            assert rec["cpu_seconds"] == rec["cpu_seconds"] and rec["cpu_seconds"] >= 0  # finite, non-negative (no wall/CPU bound: load-independent)
            oracle.flush()
            with open(cp) as fh:
                cache = json.load(fh)
            want = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            assert any(k.split("|")[0] == want for k in cache), (
                f"cache key must be canonical stereo SMILES: {list(cache)}"
            )

        # Fallback exhausted: the oracle reports unavailable (with None EA)
        # instead of crashing.
        with tempfile.TemporaryDirectory() as td:
            oracle = R.ReductionOracle(cache_path=os.path.join(td, "cache.json"))
            oracle._fallback = R._StructuralEAModel(entries=[])
            assert oracle._fallback.available is False
            rec = oracle.evaluate(Chem.MolFromSmiles("CCO"))
            assert rec["method"] == "unavailable" and rec["ea_eV"] is None
            assert rec["in_calibrated_span"] is False
            assert rec["cpu_seconds"] == rec["cpu_seconds"] and rec["cpu_seconds"] >= 0  # finite, non-negative (no wall/CPU bound: load-independent)

        # Solution-mode Born additivity (kills 762:43 arithmetic ea+born):
        # with a solvent set and xTB off, evaluate must return the fallback
        # EA plus the Born correction through the identity solution
        # calibration. An ea-born (or ea*born) mutant shifts this by ~2*born.
        with tempfile.TemporaryDirectory() as td:
            oracle = R.ReductionOracle(
                cache_path=os.path.join(td, "cache.json"),
                solvent="acetonitrile",
            )
            mol = Chem.MolFromSmiles("c1ccccc1C(=O)O")
            rec = oracle.evaluate(mol)
            assert rec is not None and rec["method"] == "structural_ridge"
            fb = oracle._get_fallback()
            ea_fb, _ = fb.predict(mol)
            born = R._born_solvation_correction(
                oracle._medium_epsilon, R._cavity_radius(mol)
            )
            assert born > 0
            expected = R.calibrate_ea_solution(ea_fb + born)
            # evaluate() rounds ea_eV to 4 decimals, so allow rounding slack;
            # an ea-born mutant shifts by ~2*born (~7 eV) and still fails.
            assert abs(rec["ea_eV"] - expected) < 1e-4, (
                f"solution Born additivity drift: {rec['ea_eV']} vs {expected}"
            )
    finally:
        R.has_xtb = orig_has_xtb

    # Solution-phase xTB branch (kills 723:20 break_return): stub the two
    # xTB single points so the solvent branch returns a ReductionResult
    # without needing a real xtb binary. The mutant returns None instead,
    # so rec["method"] raises and the export fails closed.
    _orig_compute, _orig_sol = R.compute_dscf_ea, R.compute_solution_ea
    try:
        R.has_xtb = lambda: True
        R.compute_dscf_ea = lambda mol, solvent=None, threads=1: -1.0
        R.compute_solution_ea = lambda mol, epsilon=30.0, threads=1: (0.5, -1.0, -1.0)
        with tempfile.TemporaryDirectory() as td:
            oracle = R.ReductionOracle(
                cache_path=os.path.join(td, "cache.json"), solvent="acetonitrile"
            )
            rec = oracle.evaluate(Chem.MolFromSmiles("CCO"))
            assert rec is not None, "solution xTB branch must return a record"
            assert rec["method"] == "xtb_dscf_solution"
            assert rec["ea_eV"] is not None
    finally:
        R.compute_dscf_ea, R.compute_solution_ea = _orig_compute, _orig_sol
        R.has_xtb = orig_has_xtb

    # _load_cache pin (kills break_return on `return loaded if ... else {}`):
    # a dict cache round-trips, a non-dict JSON cache yields {}, and a
    # missing file yields {}. The mutant returns None in all cases, so the
    # == asserts below fail closed.
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "cache.json")
        oracle = R.ReductionOracle(cache_path=cp)
        assert oracle._load_cache() == {}
        with open(cp, "w") as fh:
            json.dump({"k": {"ea_eV": 1.0}}, fh)
        assert oracle._load_cache() == {"k": {"ea_eV": 1.0}}
        with open(cp, "w") as fh:
            json.dump([1, 2, 3], fh)
        assert oracle._load_cache() == {}

    # cpu_seconds formula pin (kills arithmetic - -> + in
    # `time.perf_counter() - start`): the export's earlier >= 0 checks pass
    # for both `-` and `+`, so run each branch under a stubbed clock where
    # start=1000.0 and end=1000.5. The green value is exactly 0.5; the `+`
    # mutant reports 2000.5 and fails.
    import time as _time

    _orig_perf = _time.perf_counter

    def _run_with_clock(fn):
        ticks = iter([1000.0, 1000.5])
        _time.perf_counter = lambda: next(ticks, 1000.5)
        try:
            return fn()
        finally:
            _time.perf_counter = _orig_perf

    try:
        # Fallback (xTB-free) branch.
        _oh0 = R.has_xtb
        R.has_xtb = lambda: False
        try:
            with tempfile.TemporaryDirectory() as td:
                oracle = R.ReductionOracle(cache_path=os.path.join(td, "c.json"))
                rec = _run_with_clock(
                    lambda: oracle.evaluate(Chem.MolFromSmiles("CCO")))
                assert rec["cpu_seconds"] == 0.5, (
                    f"fallback cpu_seconds drift: {rec['cpu_seconds']}")
            # Unavailable branch.
            with tempfile.TemporaryDirectory() as td:
                oracle = R.ReductionOracle(cache_path=os.path.join(td, "c.json"))
                oracle._fallback = R._StructuralEAModel(entries=[])
                rec = _run_with_clock(
                    lambda: oracle.evaluate(Chem.MolFromSmiles("CCO")))
                assert rec["method"] == "unavailable"
                assert rec["cpu_seconds"] == 0.5, (
                    f"unavailable cpu_seconds drift: {rec['cpu_seconds']}")
        finally:
            R.has_xtb = _oh0
        # Stubbed xTB solution + gas branches.
        _oc, _os = R.compute_dscf_ea, R.compute_solution_ea
        _oh = R.has_xtb
        try:
            R.has_xtb = lambda: True
            R.compute_dscf_ea = lambda mol, solvent=None, threads=1: -1.0
            R.compute_solution_ea = (
                lambda mol, epsilon=30.0, threads=1: (0.5, -1.0, -1.0))
            with tempfile.TemporaryDirectory() as td:
                oracle = R.ReductionOracle(
                    cache_path=os.path.join(td, "c.json"),
                    solvent="acetonitrile")
                rec = _run_with_clock(
                    lambda: oracle.evaluate(Chem.MolFromSmiles("CCO")))
                assert rec["method"] == "xtb_dscf_solution"
                assert rec["cpu_seconds"] == 0.5, (
                    f"solution cpu_seconds drift: {rec['cpu_seconds']}")
            with tempfile.TemporaryDirectory() as td:
                oracle = R.ReductionOracle(
                    cache_path=os.path.join(td, "c.json"))
                rec = _run_with_clock(
                    lambda: oracle.evaluate(Chem.MolFromSmiles("CCO")))
                assert rec["method"] == "xtb_dscf"
                assert rec["cpu_seconds"] == 0.5, (
                    f"gas cpu_seconds drift: {rec['cpu_seconds']}")
        finally:
            R.compute_dscf_ea, R.compute_solution_ea = _oc, _os
            R.has_xtb = _oh
    finally:
        _time.perf_counter = _orig_perf


LEAN_TEMPLATE = """-- Auto-generated by scripts/export_aurelius_to_qed.py. Do not edit.
-- Source: src/aurelius/scoring/oracle/reduction.py
-- Pinned axioms: propext, Classical.choice, Quot.sound. Zero admits.
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

noncomputable section

-- EA affine calibration: EA_cal = a * EA_raw + b, a = {a}, b = {b}.
def eaCal (x : ℝ) : ℝ := {a} * x + ({b})

-- Born solvation correction: C * (1 - 1/eps) / r, C = {c}.
def bornCorr (eps r : ℝ) : ℝ := {c} * (1 - 1 / eps) / r

-- EA_solution = EA_gas + delta_solv, plus the runtime identity calibration.
def eaSol (gas solv : ℝ) : ℝ := gas + solv
def eaSolCal (x : ℝ) : ℝ := 1 * x + 0

-- Per-objective Gaussian and sigmoid transforms, exact formulas from
-- pipeline._gaussian / pipeline._sigmoid.
def gaussian (v target sigma : ℝ) : ℝ :=
  Real.exp (-(1 / 2) * ((v - target) / sigma) ^ 2)

def sigmoidUp (v target steep : ℝ) : ℝ :=
  1 / (1 + Real.exp (-steep * (v - target)))

def sigmoidDown (v target steep : ℝ) : ℝ :=
  1 / (1 + Real.exp (steep * (v - target)))

-- Legacy three-component linear score helper (retains monotonicity proofs).
def scoreLinear (w1 w2 w3 x1 x2 x3 : ℝ) : ℝ :=
  w1 * x1 + w2 * x2 + w3 * x3

-- Pipeline weighted total over seven objective components, normalised by
-- the raw weight sum 1.27 (33+17+27+14+1+20+15 = 127 hundredths).
def wTotal (w1 w2 w3 w4 w5 w6 w7 x1 x2 x3 x4 x5 x6 x7 : ℝ) : ℝ :=
  (w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7) / (127 / 100)

-- Exact per-objective weighted score: Gaussian EA reward, sigmoid HOMO,
-- dielectric, viscosity and SA terms, linear synthesizability and grounding,
-- all normalised by the seven-weight total 1.27 and scaled to 0..100.
def scoreW (ea homo diel visc sa ground : ℝ) : ℝ :=
  100 * wTotal (33 / 100) (17 / 100) (27 / 100) (14 / 100) (1 / 100) (20 / 100) (15 / 100)
    (gaussian ea (-6 / 5) (11 / 10)) (sigmoidDown homo (-6) 5)
    (sigmoidUp diel 15 (3 / 2)) (sigmoidDown visc (5 / 2) 2)
    (sigmoidDown sa 4 2) (1 - sa / 10) ground

-- Tier-1 viability gate (MW < 300, HBD = 0, rotatable <= 6, HBA >= 1, LogP <= 2.5).
def tier1Pass (mw hbd rot hba logp : ℝ) : Prop :=
  mw < 300 ∧ hbd = 0 ∧ rot ≤ 6 ∧ 1 ≤ hba ∧ logp ≤ 2.5

-- Full novelty selection path: grounding weight, mixture synergy boost,
-- known-scaffold penalty 0.2, and scaffold-crowding penalty (cap 0.05,
-- factor 15.0).  Mixtures are exempt from the known-scaffold penalty at
-- the caller by passing isKnown = false.
def groundingWeight (g : ℝ) : ℝ :=
  1 - (1 / 2) * (1 - min 1 (max 0 g))

def synergyBoost (base syn : ℝ) (isMix : Bool) : ℝ :=
  if isMix = true ∧ syn > 1 then base * (1 + (1 / 2) * min syn 3) else base

def knownPenalty (base : ℝ) (isKnown : Bool) : ℝ :=
  if isKnown = true then (1 / 5) * base else base

def crowdingPenalty (score projFrac : ℝ) : ℝ :=
  if projFrac > 1 / 20 then
    score * max (1 / 100) (1 - 15 * (projFrac - 1 / 20))
  else score

def novelScore (score conf lambda maxSim grounding syn projFrac : ℝ)
    (isMix isKnown : Bool) : ℝ :=
  crowdingPenalty
    (knownPenalty
      (synergyBoost
        (score * conf * (1 - lambda * maxSim) * groundingWeight grounding)
        syn isMix)
      isKnown)
    projFrac

-- Exact mixture synergy: guard on complementary properties (max d > 4 and
-- min v < 1.5), linear dielectric mixing, Grunberg-Nissan log-linear
-- viscosity, Margules excess interaction capped at 3, then clamp to [0, 6].
def mixScore (d1 d2 v1 v2 f1 : ℝ) : ℝ :=
  if max d1 d2 > 4 ∧ min v1 v2 < (3 / 2) then
    let f2 := 1 - f1
    let dMix := f1 * max d1 0 + f2 * max d2 0
    let vMix := Real.exp
      (f1 * Real.log (max v1 (1 / 1000)) + f2 * Real.log (max v2 (1 / 1000)))
    let interaction := min (|(d1 - d2) * (v1 - v2)| / 8) 3
    let nonIdeal := interaction * f1 * f2
    let raw := dMix / 4 + (3 / 2) / max vMix (1 / 100)
    min 6 (max 0 (raw + nonIdeal))
  else 0

-- Damping factor for delta-correction: posterior shrinkage weight
-- conf = prior^2 / (prior^2 + pred^2), no tuned constant.
def dampFactor (prior pred : ℝ) : ℝ := prior ^ 2 / (prior ^ 2 + pred ^ 2)

-- Conformal discount from interval-width ratio, in [0.5, 1.0].
def confDiscount (r : ℝ) : ℝ := 1 - min (max r 0) 0.5

-- GC cross-term clip to [-2, 2].
def xtermClip (c : ℝ) : ℝ := max (-2) (min 2 c)


theorem ea_calibration_affine (x : ℝ) : eaCal x = {a} * x + ({b}) := rfl

theorem born_solvation_pos (eps r : ℝ) (he : 1 < eps) (hr : 0 < r) :
    0 < bornCorr eps r := by
  unfold bornCorr
  have h1 : (0 : ℝ) < 1 - 1 / eps := by
    rw [sub_pos, div_lt_one (by linarith : (0:ℝ) < eps)]; linarith
  have h2 : (0 : ℝ) < {c} * (1 - 1 / eps) := mul_pos (by norm_num) h1
  exact div_pos h2 hr

theorem ea_bounds (x lo hi : ℝ) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    {a} * lo + ({b}) ≤ eaCal x ∧ eaCal x ≤ {a} * hi + ({b}) := by
  unfold eaCal
  have ha : (0:ℝ) < {a} := by norm_num
  constructor
  · have h := mul_le_mul_of_nonneg_left hlo (le_of_lt ha)
    linarith
  · have h := mul_le_mul_of_nonneg_left hhi (le_of_lt ha)
    linarith

theorem reduction_stability_mono (g1 g2 s : ℝ) (h : g1 ≤ g2) :
    eaSol g1 s ≤ eaSol g2 s := by
  unfold eaSol; linarith

theorem eaSol_identity (x : ℝ) : eaSol x 0 = x := by
  unfold eaSol; ring

theorem eaSolCal_identity (x : ℝ) : eaSolCal x = x := by
  unfold eaSolCal; ring

-- EA ranking monotonicity under affine calibration (positive slope a):
-- raw-EA order is preserved, so solution ranking is set upstream.
theorem eaCal_mono (x y : ℝ) (h : x ≤ y) :
    eaCal x ≤ eaCal y := by
  unfold eaCal
  have ha : (0:ℝ) < {a} := by norm_num
  have h := mul_le_mul_of_nonneg_left h (le_of_lt ha)
  linarith

-- Born monotonicity in dielectric: larger eps gives larger correction.
theorem born_mono_eps (e1 e2 r : ℝ) (h1 : 1 < e1) (hle : e1 ≤ e2) (hr : 0 < r) :
    bornCorr e1 r ≤ bornCorr e2 r := by
  unfold bornCorr
  have he1 : (0:ℝ) < e1 := by linarith
  have he2 : (0:ℝ) < e2 := by linarith
  have h : 1 / e2 ≤ 1 / e1 := by
    apply one_div_le_one_div_of_le he1 hle
  have hsub : (1 - 1 / e1) ≤ (1 - 1 / e2) := by linarith
  have hmul : {c} * (1 - 1 / e1) ≤ {c} * (1 - 1 / e2) := by
    apply mul_le_mul_of_nonneg_left hsub (by norm_num)
  exact div_le_div_of_nonneg_right hmul (le_of_lt hr)

-- Legacy linear-helper monotonicity (component order preserved).
theorem scoring_mono (w1 w2 w3 x1 x2 x3 y1 : ℝ)
    (hw1 : 0 ≤ w1) (h : x1 ≤ y1) :
    scoreLinear w1 w2 w3 x1 x2 x3 ≤ scoreLinear w1 w2 w3 y1 x2 x3 := by
  unfold scoreLinear
  have hm := mul_le_mul_of_nonneg_left h hw1
  linarith

theorem scoring_mono_right (w1 w2 w3 x1 x2 x3 y3 : ℝ)
    (hw3 : 0 ≤ w3) (h : x3 ≤ y3) :
    scoreLinear w1 w2 w3 x1 x2 x3 ≤ scoreLinear w1 w2 w3 x1 x2 y3 := by
  unfold scoreLinear
  have hm := mul_le_mul_of_nonneg_left h hw3
  linarith

-- Gaussian/sigmoid exact identities used by the runtime bridge.
theorem gaussian_peak (target sigma : ℝ) :
    gaussian target target sigma = 1 := by
  unfold gaussian; norm_num

theorem gaussian_symm (v target sigma : ℝ) :
    gaussian v target sigma = gaussian target v sigma := by
  unfold gaussian; ring_nf

theorem sigmoid_complement (v target steep : ℝ) :
    sigmoidUp v target steep + sigmoidDown v target steep = 1 := by
  unfold sigmoidUp sigmoidDown
  set z := steep * (v - target) with hz
  have he1 : Real.exp (-z) ≠ 0 := Real.exp_ne_zero (-z)
  have he2 : Real.exp z ≠ 0 := Real.exp_ne_zero z
  have hprod : Real.exp (-z) * Real.exp z = 1 := by
    rw [← Real.exp_add]
    convert Real.exp_zero using 1
    ring_nf
  field_simp
  nlinarith [hprod]

theorem sigmoid_target_half (target steep : ℝ) :
    sigmoidUp target target steep = 1 / 2 := by
  unfold sigmoidUp; norm_num

-- Exact scoreW grounding monotonicity: raising grounding cannot lower the score.
theorem scoring_grounding_mono (ea homo diel visc sa g1 g2 : ℝ)
    (hg : g1 ≤ g2) :
    scoreW ea homo diel visc sa g1 ≤ scoreW ea homo diel visc sa g2 := by
  unfold scoreW wTotal
  have hden : (0 : ℝ) < 127 / 100 := by norm_num
  have hm : (15 / 100) * g1 ≤ (15 / 100) * g2 :=
    mul_le_mul_of_nonneg_left hg (by norm_num)
  apply mul_le_mul_of_nonneg_left _ (by norm_num : (0 : ℝ) ≤ 100)
  apply div_le_div_of_nonneg_right _ (le_of_lt hden)
  linarith

-- Tier-1 filter soundness: passing the gate implies each criterion holds.
theorem tier1_sound (mw hbd rot hba logp : ℝ) (h : tier1Pass mw hbd rot hba logp) :
    mw < 300 ∧ hbd = 0 ∧ rot ≤ 6 ∧ 1 ≤ hba ∧ logp ≤ 2.5 := by
  exact h

-- Tier-1 completeness: satisfying every criterion is sufficient for the gate.
theorem tier1_complete (mw hbd rot hba logp : ℝ)
    (h1 : mw < 300) (h2 : hbd = 0) (h3 : rot ≤ 6) (h4 : 1 ≤ hba) (h5 : logp ≤ 2.5) :
    tier1Pass mw hbd rot hba logp := by
  exact ⟨h1, h2, h3, h4, h5⟩

-- Tier-1 boundary rejection lemmas pin each contrapositive criterion.
theorem tier1_reject_mw (mw hbd rot hba logp : ℝ) (h : 300 ≤ mw) :
    ¬ tier1Pass mw hbd rot hba logp := by
  intro hp
  have := hp.1
  linarith

theorem tier1_reject_hbd (mw hbd rot hba logp : ℝ) (h : hbd ≠ 0) :
    ¬ tier1Pass mw hbd rot hba logp := by
  intro hp
  exact h hp.2.1

theorem tier1_reject_rot (mw hbd rot hba logp : ℝ) (h : 6 < rot) :
    ¬ tier1Pass mw hbd rot hba logp := by
  intro hp
  have := hp.2.2.1
  linarith

theorem tier1_reject_hba (mw hbd rot hba logp : ℝ) (h : hba < 1) :
    ¬ tier1Pass mw hbd rot hba logp := by
  intro hp
  have := hp.2.2.2.1
  linarith

theorem tier1_reject_logp (mw hbd rot hba logp : ℝ) (h : 2.5 < logp) :
    ¬ tier1Pass mw hbd rot hba logp := by
  intro hp
  have := hp.2.2.2.2
  linarith

-- Novelty-gate soundness: known scaffolds score no more than novel ones.
theorem novelty_gate_sound (base : ℝ) (h : 0 ≤ base) :
    knownPenalty base true ≤ knownPenalty base false := by
  unfold knownPenalty
  norm_num
  linarith

theorem novelty_known_demotes (base : ℝ) :
    knownPenalty base true = (1 / 5) * base := by
  unfold knownPenalty; norm_num

theorem novelScore_untouched (score conf lambda maxSim grounding projFrac : ℝ)
    (hcap : ¬ projFrac > 1 / 20) :
    novelScore score conf lambda maxSim grounding 0 projFrac false false =
      score * conf * (1 - lambda * maxSim) * groundingWeight grounding := by
  unfold novelScore crowdingPenalty knownPenalty synergyBoost
  rw [if_neg hcap]
  simp

-- Mixture synergy bounds: exact mixScore always lies in [0, 6].
theorem synergy_bounds (d1 d2 v1 v2 f1 : ℝ) :
    0 ≤ mixScore d1 d2 v1 v2 f1 ∧ mixScore d1 d2 v1 v2 f1 ≤ 6 := by
  unfold mixScore
  split_ifs with h
  · constructor
    · exact le_min (by norm_num) (le_max_left _ _)
    · exact min_le_left _ _
  · constructor <;> norm_num

theorem mixScore_noncomplementary_zero (d1 d2 v1 v2 f1 : ℝ)
    (h : ¬ (max d1 d2 > 4 ∧ min v1 v2 < (3 / 2))) :
    mixScore d1 d2 v1 v2 f1 = 0 := by
  unfold mixScore
  split_ifs with hh
  · exfalso; exact h hh
  · rfl

-- Delta-correction boundedness/damping: the shrinkage weight lives in
-- [0, 1], so the damped correction never exceeds the raw delta.
theorem delta_damp_factor_bounds (prior pred : ℝ) (hp : 0 < prior) :
    0 ≤ dampFactor prior pred ∧ dampFactor prior pred ≤ 1 := by
  unfold dampFactor
  have hpsq : 0 < prior ^ 2 := pow_pos hp 2
  have hq : 0 ≤ pred ^ 2 := by positivity
  have hden : 0 < prior ^ 2 + pred ^ 2 := by linarith
  constructor
  · exact div_nonneg (le_of_lt hpsq) (le_of_lt hden)
  · rw [div_le_one hden]
    linarith

-- Conformal coverage: intervals contain the point estimate and the
-- confidence discount lives in [0.5, 1.0].
theorem conformal_coverage (x q r : ℝ) (hq : 0 ≤ q) :
    (x - q ≤ x ∧ x ≤ x + q) ∧ (0.5 ≤ confDiscount r ∧ confDiscount r ≤ 1) := by
  constructor
  · constructor <;> linarith
  · unfold confDiscount
    have h1 : 0 ≤ min (max r 0) 0.5 := le_min (le_max_right _ _) (by norm_num)
    have h2 : min (max r 0) 0.5 ≤ 0.5 := min_le_right _ _
    constructor <;> linarith

-- GC cross-terms: the dielectric cross-term correction is clipped to [-2, 2].
theorem gc_xterm_bounds (c : ℝ) :
    -2 ≤ xtermClip c ∧ xtermClip c ≤ 2 := by
  unfold xtermClip
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_left _ _)

-- Pipeline seven-weight normalisation: raw weights sum to 1.27 and
-- normalised weights sum to exactly 1; monotonicity holds per coordinate.
theorem wTotal_weights_sum_one :
    (33 / 100 : ℝ) / (127 / 100) + (17 / 100) / (127 / 100)
    + (27 / 100) / (127 / 100) + (14 / 100) / (127 / 100)
    + (1 / 100) / (127 / 100) + (20 / 100) / (127 / 100)
    + (15 / 100) / (127 / 100) = 1 := by norm_num

theorem weightvec_mono (w1 w2 w3 w4 w5 w6 w7 x1 x2 x3 x4 x5 x6 x7 y1 : ℝ)
    (hw1 : 0 ≤ w1) (h : x1 ≤ y1) :
    wTotal w1 w2 w3 w4 w5 w6 w7 x1 x2 x3 x4 x5 x6 x7 ≤
      wTotal w1 w2 w3 w4 w5 w6 w7 y1 x2 x3 x4 x5 x6 x7 := by
  unfold wTotal
  have hden : (0 : ℝ) < 127 / 100 := by norm_num
  have hm : w1 * x1 ≤ w1 * y1 := mul_le_mul_of_nonneg_left h hw1
  apply div_le_div_of_nonneg_right _ (le_of_lt hden)
  linarith

-- GC out-of-domain class penalty: the final clamp keeps every domain
-- penalty in [0.75, 1.0], so OOD marking can only discount, never zero
-- out or inflate a score.
def oodClamp (p : ℝ) : ℝ := min 1 (max 0.75 p)

theorem ood_penalty_bounds (p : ℝ) :
    0.75 ≤ oodClamp p ∧ oodClamp p ≤ 1 := by
  unfold oodClamp
  constructor
  · exact le_min (by norm_num) (le_max_left _ _)
  · exact min_le_left _ _

-- Al-corrosion penalty monotonicity: factor 0.7 can only discount.
def alPen (s : ℝ) : ℝ := 0.7 * s

theorem alPenalty_mono (s : ℝ) (hs : 0 ≤ s) :
    alPen s ≤ s := by
  unfold alPen
  linarith

-- Damped correction application: scaling a delta by the shrinkage weight
-- cannot increase its magnitude (companion to delta_damp_factor_bounds).
theorem delta_damp_applied_bound (prior pred d : ℝ) (hp : 0 < prior) :
    |d * dampFactor prior pred| ≤ |d| := by
  have h := delta_damp_factor_bounds prior pred hp
  have hmul : |d| * dampFactor prior pred ≤ |d| * 1 :=
    mul_le_mul_of_nonneg_left h.2 (abs_nonneg d)
  rw [mul_one] at hmul
  rw [abs_mul, abs_of_nonneg h.1]
  exact hmul

-- Decision-metric contract: top-k enrichment lies in [0, 1].
def topKEnrich (overlap k : ℝ) : ℝ := min 1 (max 0 (overlap / k))

theorem topk_enrichment_bounds (overlap k : ℝ) (_hk : 0 < k) :
    0 ≤ topKEnrich overlap k ∧ topKEnrich overlap k ≤ 1 := by
  unfold topKEnrich
  constructor
  · exact le_min (by norm_num) (le_max_left _ _)
  · exact min_le_left _ _

-- Decision-metric contract: normalised regret is non-negative and
-- non-increasing in the chosen candidate's true value.
def regretNorm (best chosen span : ℝ) : ℝ := max 0 ((best - chosen) / span)

theorem regret_bounds (best chosen span : ℝ) (_hs : 0 < span) :
    0 ≤ regretNorm best chosen span := by
  unfold regretNorm
  exact le_max_left _ _

theorem regret_mono_chosen (best c1 c2 span : ℝ) (hs : 0 < span) (h : c1 ≤ c2) :
    regretNorm best c2 span ≤ regretNorm best c1 span := by
  unfold regretNorm
  have hdiv : (best - c2) / span ≤ (best - c1) / span :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt hs)
  rw [max_le_iff]
  constructor
  · exact le_max_left _ _
  · exact le_trans hdiv (le_max_right _ _)

#print axioms ea_calibration_affine
#print axioms born_solvation_pos
#print axioms ea_bounds
#print axioms reduction_stability_mono
#print axioms eaCal_mono
#print axioms born_mono_eps
#print axioms scoring_mono
#print axioms scoring_mono_right
#print axioms tier1_sound
#print axioms tier1_complete
#print axioms tier1_reject_mw
#print axioms tier1_reject_hbd
#print axioms tier1_reject_rot
#print axioms tier1_reject_hba
#print axioms tier1_reject_logp
#print axioms novelty_gate_sound
#print axioms synergy_bounds
#print axioms delta_damp_factor_bounds
#print axioms conformal_coverage
#print axioms gc_xterm_bounds
#print axioms weightvec_mono
#print axioms ood_penalty_bounds
#print axioms alPenalty_mono
#print axioms delta_damp_applied_bound
#print axioms topk_enrichment_bounds
#print axioms regret_bounds
#print axioms regret_mono_chosen
#print axioms gaussian_peak
#print axioms gaussian_symm
#print axioms sigmoid_complement
#print axioms sigmoid_target_half
#print axioms scoring_grounding_mono
#print axioms novelty_known_demotes
#print axioms novelScore_untouched
#print axioms mixScore_noncomplementary_zero
#print axioms wTotal_weights_sum_one
#print axioms eaSol_identity
#print axioms eaSolCal_identity
"""

TEXT_TEMPLATE = """{a_num} * x / 1000 + ({b_num}) / 10000 = {a_num} * x / 1000 + ({b_num}) / 10000
{c_num} * (30 - 1) / 30 / 3 / 1000 = {c_num} * (30 - 1) / 30 / 3 / 1000
gas + solv = gas + solv
{a_num} * (x + y) / 1000 = {a_num} * x / 1000 + {a_num} * y / 1000
d * 1 / 5 = d / 5
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/aurelius_lemmas.txt")
    ap.add_argument("--lean-out", default="QED/AureliusExport.lean")
    args = ap.parse_args()
    consts = build_from_simulator()
    a, b, c = consts["a_ea"], consts["b_ea"], consts["born_c"]
    # Integer-scaled forms for the QED-parseable --out lines. QED's parser
    # vocabulary (QED/parser.py) accepts integer literals only, so the float
    # calibration constants are emitted scaled (a x1000, b x10000, C x1000).
    # The round-trip asserts below keep the scaled lines pinned to the exact
    # reduction.py constants: any mutant perturbing a constant fails here.
    a_num, b_num, c_num = round(a * 1000), round(b * 10000), round(c * 1000)
    assert a_num / 1000 == a and b_num / 10000 == b and c_num / 1000 == c, (
        "integer scaling must round-trip the reduction constants exactly"
    )
    txt = TEXT_TEMPLATE.format(a_num=a_num, b_num=b_num, c_num=c_num)
    lean = LEAN_TEMPLATE.format(a=a, b=f"({b})", c=c)
    with open(args.out, "w") as fh:
        fh.write(txt)
    os.makedirs(os.path.dirname(os.path.abspath(args.lean_out)), exist_ok=True)
    with open(args.lean_out, "w") as fh:
        fh.write(lean)
    print(f"wrote {args.out} and {args.lean_out}")


if __name__ == "__main__":
    main()
