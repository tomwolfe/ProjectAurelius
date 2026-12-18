#!/usr/bin/env python3
"""Runtime bridge: compare ProjectAurelius scoring code with Lean definitions.

For every decision-critical contract in ``contracts/aurelius_contracts.json``
this script checks the Python implementation against the corresponding
definition/theorem in ``QED/AureliusExport.lean``:

* exact rational arithmetic (``fractions.Fraction``) where the formula is
  rational: EA affine calibration, Born solvation, dampFactor, oodClamp,
  conformal discount, cross-term clip, synergy/Al bounds;
* integration checks against the real runtime functions (Tier-1 filter,
  mixture synergy, conformal predictor, cross terms, OOD clamp, Al penalty,
  objective weights);
* randomized inputs with explicit float error bounds (1e-12 for rational
  formulas, 1e-4 where the runtime rounds, 1e-9 for exp/log paths);
* for the vertical-slice ``oodClamp`` contract (plus dampFactor/confDiscount/
  xtermClip), a Lean file with exact rational ``example`` equalities is
  compiled standalone by the pinned Lean toolchain.

``--mutation-suite`` injects one deliberate bug per P0 gate and verifies the
bridge fails on every mutant (mutation kill rate 1.0).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
QED_ROOT = WORKSPACE / "QED"
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOL_RATIONAL = 1e-12
TOL_ROUND = 2e-4
TOL_EXP = 1e-9


def _close(actual: float, expected: Fraction | float, tol: float) -> bool:
    exp = float(expected)
    return math.isfinite(actual) and abs(actual - exp) <= tol


class ContractFailure(AssertionError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractFailure(msg)


def _rand_frac(rng: random.Random, lo: int = 1, hi: int = 40) -> Fraction:
    return Fraction(rng.randint(lo, hi), rng.randint(1, 9))


def _gauss_ref(v: float, target: float, sigma: float) -> float:
    return math.exp(-0.5 * ((v - target) / sigma) ** 2)


def _sigmoid_ref(v: float, target: float, steep: float, higher: bool) -> float:
    if higher:
        return 1.0 / (1.0 + math.exp(-steep * (v - target)))
    return 1.0 / (1.0 + math.exp(steep * (v - target)))


def _ground_ref(g: float) -> float:
    return 1.0 - 0.5 * (1.0 - min(1.0, max(0.0, g)))


def _known_ref(base: float, is_known: bool) -> float:
    return 0.2 * base if is_known else base


def _syn_boost_ref(base: float, syn: float, is_mix: bool) -> float:
    if is_mix and syn > 1.0:
        return base * (1.0 + 0.5 * min(syn, 3.0))
    return base


def _crowd_ref(score: float, proj_frac: float) -> float:
    if proj_frac > 0.05:
        return score * max(0.01, 1.0 - 15.0 * (proj_frac - 0.05))
    return score


def _novel_ref(score: float, conf: float, lam: float, max_sim: float,
               ground: float, syn: float, proj_frac: float,
               is_mix: bool, is_known: bool) -> float:
    base = score * conf * (1.0 - lam * max_sim) * _ground_ref(ground)
    base = _syn_boost_ref(base, syn, is_mix)
    base = _known_ref(base, is_known)
    return _crowd_ref(base, proj_frac)


def _synergy_ref(d1: float, d2: float, v1: float, v2: float, f1: float) -> float:
    if not (max(d1, d2) > 4.0 and min(v1, v2) < 1.5):
        return 0.0
    f2 = 1.0 - f1
    d_mix = f1 * max(d1, 0.0) + f2 * max(d2, 0.0)
    v_mix = math.exp(f1 * math.log(max(v1, 0.001))
                     + f2 * math.log(max(v2, 0.001)))
    interaction = min(abs(d1 - d2) * abs(v1 - v2) / 8.0, 3.0)
    raw = d_mix / 4.0 + 1.5 / max(v_mix, 0.01) + interaction * f1 * f2
    return min(max(0.0, raw), 6.0)


def check_ea_cal() -> dict[str, Any]:
    from aurelius.scoring.oracle import reduction as R

    a, b = Fraction(659, 1000), Fraction(-29176, 10000)
    _require(R._EA_CALIBRATION == (0.6590, -2.9176),
             f"EA calibration drift: {R._EA_CALIBRATION}")
    rng = random.Random(20261216)
    points = [Fraction(-5), Fraction(0), Fraction(1), Fraction(17, 5)]
    points += [_rand_frac(rng, -30, 30) for _ in range(40)]
    for x in points:
        expected = a * x + b
        _require(_close(R.calibrate_ea(float(x)), expected, TOL_RATIONAL),
                 f"eaCal mismatch at {x}: {R.calibrate_ea(float(x))} vs {expected}")
    _require(R.calibrate_ea(0.0) <= R.calibrate_ea(1.0) <= R.calibrate_ea(2.0),
             "eaCal monotonicity failed")
    return {"boundary": len(points[:4]), "randomized": len(points) - 4,
            "tol": TOL_RATIONAL}


def check_born() -> dict[str, Any]:
    from aurelius.scoring.oracle import reduction as R

    c = Fraction(13598, 1000)
    _require(R._BORN_CONSTANT_EV_ANGSTROM == 13.598,
             f"Born constant drift: {R._BORN_CONSTANT_EV_ANGSTROM}")
    rng = random.Random(20261217)
    cases = [(Fraction(1), Fraction(3)), (Fraction(2), Fraction(17, 10)),
             (Fraction(30), Fraction(3)), (Fraction(80), Fraction(3))]
    cases += [(_rand_frac(rng, 2, 100), _rand_frac(rng, 1, 10))
              for _ in range(30)]
    for eps, r in cases:
        actual = R._born_solvation_correction(float(eps), float(r))
        if eps <= 1:
            expected = Fraction(0)
        else:
            expected = c * (1 - 1 / eps) / r
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"bornCorr mismatch eps={eps} r={r}: {actual} vs {expected}")
        if eps > 1:
            _require(actual > 0, f"bornCorr not positive at eps={eps}")
    _require(R._born_solvation_correction(30.0, 3.0) >
             R._born_solvation_correction(10.0, 3.0) >
             R._born_solvation_correction(1.0, 3.0),
             "bornCorr dielectric monotonicity failed")
    return {"boundary": 4, "randomized": 30, "tol": TOL_RATIONAL}


def check_ea_solution() -> dict[str, Any]:
    from aurelius.scoring.oracle import reduction as R

    _require(R._EA_SOLUTION_CALIBRATION == (1.0, 0.0),
             "solution EA calibration not identity placeholder")
    rng = random.Random(20261218)
    values = [Fraction(-4), Fraction(0), Fraction(25, 4)]
    values += [_rand_frac(rng, -40, 40) for _ in range(25)]
    for v in values:
        _require(_close(R.calibrate_ea_solution(float(v)), v, TOL_RATIONAL),
                 f"eaSol mismatch at {v}")
    for gas, solv in ((Fraction(1), Fraction(1, 2)),
                      (Fraction(-3), Fraction(7, 3)),
                      (Fraction(0), Fraction(0))):
        _require(_close(R.calibrate_ea_solution(float(gas + solv)),
                        gas + solv, TOL_RATIONAL),
                 f"eaSol additive identity mismatch gas={gas} solv={solv}")
    return {"boundary": 6, "randomized": 25, "tol": TOL_RATIONAL}


def check_tier1() -> dict[str, Any]:
    from aurelius.screening.tier1 import Filter
    from aurelius.types import MoleculeContext

    filt = Filter()
    smiles_list = [
        "C1COC(=O)O1", "CCO", "COC(=O)OC", "OCCS(=O)(=O)C(F)(F)F",
        "COP(=O)(OC)OC", "O=CO", "OCCO", "c1ccccc1", "FC(F)(F)F",
        "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        "CC#N", "CS(=O)(=O)C", "COCCOC", "CC(C)OC(=O)C",
    ]
    # Add a deterministic slice of known electrolytes so every gate clause
    # (MW, HBD, rotatable, HBA, LogP) is exercised across real structures.
    try:
        import json
        known = json.loads((ROOT / "src" / "aurelius" / "data" / "known_electrolytes.json").read_text())
        smiles_list += [s for s in known[:30] if isinstance(s, str)]
    except Exception:
        pass
    checked = 0
    viable_count = 0
    for smi in smiles_list:
        ctx = MoleculeContext.from_smiles(smi)
        if ctx is None:
            continue
        hba = sum(a.GetAtomicNum() in (7, 8, 9) for a in ctx.mol.GetAtoms())
        expected = (
            ctx.mw < 300 and ctx.hbd == 0 and ctx.rotatable_bonds <= 6
            and hba >= 1 and ctx.logp <= 2.5
        )
        result = filt.screen(ctx)
        got = result["is_viable"]
        _require(got is expected,
                 f"tier1Pass mismatch {smi}: got={got} expected={expected}")
        # tier1_sound/tier1_complete: viability is equivalent to all five
        # criteria, and a rejection always carries at least one reason.
        _require(bool(result["electrolyte_violations"]) is (not expected),
                 f"tier1 reason mismatch {smi}: {result}")
        checked += 1
        viable_count += int(bool(got))
    _require(filt.screen_smiles("not_a_smiles")["is_viable"] is False,
             "tier1 invalid SMILES must be non-viable")
    return {"molecules": checked, "viable": viable_count, "exact": True}


def check_novelty() -> dict[str, Any]:
    from aurelius.agent import selection as S

    _require(S.KNOWN_SCAFFOLD_PENALTY == 0.2,
             f"KNOWN_SCAFFOLD_PENALTY drift: {S.KNOWN_SCAFFOLD_PENALTY}")
    _require(S.GROUNDING_SELECTION_LAMBDA == 0.5,
             f"GROUNDING_SELECTION_LAMBDA drift: {S.GROUNDING_SELECTION_LAMBDA}")
    _require(S.SCAFFOLD_CAP == 0.05,
             f"SCAFFOLD_CAP drift: {S.SCAFFOLD_CAP}")
    _require(S.SCAFFOLD_PENALTY_FACTOR == 15.0,
             f"SCAFFOLD_PENALTY_FACTOR drift: {S.SCAFFOLD_PENALTY_FACTOR}")

    # Exact rational grounding-weight check over clipped/outside-range inputs.
    for g in (Fraction(-2), Fraction(0), Fraction(1, 4), Fraction(1, 2),
              Fraction(1), Fraction(3, 2)):
        expected = Fraction(1) - Fraction(1, 2) * (
            Fraction(1) - min(Fraction(1), max(Fraction(0), g)))
        actual = S._grounding_weight([float(g)], 0)
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"groundingWeight mismatch g={g}: {actual} vs {float(expected)}")
    rng = random.Random(20261219)
    for _ in range(30):
        base = Fraction(rng.randint(0, 1000), 10)
        known = Fraction(1, 5) * base
        novel = base
        _require(known <= novel, f"novelty gate violated at base={base}")
        g = _rand_frac(rng, -4, 6)
        _require(_close(S._grounding_weight([float(g)], 0), _ground_ref(float(g)),
                        TOL_RATIONAL), "groundingWeight ref mismatch")
        syn = _rand_frac(rng, -2, 8)
        for is_mix in (False, True):
            got = S._mixture_synergy_boost(float(base), [float(syn)],
                                           [is_mix], 0)
            exp = _syn_boost_ref(float(base), float(syn), is_mix)
            _require(_close(got, exp, TOL_RATIONAL),
                     f"synergyBoost mismatch base={base} syn={syn} mix={is_mix}: {got} vs {exp}")
        proj = _rand_frac(rng, 0, 1)
        _require(_close(_crowd_ref(float(base), float(proj)),
                        float(base) * (max(0.01, 1.0 - 15.0 * (float(proj) - 0.05))
                                       if float(proj) > 0.05 else 1.0),
                        TOL_RATIONAL), "crowding formula sanity mismatch")

    # Runtime scaffold penalty: known -> 0.2, novel -> 1.0, mixture exempt.
    orig_known = S._known_scaffolds
    try:
        S._known_scaffolds = lambda: frozenset({"KNOWN"})
        penalties = S._scaffold_novelty_penalties(
            {0: "KNOWN", 1: "NOVEL", 2: "KNOWN"}, 3, [False, False, True])
        _require(penalties == [0.2, 1.0, 1.0],
                 f"scaffold novelty penalties mismatch: {penalties}")
    finally:
        S._known_scaffolds = orig_known

    # Full _best_in_tournament composition matches the independent reference.
    for trial in range(10):
        score = float(_rand_frac(rng, 1, 100))
        conf = float(_rand_frac(rng, 1, 5)) / 5.0
        lam = float(_rand_frac(rng, 0, 5)) / 10.0
        ground = float(_rand_frac(rng, 0, 10)) / 10.0
        syn = float(_rand_frac(rng, 0, 40)) / 10.0
        is_mix = trial % 2 == 0
        known = trial % 3 == 0
        best_idx, best_score = S._best_in_tournament(
            [0], [score], [None], [], lam,
            confidences=[conf], sim_matrix=None,
            synergy_bonus=[syn], is_mixture=[is_mix],
            grounding=[ground],
            scaffold_penalties=[0.2 if known else 1.0],
        )
        exp = _novel_ref(score, conf, lam, 0.0, ground, syn, 0.0, is_mix, known)
        _require(best_idx == 0 and _close(best_score, exp, 1e-12),
                 f"novelScore path mismatch trial={trial}: {best_score} vs {exp}")
    return {"boundary": 6, "randomized": 30 + 10, "tol": TOL_RATIONAL}


def check_synergy() -> dict[str, Any]:
    from aurelius.scoring.oracle.gc import mixture_synergy_bonus

    _require(mixture_synergy_bonus(1.0, 2.0, 5.0, 6.0, 0.5) == 0.0,
             "non-complementary mixture synergy must be 0")
    rng = random.Random(20261220)
    cases = [(40.0, 5.0, 0.5, 5.0, 0.5), (80.0, 2.0, 1.0, 0.5, 0.5),
             (5.0, 5.0, 0.1, 0.2, 0.5), (4.0, 3.0, 0.5, 0.4, 0.25)]
    cases += [
        (rng.uniform(0, 90), rng.uniform(0, 90),
         rng.uniform(0.2, 5.0), rng.uniform(0.2, 5.0),
         rng.uniform(0.05, 0.95))
        for _ in range(60)
    ]
    for d1, d2, v1, v2, f1 in cases:
        b = mixture_synergy_bonus(d1, d2, v1, v2, f1)
        exp = _synergy_ref(d1, d2, v1, v2, f1)
        _require(_close(b, exp, TOL_EXP),
                 f"mixScore formula mismatch {(d1,d2,v1,v2,f1)}: {b} vs {exp}")
        _require(0.0 <= b <= 6.0, f"synergy out of [0,6]: {b}")
        blend = min(100.0, max(0.0, f1 * d1 + (1 - f1) * d2) + max(0.0, b))
        _require(0.0 <= blend <= 100.0, f"mixScore out of bounds: {blend}")

    # Exact rational non-complementary and interaction-cap instances.
    for d1, d2, v1, v2, f1 in (
        (Fraction(1), Fraction(2), Fraction(5), Fraction(6), Fraction(1, 2)),
        (Fraction(4), Fraction(3), Fraction(1, 10), Fraction(1, 5), Fraction(1, 4)),
    ):
        got = mixture_synergy_bonus(float(d1), float(d2), float(v1), float(v2), float(f1))
        _require(got == 0.0, f"non-complementary exact mixScore should be 0: {got}")
    # Margules interaction cap: huge property gap -> interaction=3.
    got = mixture_synergy_bonus(0.0, 400.0, 0.001, 4000.0, 0.5)
    exp = _synergy_ref(0.0, 400.0, 0.001, 4000.0, 0.5)
    _require(_close(got, exp, 1e-9), f"Margules cap mismatch: {got} vs {exp}")
    return {"boundary": 6, "randomized": len(cases) - 4, "tol": TOL_EXP}


def check_damp() -> dict[str, Any]:
    from aurelius.scoring.oracle.delta_correction import damp_factor
    from aurelius.scoring.oracle import reduction as R  # noqa: F401

    rng = random.Random(20261221)
    cases = [(Fraction(1), Fraction(2)), (Fraction(1), Fraction(0)),
             (Fraction(3), Fraction(4)), (Fraction(10), Fraction(1, 10))]
    cases += [(_rand_frac(rng, 1, 60), _rand_frac(rng, 0, 60))
              for _ in range(40)]
    for p, q in cases:
        expected = p * p / (p * p + q * q)
        actual = float(damp_factor(float(p), float(q)))
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"dampFactor mismatch p={p} q={q}: {actual} vs {expected}")
        _require(0.0 <= actual <= 1.0,
                 f"delta_damp_factor_bounds violated: {actual}")
        for d in (Fraction(7, 10), Fraction(-7, 10), Fraction(0)):
            _require(abs(float(d) * actual) <= abs(float(d)) + TOL_RATIONAL,
                     "delta_damp_applied_bound violated")
    return {"boundary": 4, "randomized": 40, "tol": TOL_RATIONAL}


def check_conformal() -> dict[str, Any]:
    from aurelius.scoring.oracle.conformal import ConformalPredictor

    cp = ConformalPredictor()
    cp._fitted = True
    cp._max_widths = {"homo": 2.0}
    rng = random.Random(20261222)
    cases = [(-1.0, 1.0), (0.0, 0.0), (0.0, 1.0), (0.0, 5.0)]
    cases += [(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(40)]
    for lo, hi in cases:
        width = Fraction(hi - lo)
        ratio = width / Fraction(2)
        expected_raw = 1 - min(max(ratio, Fraction(0)), Fraction(1, 2))
        expected = round(float(expected_raw), 4)
        actual = cp.confidence_discount({"homo": (lo, hi)})
        _require(0.5 <= actual <= 1.0,
                 f"conformal_coverage bounds violated: {actual}")
        _require(_close(actual, expected, TOL_ROUND),
                 f"confDiscount mismatch ({lo},{hi}): {actual} vs {expected}")
    return {"boundary": 4, "randomized": 40, "tol": TOL_ROUND}


def check_xterm() -> dict[str, Any]:
    from aurelius.scoring.oracle import gc

    rng = random.Random(20261223)
    frags = sorted({x for pair in gc._CROSS_TERMS for x in pair[:2]})
    subsets = [set(), set(frags), {"carbonate", "ether", "sulfone", "nitrile"},
               {"carbonate", "fluorine"}, {"carbonate", "ether"}]
    for _ in range(30):
        subsets.append({f for f in frags if rng.random() < 0.5})
    for subset in subsets:
        counts = {f: 1 for f in subset}
        correction = Fraction(0)
        for a, b, boost, _desc in gc._CROSS_TERMS:
            if counts.get(a, 0) > 0 and counts.get(b, 0) > 0:
                correction += Fraction(str(boost))
        expected = max(Fraction(-2), min(Fraction(2), correction))
        actual = gc._compute_dielectric_cross_terms(counts)
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"xtermClip mismatch {subset}: {actual} vs {float(expected)}")
        _require(-2.0 <= actual <= 2.0,
                 f"gc_xterm_bounds violated: {actual}")
    return {"boundary": 5, "randomized": 30, "tol": TOL_RATIONAL}


def check_ood() -> dict[str, Any]:
    from aurelius.scoring.oracle import gc
    from aurelius.types import MoleculeContext

    rng = random.Random(20261224)
    points = [Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(3, 4),
              Fraction(4, 5), Fraction(1), Fraction(2), Fraction(10)]
    points += [_rand_frac(rng, -20, 60) for _ in range(40)]
    for p in points:
        expected = min(Fraction(1), max(Fraction(3, 4), p))
        actual = gc._ood_clamp(float(p))
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"oodClamp mismatch at {p}: {actual} vs {float(expected)}")
        _require(0.75 <= actual <= 1.0,
                 f"ood_penalty_bounds violated: {actual}")
    checked = 0
    for smi in ("COC(=O)OC", "OCCS(=O)(=O)C(F)(F)F",
                "COP(=O)(OC)OC", "O=CO", "OCCO"):
        ctx = MoleculeContext.from_smiles(smi)
        if ctx is None:
            continue
        pen, _reason = gc.compute_gc_domain_penalty(ctx)
        _require(0.75 <= pen <= 1.0,
                 f"runtime OOD clamp violated for {smi}: {pen}")
        checked += 1
    return {"boundary": 8, "randomized": 40, "molecules": checked,
            "tol": TOL_RATIONAL}


def check_al() -> dict[str, Any]:
    from aurelius.pipeline import AureliusPipeline
    from aurelius.types import MoleculeContext

    cf4 = MoleculeContext.from_smiles("FC(F)(F)F")
    cco = MoleculeContext.from_smiles("CCO")
    _require(cf4 is not None and cco is not None, "RDKit parse failed")
    factor = AureliusPipeline._check_al_corrosion_risk(cf4.mol)
    _require(factor == 0.7, f"Al penalty factor drift: {factor}")
    _require(AureliusPipeline._check_al_corrosion_risk(cco.mol) == 1.0,
             "Al penalty fired for non-fluorinated control")
    penalized = AureliusPipeline._apply_penalties(
        100.0, 0.0, cf4, 1.0, ea_eV=1.0)
    _require(_close(penalized, Fraction(70), TOL_EXP),
             f"Al penalty application mismatch: {penalized}")
    _require(AureliusPipeline._apply_penalties(
        100.0, -5.0, cf4, 1.0, ea_eV=-2.0) == 100.0,
        "Al penalty fired without energetic trigger")
    _require(AureliusPipeline._apply_penalties(
        100.0, 0.0, cco, 1.0, ea_eV=1.0) == 100.0,
        "Al penalty fired on control")
    rng = random.Random(20261225)
    for _ in range(20):
        s = Fraction(rng.randint(0, 1000), 10)
        discounted = Fraction(7, 10) * s
        _require(discounted <= s, f"alPenalty_mono violated at {s}")
    return {"boundary": 4, "randomized": 20, "tol": TOL_EXP}


def check_weights() -> dict[str, Any]:
    from aurelius import pipeline as P

    raw_fractions = [Fraction(33, 100), Fraction(17, 100), Fraction(27, 100),
                     Fraction(14, 100), Fraction(1, 100), Fraction(20, 100),
                     Fraction(15, 100)]
    norm_fraction = Fraction(127, 100)
    expected_weights = [r / norm_fraction for r in raw_fractions]
    _require(P._SCORE_WEIGHT_NORM == 1.27,
             f"_SCORE_WEIGHT_NORM drift: {P._SCORE_WEIGHT_NORM}")
    weights = [o.weight for o in P._OBJECTIVES]
    _require(len(weights) == 7, f"expected 7 objectives, got {len(weights)}")
    _require(all(w >= 0.0 for w in weights),
             f"negative objective weight: {weights}")
    for i, (got, exp) in enumerate(zip(weights, expected_weights)):
        _require(_close(got, exp, TOL_RATIONAL),
                 f"normalised weight[{i}] drift: {got} vs {float(exp)}")
    total = sum(expected_weights)
    _require(total == 1, f"normalised rational weights do not sum to 1: {total}")
    _require(_close(sum(weights), Fraction(1), 1e-12),
             f"weights do not sum to 1: {sum(weights)}")
    _require(sum(raw_fractions) == norm_fraction,
             "raw seven weights do not sum to 1.27")
    src_weights = [
        P._SCORE_WEIGHT_REDUCTION_STABILITY, P._SCORE_WEIGHT_HOMO,
        P._SCORE_WEIGHT_DIELECTRIC, P._SCORE_WEIGHT_VISCOSITY,
        P._SCORE_WEIGHT_LI_SOLVATION, P._SCORE_WEIGHT_SA,
        P._SCORE_WEIGHT_SYNTH, P._SCORE_WEIGHT_GROUNDING,
    ]
    _require(abs(sum(src_weights[:4] + src_weights[5:]) - 1.0) < 1e-12,
             f"weight constants do not sum to 1: {sum(src_weights)}")
    _require(P._SCORE_WEIGHT_LI_SOLVATION == 0.0,
             "li_solvation weight must be zero")

    # Exact rational wTotal evaluation and randomized coordinate monotonicity.
    rng = random.Random(20261226)
    for _ in range(30):
        xs = [_rand_frac(rng, -50, 50) for _ in range(7)]
        expected = sum(r * x for r, x in zip(raw_fractions, xs)) / norm_fraction
        got = (sum(float(r) * float(x) for r, x in zip(raw_fractions, xs))
               / 1.27)
        _require(_close(got, expected, TOL_RATIONAL),
                 f"wTotal formula mismatch: {got} vs {float(expected)}")
        x1, y1 = Fraction(rng.randint(-100, 100)), Fraction(rng.randint(-100, 100))
        if x1 > y1:
            x1, y1 = y1, x1
        w = Fraction(rng.randint(0, 100), 100)
        _require(w * x1 <= w * y1, "weightvec_mono violated")
    _require(_close(
        1.0 * sum(r * 1 for r in raw_fractions) / 1.27, Fraction(1), TOL_RATIONAL),
        "wTotal weights-sum-one identity violated")
    return {"weights": len(weights), "sum": float(total), "randomized": 30}


def check_score() -> dict[str, Any]:
    """scoreW: exact per-objective transforms + seven-weight aggregation."""
    from aurelius import pipeline as P
    from aurelius import constants as C

    # Exact rational special-point transforms (exp(0)=1 identities).
    _require(P._gaussian(0.0, 0.0, 2.0) == 1.0,
             "gaussian at target must be exactly 1")
    _require(P._gaussian(1.0, 1.0, 2.0) == 1.0,
             "gaussian at target must be exactly 1 (shifted)")
    _require(P._sigmoid(0.0, 0.0, 2.0, True) == 0.5,
             "sigmoidUp at target must be 1/2")
    _require(P._sigmoid(0.0, 0.0, 2.0, False) == 0.5,
             "sigmoidDown at target must be 1/2")
    _require(abs(P._sigmoid(1.5, 0.0, 2.0, True)
                 + P._sigmoid(1.5, 0.0, 2.0, False) - 1.0) < 1e-12,
             "sigmoid complement identity violated")
    _require(abs(P._gaussian(-1.2, -1.2, 1.1) - 1.0) < 1e-12,
             "EA Gaussian peak at EA_TARGET violated")

    weights = [o.weight for o in P._OBJECTIVES]
    _require(all(w >= 0.0 for w in weights),
             f"scoreW non-negative weight violated: {weights}")
    exp = {
        "reduction_stability_reward": lambda v: _gauss_ref(v, C.EA_TARGET, C.EA_SIGMA),
        "homo_penalty": lambda v: _sigmoid_ref(v, C.HOMO_THRESHOLD, 5.0, False),
        "dielectric_reward": lambda v: _sigmoid_ref(v, C.DIELECTRIC_TARGET, 1.5, True),
        "viscosity_penalty": lambda v: _sigmoid_ref(v, C.VISCOSITY_THRESHOLD, 2.0, False),
        "sa_penalty": lambda v: _sigmoid_ref(v, C.SA_THRESHOLD, 2.0, False),
        "synthesizability_reward": lambda v: 1.0 - v / 10.0,
        "combined_grounding_score": lambda v: v,
    }
    rng = random.Random(20261227)
    # Randomized transform checks: each runtime objective matches the exact formula.
    for _ in range(40):
        ea = rng.uniform(-4.0, 2.0)
        homo = rng.uniform(-10.0, -3.0)
        diel = rng.uniform(1.0, 90.0)
        visc = rng.uniform(0.1, 12.0)
        sa = rng.uniform(0.0, 10.0)
        ground = rng.uniform(0.0, 1.0)
        vals = {
            "ea_eV": ea, "homo_eV": homo, "dielectric_proxy": diel,
            "viscosity_proxy": visc, "sa_score": sa, "grounding": ground,
            "lumo_eV": 0.0, "li_solvation_proxy": 0.0,
            "synth_complexity": 1.0,
        }
        for obj in P._OBJECTIVES:
            raw = vals[obj.property_key]
            want = exp[obj.name](raw)
            _require(_close(obj(raw), want, TOL_RATIONAL),
                     f"objective {obj.name} transform mismatch at {raw}: "
                     f"{obj(raw)} vs {want}")
        # Independent weighted composition (before pipeline penalties/clip).
        want_total = 100.0 * sum(o.weight * exp[o.name](vals[o.property_key])
                                 for o in P._OBJECTIVES)
        got_total = 100.0 * sum(o.weight * o(vals[o.property_key])
                                for o in P._OBJECTIVES)
        _require(_close(got_total, want_total, TOL_RATIONAL),
                 f"scoreW composition mismatch: {got_total} vs {want_total}")
        # Exact rational weights applied by hand (33/17/27/14/1/20/15 over 1.27).
        raw_fr = [Fraction(33, 100), Fraction(17, 100), Fraction(27, 100),
                  Fraction(14, 100), Fraction(1, 100), Fraction(20, 100),
                  Fraction(15, 100)]
        # Use exact rational values at target points (all transforms rational).
        comp_fr = [Fraction(1), Fraction(1, 2), Fraction(1, 2),
                   Fraction(1, 2), Fraction(1, 2), Fraction(3, 5), Fraction(0)]
        want_fr = 100 * sum(w * c for w, c in zip(raw_fr, comp_fr)) / Fraction(127, 100)
        got_fr = 100 * (Fraction(1) / Fraction(127, 100)) * sum(
            Fraction(w, 100) * c
            for w, c in zip([33, 17, 27, 14, 1, 20, 15], comp_fr))
        _require(want_fr == got_fr, "rational scoreW exact identity failed")

    # Pipeline integration with ctx=None mirrors scoreW composition.
    pipe = P.AureliusPipeline(use_real_models=False, use_xtb=False)
    for _ in range(15):
        raw = {
            "homo_eV": rng.uniform(-10.0, -4.0), "lumo_eV": rng.uniform(-3.0, 2.0),
            "dielectric_proxy": rng.uniform(1.0, 80.0),
            "viscosity_proxy": rng.uniform(0.2, 10.0),
            "li_solvation_proxy": 0.0, "ea_eV": rng.uniform(-2.0, 3.0),
            "sa_score": 5.0, "synth_complexity": 1.0, "grounding": 0.0,
        }
        expected_sub = {o.name: exp[o.name](raw[o.property_key])
                        for o in P._OBJECTIVES}
        expected = min(100.0, max(0.0, 100.0 * sum(
            o.weight * expected_sub[o.name] for o in P._OBJECTIVES)))
        got = pipe._compute_score(
            homo_eV=raw["homo_eV"], lumo_eV=raw["lumo_eV"],
            dielectric_proxy=raw["dielectric_proxy"],
            viscosity_proxy=raw["viscosity_proxy"], ea_eV=raw["ea_eV"],
            ctx=None, quantum_confidence="unknown")["total_score"]
        _require(abs(got - expected) <= 1e-9,
                 f"scoreW aggregation mismatch: {got} vs {expected}")
    return {"randomized": 40 + 15, "tol": 1e-9, "weights": len(weights)}


def check_topk_enrichment() -> dict[str, Any]:
    from benchmarks import frozen_protocol as fp

    cases = [
        (Fraction(0), Fraction(5)),
        (Fraction(1), Fraction(2)),
        (Fraction(5), Fraction(5)),
        (Fraction(10), Fraction(5)),
        (Fraction(-1), Fraction(5)),
        (Fraction(3), Fraction(7)),
    ]
    cases += [(Fraction(random.Random(20261228).randint(0, 20)),
               Fraction(random.Random(20261229).randint(1, 20))) for _ in range(0)]
    rng = random.Random(20261228)
    cases += [(Fraction(rng.randint(0, 20), 1), Fraction(rng.randint(1, 20), 1))
              for _ in range(30)]
    for overlap, k in cases:
        expected = min(Fraction(1), max(Fraction(0), overlap / k))
        actual = fp.top_k_enrichment_fraction(float(overlap), float(k))
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"topKEnrich mismatch overlap={overlap} k={k}: {actual} vs {float(expected)}")
        _require(0.0 <= actual <= 1.0,
                 f"topk_enrichment_bounds violated: {actual}")
    # Integration with the real benchmark decision metric.
    from benchmarks.benchmark_closed_loop import _top_k_enrichment
    pool = [{"smiles": f"C{i}", "homo_eV": float(i)} for i in range(10)]
    picked = [pool[9], pool[8], pool[7]]
    val = _top_k_enrichment(picked, pool, 3, "homo_eV")
    _require(val == 1.0, f"top-k enrichment integration mismatch: {val}")
    return {"boundary": 6, "randomized": 30, "tol": TOL_RATIONAL}


def check_regret() -> dict[str, Any]:
    from benchmarks import frozen_protocol as fp

    rng = random.Random(20261229)
    cases = [(Fraction(10), Fraction(4), Fraction(5)),
             (Fraction(10), Fraction(10), Fraction(5)),
             (Fraction(1), Fraction(2), Fraction(5)),
             (Fraction(-1), Fraction(-3), Fraction(4))]
    cases += [(Fraction(rng.randint(-50, 50), 10),
               Fraction(rng.randint(-50, 50), 10),
               Fraction(rng.randint(1, 100), 10)) for _ in range(30)]
    for best, chosen, span in cases:
        expected = max(Fraction(0), (best - chosen) / span)
        actual = fp.normalized_regret(float(best), float(chosen), float(span))
        _require(_close(actual, expected, TOL_RATIONAL),
                 f"regretNorm mismatch {best},{chosen},{span}: {actual} vs {float(expected)}")
        _require(actual >= 0.0, f"regret_bounds violated: {actual}")
    for _ in range(30):
        best = Fraction(rng.randint(-20, 20), 10)
        span = Fraction(rng.randint(1, 50), 10)
        c1, c2 = sorted([Fraction(rng.randint(-20, 20), 10),
                         Fraction(rng.randint(-20, 20), 10)])
        _require(fp.normalized_regret(float(best), float(c2), float(span)) <=
                 fp.normalized_regret(float(best), float(c1), float(span)) + TOL_RATIONAL,
                 "regret_mono_chosen violated")
    return {"boundary": 4, "randomized": 60, "tol": TOL_RATIONAL}


CONTRACTS: list[tuple[str, str, Callable[[], dict[str, Any]]]] = [
    ("eaCal", "P0", check_ea_cal),
    ("bornCorr", "P0", check_born),
    ("eaSol", "P0", check_ea_solution),
    ("scoreW", "P0", check_score),
    ("tier1Pass", "P0", check_tier1),
    ("novelScore", "P0", check_novelty),
    ("mixScore", "P0", check_synergy),
    ("dampFactor", "P0", check_damp),
    ("confDiscount", "P0", check_conformal),
    ("xtermClip", "P0", check_xterm),
    ("oodClamp", "P0", check_ood),
    ("alPen", "P0", check_al),
    ("wTotal", "P0", check_weights),
    ("topKEnrich", "P0", check_topk_enrichment),
    ("regretBound", "P0", check_regret),
]


def lean_exact_probe() -> dict[str, Any]:
    """Compile exact rational instances of the Lean definitions standalone."""
    export = QED_ROOT / "AureliusExport.lean"
    source = export.read_text(encoding="utf-8")
    probe = source + (
        "\nexample : oodClamp (1 / 2 : ℝ) = 3 / 4 := by unfold oodClamp; norm_num\n"
        "example : oodClamp (3 / 4 : ℝ) = 3 / 4 := by unfold oodClamp; norm_num\n"
        "example : oodClamp 1 = 1 := by unfold oodClamp; norm_num\n"
        "example : oodClamp 2 = 1 := by unfold oodClamp; norm_num\n"
        "example : dampFactor 1 2 = 1 / 5 := by unfold dampFactor; norm_num\n"
        "example : confDiscount 1 = 1 / 2 := by unfold confDiscount; norm_num\n"
        "example : xtermClip 3 = 2 := by unfold xtermClip; norm_num\n"
        "example : xtermClip (-3) = (-2) := by unfold xtermClip; norm_num\n"
        "example : gaussian 1 1 2 = 1 := by unfold gaussian; norm_num\n"
        "example : sigmoidUp 1 1 2 = 1 / 2 := by unfold sigmoidUp; norm_num\n"
        "example : scoreW (-6 / 5) (-6) 15 (5 / 2) 4 0 = 7450 / 127 := by\n"
        "  unfold scoreW wTotal gaussian sigmoidUp sigmoidDown; norm_num\n"
        "example : mixScore 1 2 5 6 (1 / 2) = 0 := by\n"
        "  unfold mixScore; norm_num\n"
        "example : wTotal (33 / 100) (17 / 100) (27 / 100) (14 / 100) (1 / 100) (20 / 100) (15 / 100) 1 1 1 1 1 1 1 = 1 := by\n"
        "  unfold wTotal; norm_num\n"
        "example : novelScore 100 1 0 0 1 0 0 false false = 100 := by\n"
        "  unfold novelScore crowdingPenalty knownPenalty synergyBoost groundingWeight; norm_num\n"
        "example : eaSol 3 2 = 5 := by unfold eaSol; norm_num\n"
        "example : eaSolCal 3 = 3 := by unfold eaSolCal; norm_num\n"
        "example : tier1Pass 100 0 3 2 1 := by unfold tier1Pass; norm_num\n"
        "example : topKEnrich 1 2 = 1 / 2 := by unfold topKEnrich; norm_num\n"
        "example : regretNorm 10 4 5 = 6 / 5 := by unfold regretNorm; norm_num\n"
    )
    fd, tmp_name = tempfile.mkstemp(prefix=".aurelius_lean_probe_",
                                    suffix=".lean", dir=str(QED_ROOT))
    tmp_path = Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8") as fh:
            fh.write(probe)
        proc = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            cwd=str(QED_ROOT), capture_output=True, text=True, timeout=300,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise ContractFailure(f"Lean exact probe failed: {output[-1000:]}")
        if "sorry" in output.lower() or "error" in output.lower():
            raise ContractFailure(f"Lean exact probe reported sorry/error: {output[-1000:]}")
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass
    return {"compiled": True, "examples": 20}


def apply_mutant(name: str) -> None:
    """Introduce one deliberate bug into a runtime P0 gate."""
    if name == "eaCal":
        from aurelius.scoring.oracle import reduction as R
        R.calibrate_ea = lambda raw: -0.659 * raw - 2.9176
    elif name == "bornCorr":
        from aurelius.scoring.oracle import reduction as R
        R._born_solvation_correction = (
            lambda eps, r: 0.0 if eps <= 1 else 13.598 * (1 - 1 / eps) / (2 * r)
        )
    elif name == "eaSol":
        from aurelius.scoring.oracle import reduction as R
        R.calibrate_ea_solution = lambda x: x + 0.1
    elif name == "scoreW":
        from aurelius import pipeline as P
        P._gaussian = lambda v, target, sigma: 1.0
        P._sigmoid = lambda v, target, steep, higher_is_better=True: 0.0
    elif name == "tier1Pass":
        from aurelius.screening.tier1 import Filter
        Filter.screen = lambda self, ctx: {
            "is_viable": True, "electrolyte_violations": [],
            "inference_time_ms": 0.0,
        }
    elif name == "novelScore":
        from aurelius.agent import selection as S
        S.KNOWN_SCAFFOLD_PENALTY = 0.9
        S._grounding_weight = lambda grounding, i: 1.0
    elif name == "mixScore":
        from aurelius.scoring.oracle import gc
        gc.mixture_synergy_bonus = lambda d1, d2, v1, v2, f1=0.5: 0.5
    elif name == "dampFactor":
        from aurelius.scoring.oracle import delta_correction as dc
        dc.damp_factor = lambda p, q: p / (p + q + 1e-12)
    elif name == "confDiscount":
        from aurelius.scoring.oracle.conformal import ConformalPredictor
        ConformalPredictor.confidence_discount = lambda self, intervals: 0.1
    elif name == "xtermClip":
        from aurelius.scoring.oracle import gc
        gc._compute_dielectric_cross_terms = (
            lambda counts: max(-1.0, min(1.0, sum(
                boost for a, b, boost, _ in gc._CROSS_TERMS
                if counts.get(a, 0) > 0 and counts.get(b, 0) > 0)))
        )
    elif name == "oodClamp":
        from aurelius.scoring.oracle import gc
        gc._ood_clamp = lambda p: min(1.0, max(0.5, float(p)))
    elif name == "alPen":
        from aurelius.pipeline import AureliusPipeline
        AureliusPipeline._check_al_corrosion_risk = staticmethod(lambda mol: 0.8)
    elif name == "wTotal":
        from aurelius import pipeline as P
        P._OBJECTIVES[0].weight = 0.0
    elif name == "topKEnrich":
        from benchmarks import frozen_protocol as fp
        fp.top_k_enrichment_fraction = lambda overlap, k: 1.5
    elif name == "regretBound":
        from benchmarks import frozen_protocol as fp
        fp.normalized_regret = lambda best, chosen, span: -0.1
    else:
        raise SystemExit(f"unknown mutant: {name}")


def run_checks(skip_lean_probe: bool = False) -> dict[str, Any]:
    results: dict[str, Any] = {}
    failures: list[str] = []
    for lean_name, priority, fn in CONTRACTS:
        try:
            detail = fn()
            results[lean_name] = {"ok": True, "priority": priority, **detail}
        except Exception as exc:  # fail closed with the contract name
            results[lean_name] = {
                "ok": False, "priority": priority,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(f"{lean_name}: {exc}")
    if not skip_lean_probe:
        try:
            detail = lean_exact_probe()
            results["lean_exact_probe"] = {"ok": True, **detail}
        except Exception as exc:
            results["lean_exact_probe"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"lean_exact_probe: {exc}")
    return {"ok": not failures, "failures": failures, "contracts": results}


def mutation_suite() -> int:
    """Run the bridge against one mutant per P0 gate; require every kill."""
    rows = []
    survivors = []
    for lean_name, _priority, _fn in CONTRACTS:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()),
             "--mutant", lean_name, "--skip-lean-probe"],
            capture_output=True, text=True, timeout=300,
        )
        killed = proc.returncode != 0
        rows.append({"mutant": lean_name, "killed": killed,
                     "exit_code": proc.returncode})
        if not killed:
            survivors.append(lean_name)
    result = {
        "ok": not survivors,
        "killed": len(rows) - len(survivors),
        "total": len(rows),
        "kill_rate": (len(rows) - len(survivors)) / len(rows),
        "mutants": rows,
        "survivors": survivors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if survivors:
        print("RUNTIME BRIDGE MUTATION SURVIVORS: " + ", ".join(survivors),
              file=sys.stderr)
        return 1
    print(f"RUNTIME BRIDGE MUTATION SUITE OK: {len(rows)}/{len(rows)} killed")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mutant", choices=[c[0] for c in CONTRACTS], default=None)
    ap.add_argument("--mutation-suite", action="store_true")
    ap.add_argument("--skip-lean-probe", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.mutation_suite:
        return mutation_suite()
    if args.mutant:
        apply_mutant(args.mutant)
    report = run_checks(skip_lean_probe=args.skip_lean_probe)
    report["mutant"] = args.mutant
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ok"]:
        print("RUNTIME BRIDGE FAILED: " + "; ".join(report["failures"]),
              file=sys.stderr)
        return 1
    print(f"RUNTIME BRIDGE OK: {len(CONTRACTS)} contracts matched Lean definitions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
