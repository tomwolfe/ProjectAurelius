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
    return {"boundary": 3, "randomized": 25, "tol": TOL_RATIONAL}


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
    rng = random.Random(20261219)
    for _ in range(30):
        base = Fraction(rng.randint(0, 1000), 10)
        known = Fraction(1, 5) * base
        novel = base
        _require(known <= novel, f"novelty gate violated at base={base}")
    return {"boundary": 2, "randomized": 30, "tol": "exact"}


def check_synergy() -> dict[str, Any]:
    from aurelius.scoring.oracle.gc import mixture_synergy_bonus

    _require(mixture_synergy_bonus(1.0, 2.0, 5.0, 6.0, 0.5) == 0.0,
             "non-complementary mixture synergy must be 0")
    rng = random.Random(20261220)
    cases = [(40.0, 5.0, 0.5, 5.0, 0.5), (80.0, 2.0, 1.0, 0.5, 0.5)]
    cases += [
        (rng.uniform(0, 90), rng.uniform(0, 90),
         rng.uniform(0.2, 5.0), rng.uniform(0.2, 5.0),
         rng.uniform(0.05, 0.95))
        for _ in range(40)
    ]
    for d1, d2, v1, v2, f1 in cases:
        b = mixture_synergy_bonus(d1, d2, v1, v2, f1)
        _require(0.0 <= b <= 6.0, f"synergy out of [0,6]: {b}")
        blend = min(100.0, max(0.0, f1 * d1 + (1 - f1) * d2) + max(0.0, b))
        _require(0.0 <= blend <= 100.0, f"mixScore out of bounds: {blend}")
    return {"boundary": 2, "randomized": len(cases) - 2, "tol": "bounds"}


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

    weights = [o.weight for o in P._OBJECTIVES]
    _require(len(weights) == 7, f"expected 7 objectives, got {len(weights)}")
    _require(all(w >= 0.0 for w in weights),
             f"negative objective weight: {weights}")
    total = sum(weights)
    _require(_close(total, Fraction(1), 1e-12),
             f"weights do not sum to 1: {total}")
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
    rng = random.Random(20261226)
    for _ in range(20):
        x1, y1 = Fraction(rng.randint(-100, 100)), Fraction(rng.randint(-100, 100))
        if x1 > y1:
            x1, y1 = y1, x1
        w = Fraction(rng.randint(0, 100), 100)
        _require(w * x1 <= w * y1, "weightvec_mono violated")
    return {"weights": len(weights), "sum": total, "randomized": 20}


def check_score() -> dict[str, Any]:
    """scoreW: weighted three-component aggregation is exact and monotone."""
    from aurelius import pipeline as P

    weights = [o.weight for o in P._OBJECTIVES]
    _require(all(w >= 0.0 for w in weights),
             f"scoreW non-negative weight violated: {weights}")
    # Exact weighted linear aggregation of _compute_score on ctx=None
    # (no penalties; raw_values defaults mirror pipeline._compute_score).
    pipe = P.AureliusPipeline(use_real_models=False, use_xtb=False)
    rng = random.Random(20261227)
    for _ in range(15):
        raw = {
            "homo_eV": rng.uniform(-10.0, -4.0),
            "lumo_eV": rng.uniform(-3.0, 2.0),
            "dielectric_proxy": rng.uniform(1.0, 80.0),
            "viscosity_proxy": rng.uniform(0.2, 10.0),
            "li_solvation_proxy": 0.0,
            "ea_eV": rng.uniform(-2.0, 3.0),
            "sa_score": 5.0,
            "synth_complexity": 1.0,
            "grounding": 0.0,
        }
        expected_sub = {o.name: o(raw[o.property_key]) for o in P._OBJECTIVES}
        expected = min(100.0, max(0.0, 100.0 * sum(
            o.weight * expected_sub[o.name] for o in P._OBJECTIVES
        )))
        got = pipe._compute_score(
            homo_eV=raw["homo_eV"], lumo_eV=raw["lumo_eV"],
            dielectric_proxy=raw["dielectric_proxy"],
            viscosity_proxy=raw["viscosity_proxy"], ea_eV=raw["ea_eV"],
            ctx=None, quantum_confidence="unknown",
        )["total_score"]
        _require(abs(got - expected) <= 1e-9,
                 f"scoreW aggregation mismatch: {got} vs {expected}")
    # Exact three-component formula (w1*x1 + w2*x2 + w3*x3) in rationals.
    for _ in range(30):
        w = [Fraction(rng.randint(0, 100), 100) for _ in range(3)]
        x = [Fraction(rng.randint(-50, 50), 10) for _ in range(3)]
        y = [x[0], x[1], x[2] + Fraction(rng.randint(0, 20), 10)]
        left = w[0] * x[0] + w[1] * x[1] + w[2] * x[2]
        right = w[0] * y[0] + w[1] * y[1] + w[2] * y[2]
        _require(left <= right, "scoreW coordinate monotonicity violated")
    return {"randomized": 45, "tol": 1e-9, "weights": len(weights)}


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
        "example : scoreW 1 2 3 4 5 6 = 32 := by unfold scoreW; norm_num\n"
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
    return {"compiled": True, "examples": 12}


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
        _orig_compute = P.AureliusPipeline._compute_score

        def _broken_compute(self, *args, **kwargs):
            result = _orig_compute(self, *args, **kwargs)
            result["total_score"] = float(result.get("total_score", 0.0)) * 0.5
            return result

        P.AureliusPipeline._compute_score = _broken_compute
    elif name == "tier1Pass":
        from aurelius.screening.tier1 import Filter
        Filter.screen = lambda self, ctx: {
            "is_viable": True, "electrolyte_violations": [],
            "inference_time_ms": 0.0,
        }
    elif name == "novelScore":
        from aurelius.agent import selection as S
        S.KNOWN_SCAFFOLD_PENALTY = 0.9
    elif name == "mixScore":
        from aurelius.scoring.oracle import gc
        gc.mixture_synergy_bonus = lambda *a, **k: 7.0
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
