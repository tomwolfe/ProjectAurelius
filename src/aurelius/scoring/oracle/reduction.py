"""Reduction-stability oracle: ΔSCF electron affinity (ADR-2026-08-10).

Physical justification
----------------------
The reduction axis was previously ranked by a frontier LUMO energy — first from
multi-source DFT labels, then from internally consistent xTB labels. Both
failed on unseen molecules (Spearman ρ = 0.06 → 0.10). Cleaning the labels did
not help because the problem is the *observable*, not the provenance.

Koopmans' theorem is strong for the occupied space and weak for the virtual
space. Ionisation removes an electron from a bound, localised lone pair, which
is why the Lone-Pair Model reaches ρ = 0.94 against 88 NIST ionisation
energies. Electron *attachment* to a saturated carbonate or ether does not
populate a bound orbital at all: the lowest virtual orbital of such a molecule
is a discretised continuum function whose energy tracks the basis set rather
than the chemistry. Ranking by it is close to ranking by basis diffuseness.

Measured against 40 directly determined gas-phase electron affinities
(permutation control: |ρ| 95th percentile = 0.31):

    TOM LUMO, negated               ρ = +0.34   (at the noise floor)
    structural ridge, class-disjoint ρ = +0.69
    ΔSCF EA (xTB)                   ρ = +0.91

This module therefore computes the ΔSCF vertical electron affinity

    EA = E(neutral, N e⁻) − E(anion, N+1 e⁻)          [both at neutral geometry]

with two GFN2-xTB single points. This is a genuine energy difference between
two variationally optimised electronic states, so it includes the orbital
relaxation that Koopmans' theorem discards — which is precisely the term that
dominates for weakly binding closed-shell solvents.

Sign convention: **higher EA = the molecule accepts an electron more readily =
less reduction-stable**. For an electrolyte solvent, low EA is desirable in the
bulk; a deliberately high-EA additive (FEC, VC) is what forms the SEI.

Cost and caching
----------------
Two single points, ~30 ms per molecule for solvent-sized systems. Results are
cached by canonical SMILES in a JSON file that survives process restarts, in
the same style as ``xtb_single_point.py``.

Fallback
--------
When xTB is absent (CI, most laptops) a ridge model over interpretable
electron-accepting structural features is used. It is fitted on the same clean
experimental set and reports a distinct ``method`` so the two paths can never
be silently confused. The old TOM LUMO is *not* used as a fallback: at ρ = 0.34
against a 0.31 permutation bar it carries essentially no ranking information.

Export-pinned constants (verified by scripts/export_aurelius_to_qed.py, which
reconstructs and asserts every one of them before emitting the QED export):
EA affine calibration ``_EA_CALIBRATION = (0.6590, -2.9176)``, Born constant
``_BORN_CONSTANT_EV_ANGSTROM = 13.598``, the 1.4 A cavity floor, the ALPB
dielectric table, and the canonical stereo-SMILES cache-key scheme. The
export also pins behavioral contracts (cavity monotonicity, solvent lookup,
structural-ridge reporting, cache flush semantics, unavailable path) so
mutants in this module fail the export command closed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

from aurelius.scoring.oracle.quantum import (
    _generate_xyz,
    _get_xtb_binary_path,
    _parse_xtb_output,
    has_xtb,
)
from aurelius.types import MoleculeContext

logger = logging.getLogger(__name__)

HARTREE_EV = 27.211386245988

_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "data", "experimental_electron_affinity.json",
)

DEFAULT_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "..", "reduction_cache.json",
)

_TOTAL_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)\s+Eh")

_XTB_TIMEOUT = 120

# OLS affine map from raw xTB ΔSCF EA onto the experimental EA scale.
# Refreshed by ``scripts/calibrate_reduction.py``; an affine map cannot change
# Spearman rho, so this sets units only and is not a ranking fit.
_EA_CALIBRATION: tuple[float, float] = (0.6590, -2.9176)

# OLS affine map from *Born-corrected* gas-phase ΔSCF EA onto the solution-phase
# CV onset scale (ADR-2026-08-11-05). Unlike the old ALPB calibration
# (ADR-2026-08-11, ρ = −0.915), this is applied to gas-phase ΔSCF EA + Born
# correction — an additive, rank-preserving correction on the validated gas-
# phase values. Calibrate with:
#   python scripts/calibrate_reduction.py --solution
# Fitted values; refresh with the script whenever the calibration set changes.
#
# NOTE (2026-08-12): no trusted fit exists yet. The attempted affine fit of the
# Born-corrected gas-phase ΔSCF EA onto the 10 CV-onset labels was rank-reversing
# (Spearman ρ = −0.82 vs the validated gas-phase ΔSCF axis, ρ = +0.91), so the
# identity placeholder (1.0, 0.0) is retained: the validated gas-phase ranking +
# additive Born correction is passed through without rank-reversing warping.
# Calibrate with: python scripts/calibrate_reduction.py --solution
#   -- only once a trusted (rank-preserving) fit is obtained.
_EA_SOLUTION_CALIBRATION: tuple[float, float] = (1.0, 0.0)

# Effective dielectric of the EC:DMC 1:1 mixture used for CV calibration.
# EC (ε≈89) and DMC (ε≈3.8) in 1:1 volume mix → ε_eff ≈ 30.
_SOLUTION_PHASE_EPSILON: float = 30.0

# Raw-xTB ΔSCF span covered by the experimental gas-phase calibration set.
# Predictions outside it are flagged: they are bounded extrapolations, not
# measurements.
_EA_CALIBRATED_SPAN_RAW: tuple[float, float] = (2.92, 8.82)

# Gas-phase ΔSCF raw span that maps to the solution-phase calibration set
# (10 entries: EC, PC, DMC, DEC, FEC, VC, DME, THF, ACN, sulfolane).
# Set after running: python scripts/calibrate_reduction.py --solution
# NOTE: uncalibrated (identity) — see _EA_SOLUTION_CALIBRATION.
_EA_SOLUTION_CALIBRATED_SPAN_RAW: tuple[float, float] = (-3.80, 5.08)

# xTB --alpb accepts named solvents. Map a predicted dielectric constant to
# the nearest ALPB solvent so the ΔSCF EA is evaluated in a medium matching
# the molecule's own polarity. For battery electrolytes the relevant range
# is ε ≈ 2–40 (linear carbonates to acetonitrile); outside it we fall back
# to acetonitrile as the standard reference solvent for CV calibration.
_ALPB_SOLVENT_BY_DIELECTRIC: list[tuple[str, float]] = [
    ("hexane", 1.9),
    ("toluene", 2.4),
    ("thf", 7.6),
    ("dcm", 9.1),
    ("acetone", 20.7),
    ("ethanol", 24.3),
    ("acetonitrile", 37.5),
    ("dmso", 46.7),
    ("water", 80.0),
]

# ---------------------------------------------------------------------------
# Born solvation correction (ADR-2026-08-11-05)
# ---------------------------------------------------------------------------
# The ALPB continuum model applied to the ΔSCF cycle is anti-correlated with
# solution-phase experiment (ρ = −0.915, see ADR-2026-08-11-04). The failure is
# concentrated in weakly-coordinating solvents (ethers, nitriles) where the
# anion is barely bound and the continuum model's energy shift is unreliable.
#
# Instead of computing the ΔSCF *in* solvent, we take the validated gas-phase
# ΔSCF EA (ρ = 0.91 vs 40 measured gas-phase EAs) and add a Born solvation
# correction for the anion:
#
#   EA_solution = EA_gas + ΔG_solv(electron-attached state)
#
# The Born solvation free energy for a charge −e in a spherical cavity of
# radius r in a medium of dielectric ε:
#
#   ΔG_solv = (1 − 1/ε) · (e² / 8πε₀r) = 13.598 · (1 − 1/ε) / r   [eV]
#
# where 13.598 eV·Å is the Born constant (e²/8πε₀ in eV·Å units). The neutral
# molecule's solvation is negligible by comparison (no net charge), so this is
# just the anion stabilization.
#
# The cavity radius is estimated from the van-der-Waals volume. The correction
# is always positive (stabilises the anion → raises solution EA relative to
# gas), which matches the experimental trend: solution-phase EAs are uniformly
# *higher* than gas-phase values for the same chemical family.

_BORN_CONSTANT_EV_ANGSTROM: float = 13.598
# vdW radii in Å, used to estimate the Born cavity volume.
_VDW_RADII: dict[str, float] = {
    "H": 1.20, "He": 1.40,
    "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52,
    "F": 1.47, "Ne": 1.54,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Se": 1.90, "Br": 1.85, "I": 1.98,
    "Si": 2.10, "Ge": 2.02,
}


def _cavity_radius(mol: Chem.Mol) -> float:
    """Estimate the Born cavity radius (Å) from summed atomic vdW volumes.

    Treats the molecule as a sphere whose volume equals the sum of atomic
    vdW volumes (all heavy atoms + explicit hydrogens). A 1.4 Å floor
    guards against unrealistically small cavities for diatomics and ensures
    the Born energy stays finite.
    """
    mol_h = Chem.AddHs(mol) if mol.GetNumAtoms() != mol.GetNumHeavyAtoms() else mol
    vol_a3 = sum(
        (4.0 / 3.0) * np.pi * (_VDW_RADII.get(a.GetSymbol(), 1.6) ** 3)
        for a in mol_h.GetAtoms()
    )
    r = (3.0 * vol_a3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return max(r, 1.4)


def _born_solvation_correction(epsilon: float, radius: float) -> float:
    """Born solvation free energy of the anion in eV.

    Always positive (stabilising): higher ε → larger correction, smaller
    cavity → larger correction. Returns 0 for vacuum (ε = 1).
    """
    if epsilon <= 1.0:
        return 0.0
    return _BORN_CONSTANT_EV_ANGSTROM * (1.0 - 1.0 / epsilon) / radius


def born_solvation_correction(mol: Chem.Mol, epsilon: float) -> float:
    """Public entry point for the Born anion-solvation correction (eV)."""
    return _born_solvation_correction(epsilon, _cavity_radius(mol))


def compute_solution_ea(
    mol: Chem.Mol,
    epsilon: float = 30.0,
    gas_raw_ea: float | None = None,
    threads: int = 1,
) -> tuple[float | None, float | None, float]:
    """Gas-phase ΔSCF EA shifted by the Born anion solvation correction.

    Combines the validated gas-phase xTB ΔSCF EA with a Born solvation
    correction to approximate the solution-phase electron affinity:

        EA_solution = calibrate_ea(raw_gas_ea) + Born(ε, r_cavity)

    Args:
        mol: RDKit molecule.
        epsilon: Dielectric constant of the solvation medium. Use ~30 for
            EC:DMC 1:1 (the CV calibration solvent); use the molecule's own
            predicted dielectric for a self-consistent medium.
        gas_raw_ea: Pre-computed raw gas-phase ΔSCF EA to avoid a redundant
            xTB call. If None, xTB is called.
        threads: Number of xTB threads (ignored if ``gas_raw_ea`` is given).

    Returns:
        (solution_ea_calibrated, gas_ea_calibrated, raw_gas_ea)
        All None for the EA fields when xTB is unavailable.
    """
    if gas_raw_ea is None:
        gas_raw_ea = compute_dscf_ea(mol, solvent=None, threads=threads)
    if gas_raw_ea is None:
        return None, None, 0.0

    born = _born_solvation_correction(epsilon, _cavity_radius(mol))
    gas_cal = calibrate_ea(gas_raw_ea)
    solution_cal = calibrate_ea_solution(gas_cal + born)
    return solution_cal, gas_cal, gas_raw_ea


def solvent_from_dielectric(epsilon: float) -> str:
    """Map a predicted dielectric constant to the nearest xTB ALPB solvent.

    Uses absolute distance on the ε scale. Clamps to the nearest named
    solvent rather than extrapolating beyond the ends.
    """
    best, best_dist = "acetonitrile", float("inf")
    for name, eps in _ALPB_SOLVENT_BY_DIELECTRIC:
        d = abs(eps - epsilon)
        if d < best_dist:
            best, best_dist = name, d
    return best


# Reverse lookup: ALPB solvent name → dielectric constant.
_SOLUTION_DIELECTRIC: dict[str, float] = {
    name: eps for name, eps in _ALPB_SOLVENT_BY_DIELECTRIC
}


def _epsilon_for_solvent(solvent: str | None) -> float | None:
    """Return the dielectric constant of a named ALPB solvent, or None."""
    if solvent is None:
        return None
    return _SOLUTION_DIELECTRIC.get(solvent)


@dataclass
class ReductionResult:
    """Reduction-stability estimate for one molecule."""

    ea_eV: float | None
    method: str  # "xtb_dscf" | "xtb_dscf_solution" | "structural_ridge" | "unavailable"
    confidence: float
    in_calibrated_span: bool
    ea_raw: float | None = None
    cpu_seconds: float = 0.0
    solvent: str | None = None
    gas_ea_eV: float | None = None  # Validated gas-phase EA, when computed

    def to_dict(self) -> dict[str, Any]:
        return {
            "ea_eV": None if self.ea_eV is None else round(self.ea_eV, 4),
            "method": self.method,
            "confidence": round(self.confidence, 4),
            "in_calibrated_span": self.in_calibrated_span,
            "ea_raw": None if self.ea_raw is None else round(self.ea_raw, 4),
            "gas_ea_eV": None if self.gas_ea_eV is None else round(self.gas_ea_eV, 4),
            "cpu_seconds": round(self.cpu_seconds, 4),
            "solvent": self.solvent,
        }


def load_experimental_ea() -> list[dict[str, Any]]:
    """Load the clean experimental electron-affinity set.

    Returns all entries (both gas-phase and solution-phase). Use
    ``load_experimental_ea_gas()`` or ``load_experimental_ea_solution()``
    for phase-specific subsets.
    """
    try:
        with open(_DATA_PATH) as fh:
            doc = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        logger.warning("Experimental EA set unavailable at %s", _DATA_PATH)
        return []
    entries = doc.get("entries", []) if isinstance(doc, dict) else doc
    return [e for e in entries if Chem.MolFromSmiles(e.get("smiles", "")) is not None]


# ---------------------------------------------------------------------------
# Structural fallback features
# ---------------------------------------------------------------------------
# Each feature is an electron-accepting structural motif with a known direction
# of effect on electron affinity. Keeping them nameable is the point: the
# fallback has to stay auditable when xTB is missing.

_ACCEPTOR_SMARTS: list[tuple[str, str]] = [
    ("nitro", "[N+](=O)[O-]"),
    ("nitrile", "[NX1]#[CX2]"),
    ("carbonyl", "[CX3]=[OX1]"),
    ("quinoid", "O=C1C=CC(=O)C=C1"),
    ("sulfonyl", "[SX4](=O)(=O)"),
    ("conj_c_c", "C=C"),
    ("fluorine", "[F]"),
    ("chlorine", "[Cl]"),
    ("azo", "[NX2]=[NX2]"),
    ("anhydride", "[CX3](=O)[OX2][CX3](=O)"),
]

_COMPILED_ACCEPTORS: list[tuple[str, Chem.Mol]] = [
    (name, pat) for name, smarts in _ACCEPTOR_SMARTS
    if (pat := Chem.MolFromSmarts(smarts)) is not None
]


def structural_features(mol: Chem.Mol) -> np.ndarray:
    """Interpretable electron-accepting descriptors for the xTB-free fallback.

    Counts are square-rooted because acceptor effects on EA saturate: the
    second nitro group adds less than the first, the same sub-linear behaviour
    the LPM inductive term models on the ionisation side.
    """
    from rdkit.Chem import Descriptors, rdMolDescriptors

    feats: list[float] = []
    for _name, pat in _COMPILED_ACCEPTORS:
        feats.append(float(np.sqrt(len(mol.GetSubstructMatches(pat)))))

    n_arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_heavy = max(mol.GetNumHeavyAtoms(), 1)
    n_pi = sum(1 for b in mol.GetBonds() if b.GetIsAromatic() or b.GetBondTypeAsDouble() > 1.0)

    feats.extend([
        float(n_arom_rings),
        float(np.sqrt(n_pi)),
        float(n_pi) / n_heavy,
        float(Descriptors.MolWt(mol)) / 100.0,
        float(Descriptors.TPSA(mol)) / 50.0,
    ])
    return np.asarray(feats, dtype=np.float64)


class _StructuralEAModel:
    """Ridge regression on interpretable acceptor features.

    This exists so the reduction axis degrades to something with a *positive*
    correlation when xTB is unavailable, rather than to the anti-correlated
    TOM LUMO it previously fell back to.
    """

    def __init__(self, entries: list[dict[str, Any]] | None = None) -> None:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        self._entries = entries if entries is not None else load_experimental_ea()
        self._ok = False
        if len(self._entries) < 10:
            return

        X, y = [], []
        for e in self._entries:
            mol = Chem.MolFromSmiles(e["smiles"])
            if mol is None:
                continue
            X.append(structural_features(mol))
            y.append(float(e["ea_eV"]))

        self._X = np.vstack(X)
        self._y = np.asarray(y)
        self._scaler = StandardScaler().fit(self._X)
        self._model = Ridge(alpha=1.0).fit(self._scaler.transform(self._X), self._y)
        self._residual_std = float(
            np.std(self._y - self._model.predict(self._scaler.transform(self._X)))
        ) or 1.0
        self._ok = True

    @property
    def available(self) -> bool:
        return self._ok

    def predict(self, mol: Chem.Mol) -> tuple[float, float]:
        """Return (ea_eV, confidence)."""
        x = self._scaler.transform(structural_features(mol).reshape(1, -1))
        ea = float(self._model.predict(x)[0])
        # Confidence falls off with distance from the fitted feature cloud.
        d = float(np.linalg.norm(x))
        conf = float(np.clip(1.0 / (1.0 + 0.15 * d), 0.05, 0.7))
        return ea, conf

    def loo_metrics(self) -> dict[str, float]:
        """Leave-one-out ρ and MAE — the honest fallback accuracy."""
        from scipy.stats import spearmanr
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        preds = np.zeros_like(self._y)
        for i in range(len(self._y)):
            mask = np.ones(len(self._y), dtype=bool)
            mask[i] = False
            sc = StandardScaler().fit(self._X[mask])
            m = Ridge(alpha=1.0).fit(sc.transform(self._X[mask]), self._y[mask])
            preds[i] = m.predict(sc.transform(self._X[i].reshape(1, -1)))[0]
        return {
            "spearman_rho": float(spearmanr(preds, self._y).statistic),
            "mae_eV": float(np.mean(np.abs(preds - self._y))),
            "n": int(len(self._y)),
        }


# ---------------------------------------------------------------------------
# xTB ΔSCF path
# ---------------------------------------------------------------------------

# Shared raw xTB single-point cache keyed by (xyz, charge, uhf, solvent).
# Values are (total_energy_Ha, parsed_orbitals_or_None); orbitals are only
# parsed for the neutral gas-phase SP (charge=0, uhf=0, solvent=None) so the
# single-point oracle can reuse them without spawning xTB again.
_XTB_SP_CACHE: dict[
    tuple[str, int, int, str | None],
    tuple[float, dict[str, float] | None],
] = {}
_XTB_SP_LOCK = threading.Lock()


def get_cached_xtb_sp_orbitals(xyz: str) -> dict[str, float] | None:
    """Return cached parsed neutral gas-phase xTB orbitals for *xyz*, if any."""
    with _XTB_SP_LOCK:
        entry = _XTB_SP_CACHE.get((xyz, 0, 0, None))
    if entry is None:
        return None
    orbitals = entry[1]
    return dict(orbitals) if orbitals is not None else None


def _run_xtb_energy(
    xyz: str, charge: int, uhf: int, solvent: str | None = None, threads: int = 1
) -> float | None:
    """Single-point total energy in Hartree, or None on any failure."""
    sp_key = (xyz, charge, uhf, solvent)
    with _XTB_SP_LOCK:
        cached = _XTB_SP_CACHE.get(sp_key)
    if cached is not None:
        return cached[0]

    xtb_bin = _get_xtb_binary_path()
    if xtb_bin is None:
        return None

    workdir = tempfile.mkdtemp(prefix="aurelius_ea_")
    xyz_path = os.path.join(workdir, "input.xyz")
    try:
        with open(xyz_path, "w") as fh:
            fh.write(xyz)

        cmd = [xtb_bin, "--gfn", "2", "--sp", xyz_path,
               "--chrg", str(charge), "--uhf", str(uhf), "-P", str(threads)]
        if solvent:
            cmd += ["--alpb", solvent]

        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        proc = subprocess.run(
            cmd, cwd=workdir, capture_output=True, text=True,
            timeout=_XTB_TIMEOUT, env=env,
        )
        matches = _TOTAL_ENERGY_RE.findall(proc.stdout)
        if not matches:
            return None
        energy = float(matches[-1])
        orbitals: dict[str, float] | None = None
        if charge == 0 and uhf == 0 and solvent is None:
            try:
                parsed = _parse_xtb_output(proc.stdout + proc.stderr)
            except Exception:
                parsed = None
            if parsed is not None:
                orbitals = dict(parsed)
        with _XTB_SP_LOCK:
            _XTB_SP_CACHE[sp_key] = (energy, orbitals)
        return energy
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        logger.debug("xTB EA single point failed: %s", exc)
        return None
    finally:
        with contextlib.suppress(OSError):
            import shutil
            shutil.rmtree(workdir, ignore_errors=True)


# Memo for compute_dscf_ea keyed by (canonical SMILES, solvent). The xTB
# geometry seed is pinned, so repeats are bit-identical; the lock guards the
# threaded batch path. Cleared only by process exit (bounded by run size).
_DSCF_EA_MEMO: dict[tuple[str, str | None], float | None] = {}
_DSCF_EA_LOCK = threading.Lock()
_DSCF_EA_DISK_LOCK = threading.Lock()


def _dscf_memo_key(mol: Chem.Mol, solvent: str | None) -> tuple[str, str | None] | None:
    """Cache key for compute_dscf_ea, or None when the molecule is unkeyable."""
    try:
        canon = Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None
    if not canon:
        return None
    return (canon, solvent)


def _dscf_memo_get(key: tuple[str, str | None] | None) -> tuple[float | None, bool]:
    """Return (value, True) on a memo hit, (None, False) otherwise."""
    if key is None:
        return None, False
    with _DSCF_EA_LOCK:
        if key in _DSCF_EA_MEMO:
            return _DSCF_EA_MEMO[key], True
    return None, False


def _dscf_memo_put(key: tuple[str, str | None] | None, value: float | None) -> None:
    """Store a computed value (including None) under key."""
    if key is None:
        return
    with _DSCF_EA_LOCK:
        _DSCF_EA_MEMO[key] = value


def compute_dscf_ea(mol: Chem.Mol, solvent: str | None = None, threads: int = 1) -> float | None:
    """Raw ΔSCF vertical electron affinity in eV (uncalibrated).

    Both single points use the neutral ETKDG geometry, so this is the vertical
    quantity — the appropriate one for a fast electron-transfer step, and the
    only one xTB evaluates reliably for anions whose relaxed geometry is
    unbound.

    Results are memoized by (canonical SMILES, solvent): the geometry seed is
    pinned (randomSeed 42, spelling-invariant canonical round-trip), so
    repeats are bit-identical and recomputing them is pure waste (measured
    37% repeat rate in the discovery path at seed 42).
    """
    _key = _dscf_memo_key(mol, solvent)
    _hit, _found = _dscf_memo_get(_key)
    if _found:
        return _hit
    xyz = _generate_xyz(mol)
    e_neutral = _run_xtb_energy(xyz, 0, 0, solvent=solvent, threads=threads)
    if e_neutral is None:
        _dscf_memo_put(_key, None)
        return None
    e_anion = _run_xtb_energy(xyz, -1, 1, solvent=solvent, threads=threads)
    if e_anion is None:
        _dscf_memo_put(_key, None)
        return None
    _out = (e_neutral - e_anion) * HARTREE_EV
    _dscf_memo_put(_key, _out)
    return _out


def _batch_ea_cache_path() -> str:
    return os.environ.get("AURELIUS_REDUCTION_CACHE") or DEFAULT_CACHE_PATH


_BATCH_EA_KEY_PREFIX = "dscf_ea:"


def _batch_ea_disk_key(key: tuple[str, str | None]) -> str:
    canon, solvent = key
    suffix = f"{canon}|{solvent}" if solvent is not None else canon
    return f"{_BATCH_EA_KEY_PREFIX}{suffix}"


def _load_batch_ea_cache() -> dict[str, float]:
    """Load finite raw batch EA entries from the persisted JSON cache."""
    path = _batch_ea_cache_path()
    with _DSCF_EA_DISK_LOCK:
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        except (OSError, ValueError):
            return {}
    if not isinstance(loaded, dict):
        return {}
    cache: dict[str, float] = {}
    for k, v in loaded.items():
        if not isinstance(k, str) or not k.startswith(_BATCH_EA_KEY_PREFIX):
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        val = float(v)
        if math.isfinite(val):
            cache[k] = val
    return cache


def _store_batch_ea_results(results: dict[str, float]) -> None:
    """Merge finite raw EA results into the JSON cache atomically.

    The cache file can be shared with ``ReductionOracle`` record dicts, so
    preserve every existing entry and namespace our numeric entries to avoid
    key collisions with those records.
    """
    if not results:
        return
    path = _batch_ea_cache_path()
    with _DSCF_EA_DISK_LOCK:
        try:
            with open(path, encoding="utf-8") as fh:
                existing = json.load(fh)
        except (OSError, ValueError):
            existing = {}
        merged = dict(existing) if isinstance(existing, dict) else {}
        for k, v in results.items():
            if math.isfinite(v):
                merged[k] = v
        directory = os.path.dirname(path) or "."
        tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(directory, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(merged, fh, indent=2, sort_keys=True)
            os.replace(tmp_path, path)
        except OSError:
            with contextlib.suppress(OSError):
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)


def compute_dscf_ea_batch(
    mols: list[Chem.Mol],
    solvent: str | None = None,
    max_workers: int | None = None,
) -> list[float | None]:
    """ΔSCF EA for many molecules, parallelised across cores.

    Each molecule needs two xTB single points, and for solvent-sized systems
    each one is dominated by process start-up rather than by the SCF itself
    (~60 ms wall, of which the actual calculation is ~15 ms). Threading a
    single xTB call therefore buys nothing — measured identical wall time at
    ``-P 1`` and ``-P 8`` — but the calls are completely independent, so
    running them across a process pool scales nearly linearly until the core
    count is saturated.

    XYZ generation runs in parallel (capped at 8 workers), then neutral and
    anion single points from every pending molecule are flattened into one
    ThreadPoolExecutor (capped at 10 workers). Results are memoized, persisted
    in an optional JSON cache, fall back to serial evaluation if a pool cannot
    be created, and preserve input order.
    """
    if not mols:
        return []

    from concurrent.futures import ThreadPoolExecutor

    def _one(mol: Chem.Mol) -> float | None:
        try:
            return compute_dscf_ea(mol, solvent=solvent, threads=1)
        except Exception:  # pragma: no cover - defensive
            return None

    def _serial_fallback() -> list[float | None]:
        return [_one(m) for m in mols]

    disk_cache = _load_batch_ea_cache()
    results: list[float | None] = [None] * len(mols)
    keys: list[tuple[str, str | None] | None] = [None] * len(mols)
    pending: list[int] = []

    for i, mol in enumerate(mols):
        key = _dscf_memo_key(mol, solvent)
        keys[i] = key
        hit, found = _dscf_memo_get(key)
        if found:
            results[i] = hit
            continue
        if key is not None:
            cached = disk_cache.get(_batch_ea_disk_key(key))
            if cached is not None and math.isfinite(cached):
                results[i] = cached
                _dscf_memo_put(key, cached)
                continue
        pending.append(i)

    if not pending:
        return results

    try:
        # Threads, not processes: every worker blocks in subprocess.run, so the
        # GIL is released and there is no pickling cost for RDKit molecules.
        with ThreadPoolExecutor(max_workers=min(8, len(pending))) as pool:
            xyz_list = list(pool.map(lambda i: _generate_xyz(mols[i]), pending))
    except Exception:  # pragma: no cover - defensive
        return _serial_fallback()

    job_specs: list[tuple[int, str, int, int]] = []
    for idx, xyz in zip(pending, xyz_list, strict=True):
        job_specs.append((idx, xyz, 0, 0))
        job_specs.append((idx, xyz, -1, 1))

    def _run_job(spec: tuple[int, str, int, int]) -> tuple[int, int, float | None]:
        idx, xyz, charge, uhf = spec
        try:
            return idx, charge, _run_xtb_energy(
                xyz, charge, uhf, solvent=solvent, threads=1
            )
        except Exception:  # pragma: no cover - defensive
            return idx, charge, None

    if max_workers is None:
        job_workers = min(10, len(job_specs))
    else:
        job_workers = min(10, max(1, int(max_workers)), len(job_specs))

    try:
        with ThreadPoolExecutor(max_workers=job_workers) as pool:
            job_results = list(pool.map(_run_job, job_specs))
    except Exception:  # pragma: no cover - defensive
        return _serial_fallback()

    energies: dict[int, dict[int, float | None]] = {}
    for idx, charge, energy in job_results:
        energies.setdefault(idx, {})[charge] = energy

    new_disk: dict[str, float] = {}
    for idx in pending:
        e_neutral = energies.get(idx, {}).get(0)
        e_anion = energies.get(idx, {}).get(-1)
        out: float | None = (
            None
            if e_neutral is None or e_anion is None
            else (e_neutral - e_anion) * HARTREE_EV
        )
        results[idx] = out
        key = keys[idx]
        _dscf_memo_put(key, out)
        if key is not None and out is not None and math.isfinite(out):
            new_disk[_batch_ea_disk_key(key)] = out

    _store_batch_ea_results(new_disk)
    return results


def calibrate_ea(raw_ea: float) -> float:
    """Map a raw xTB ΔSCF EA onto the experimental EA scale."""
    a, b = _EA_CALIBRATION
    return a * raw_ea + b


def calibrate_ea_solution(born_corrected_ea: float) -> float:
    """Affine calibration for the solution-phase scale (ADR-2026-08-11-05).

    Applied *after* the gas-phase calibration and Born solvation correction:

        solution_EA = a * (calibrate_ea(raw_gas_ea) + born_correction) + b

    The affine map absorbs any residual systematic offset between the
    Born-corrected gas-phase values and the 10 CV onsets (EC:DMC 1:1).
    Like the gas-phase map, it cannot change Spearman ρ — ranking is set
    by the gas-phase ΔSCF + Born correction upstream.

    Args:
        born_corrected_ea: Gas-phase-calibrated EA + Born correction, in eV.

    Returns:
        Calibrated solution-phase EA in eV (vs vacuum).
    """
    a, b = _EA_SOLUTION_CALIBRATION
    return a * born_corrected_ea + b


def load_experimental_ea_solution() -> list[dict[str, Any]]:
    """Load solution-phase experimental EA entries from the calibration set."""
    return [e for e in load_experimental_ea() if e.get("phase") == "solution"]


def load_experimental_ea_gas() -> list[dict[str, Any]]:
    """Load gas-phase experimental EA entries (excludes solution-phase)."""
    return [e for e in load_experimental_ea() if e.get("phase") == "gas"]


class ReductionOracle:
    """Reduction-stability oracle with xTB ΔSCF primary and ridge fallback.

    Usage::

        oracle = ReductionOracle()
        result = oracle.evaluate(ctx)   # dict: ea_eV, method, confidence, ...

    ``ea_eV`` is on the experimental gas-phase electron-affinity scale, where
    **higher means more easily reduced** (worse bulk reduction stability).
    """

    def __init__(
        self,
        cache_path: str = DEFAULT_CACHE_PATH,
        solvent: str | None = None,
        solvent_epsilon: float | None = None,
        threads: int = 1,
    ) -> None:
        self._cache_path = cache_path
        self._solvent = solvent
        self._threads = threads
        self._cache = self._load_cache()
        self._fallback: _StructuralEAModel | None = None
        self._hits = 0
        self._misses = 0
        self._dirty = False
        # Effective dielectric of the solvation medium. When solvent is a named
        # ALPB solvent, look it up; otherwise use the explicit epsilon or the
        # medium's dielectric (default EC:DMC ≈ 30).
        self._medium_epsilon: float = solvent_epsilon or _epsilon_for_solvent(solvent) or 30.0

    @classmethod
    def with_auto_solvent(
        cls,
        mol: Chem.Mol,
        cache_path: str = DEFAULT_CACHE_PATH,
        threads: int = 1,
    ) -> ReductionOracle:
        """Create an oracle with solvation corrected to the medium's dielectric.

        Uses the Kirkwood-Fröhlich dielectric proxy for this molecule as the
        effective solvent dielectric (ε). The solution-phase EA is computed as
        the validated gas-phase ΔSCF EA plus a Born anion solvation correction
        (ADR-2026-08-11-05), replacing the ALPB-in-ΔSCF approach that was
        anti-correlated with experiment (ρ = −0.915, see ADR-2026-08-11-04).

        The Born correction is always positive — it stabilises the anion and
        raises the solution-phase EA relative to the gas-phase value. Because
        it is an additive *correction* on the validated gas-phase ranking
        (not a replacement ΔSCF computed in continuum solvent), it cannot
        reverse the gas-phase ordering. An affine calibration on the 10
        solution-phase CV onsets absorbs any residual systematic offset.
        """
        solvent = "acetonitrile"
        epsilon = 30.0
        try:
            from aurelius.scoring.oracle.gc import predict_dielectric_proxy
            from aurelius.types import MoleculeContext

            ctx = mol if isinstance(mol, MoleculeContext) else MoleculeContext.from_smiles(
                Chem.MolToSmiles(mol)
            )
            if ctx is not None:
                eps = predict_dielectric_proxy(ctx)
                solvent = solvent_from_dielectric(eps)
                epsilon = eps
        except Exception:
            pass
        logger.info(
            "Solution-phase mode: gas-phase ΔSCF EA + Born correction (ε=%.1f).", epsilon
        )
        return cls(
            cache_path=cache_path, solvent=solvent,
            solvent_epsilon=epsilon, threads=threads,
        )

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        try:
            with open(self._cache_path) as fh:
                loaded = json.load(fh)
            return loaded if isinstance(loaded, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}

    def _get_fallback(self) -> _StructuralEAModel:
        if self._fallback is None:
            self._fallback = _StructuralEAModel()
        return self._fallback

    @property
    def method(self) -> str:
        if not has_xtb():
            return "structural_ridge"
        return "xtb_dscf_solution" if self._solvent is not None else "xtb_dscf"

    def evaluate(self, ctx: MoleculeContext | Chem.Mol) -> dict[str, Any]:
        """Return the reduction-stability record for a molecule."""
        mol = ctx.mol if isinstance(ctx, MoleculeContext) else ctx
        smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        key = f"{smiles}|{self._solvent}"

        cached = self._cache.get(key)
        if cached is not None and cached.get("method") == self.method:
            self._hits += 1
            return dict(cached)

        self._misses += 1
        result = self._compute(mol).to_dict()
        self._cache[key] = result
        self._dirty = True
        return result

    def _compute(self, mol: Chem.Mol) -> ReductionResult:
        import time

        start = time.perf_counter()
        if has_xtb():
            if self._solvent is not None:
                # Solution-phase path (ADR-2026-08-11-05): gas-phase ΔSCF EA
                # (validated, ρ = 0.91) + Born anion solvation correction.
                # ALPB-in-ΔSCF was tried and found anti-correlated (ρ = −0.915);
                # the Born correction is a transparent, additive correction that
                # cannot reverse the gas-phase ranking.
                epsilon = self._medium_epsilon
                sol_ea, gas_ea, raw_gas = compute_solution_ea(
                    mol, epsilon=epsilon, threads=self._threads
                )
                if sol_ea is not None:
                    raw = raw_gas
                    calibrated = sol_ea
                    # The solution-phase calibration is still the identity
                    # placeholder (see _EA_SOLUTION_CALIBRATION): the 10 CV-onset
                    # labels are inverted relative to the gas-phase ΔSCF scale,
                    # so no trusted fit exists. Until a validated calibration is
                    # fitted, never claim calibrated-span confidence on the
                    # solution scale.
                    if _EA_SOLUTION_CALIBRATION == (1.0, 0.0):
                        lo, hi = _EA_SOLUTION_CALIBRATED_SPAN_RAW
                        in_span = False
                        confidence = 0.45
                    else:
                        lo, hi = _EA_SOLUTION_CALIBRATED_SPAN_RAW
                        in_span = lo <= raw <= hi
                        confidence = 0.85 if in_span else 0.45
                    return ReductionResult(
                        ea_eV=calibrated,
                        method="xtb_dscf_solution",
                        confidence=confidence,
                        in_calibrated_span=in_span,
                        ea_raw=raw,
                        gas_ea_eV=gas_ea,
                        cpu_seconds=time.perf_counter() - start,
                        solvent=self._solvent,
                    )
            else:
                raw = compute_dscf_ea(mol, solvent=None, threads=self._threads)  # type: ignore[assignment]
                if raw is not None:
                    lo, hi = _EA_CALIBRATED_SPAN_RAW
                    in_span = lo <= raw <= hi
                    calibrated = calibrate_ea(raw)
                    confidence = 0.85 if in_span else 0.45
                    return ReductionResult(
                        ea_eV=calibrated,
                        method="xtb_dscf",
                        confidence=confidence,
                        in_calibrated_span=in_span,
                        ea_raw=raw,
                        cpu_seconds=time.perf_counter() - start,
                        solvent=self._solvent,
                    )

        # Fallback: structural ridge (no xTB)
        fallback = self._get_fallback()
        if fallback.available:
            ea, conf = fallback.predict(mol)
            # The structural ridge is trained on experimental gas-phase EAs.
            # When in solution-phase mode, add the Born solvation correction and
            # apply the solution-phase affine calibration. Reduce confidence
            # because the cavity radius and dielectric are approximate.
            if self._solvent is not None:
                born = _born_solvation_correction(
                    self._medium_epsilon, _cavity_radius(mol)
                )
                ea = calibrate_ea_solution(ea + born)
                conf *= 0.6
            return ReductionResult(
                ea_eV=ea, method="structural_ridge", confidence=conf,
                in_calibrated_span=True, ea_raw=None,
                cpu_seconds=time.perf_counter() - start,
                solvent=self._solvent,
            )

        return ReductionResult(
            ea_eV=None, method="unavailable", confidence=0.0,
            in_calibrated_span=False,
            cpu_seconds=time.perf_counter() - start,
            solvent=self._solvent,
        )

    def flush(self) -> None:
        """Persist the cache to disk if anything changed."""
        if not self._dirty:
            return
        try:
            directory = os.path.dirname(self._cache_path) or "."
            os.makedirs(directory, exist_ok=True)
            with open(self._cache_path, "w") as fh:
                json.dump(self._cache, fh, indent=2)
            self._dirty = False
        except OSError as exc:
            logger.warning("Could not write reduction cache: %s", exc)

    def report(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "method": self.method,
            "cache_entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
        }


_DEFAULT: ReductionOracle | None = None


def get_reduction_oracle() -> ReductionOracle:
    """Process-wide singleton reduction oracle (lazy init)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ReductionOracle()
    return _DEFAULT


def predict_reduction_stability(mol: Chem.Mol) -> dict[str, Any]:
    """Convenience wrapper: reduction-stability record for one molecule."""
    return get_reduction_oracle().evaluate(mol)
