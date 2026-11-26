"""Δ-learning correction layer for the Topological Orbital Model (TOM).

Physical justification: TOM is a closed-form 1-D particle-in-a-box model of
conjugation. It systematically mis-estimates HOMO/LUMO for molecules whose
electronic structure is not captured by a single conjugation length (branched
pi-systems, through-bond coupling, hyperconjugation from C–F / C–O sigma
bonds, conformational averaging). These errors are structured, not random,
so a residual model trained on the difference between the base model and
reference values can correct them while keeping the interpretable base model
(LPM for HOMO, TOM for LUMO) intact.

ADR-2026-08-09-02: HOMO and LUMO use *different* calibration sets:
  * HOMO residuals are trained on ``orbital_calibration.json`` (115 DFT-B3LYP
    entries, provenance-confounded but MAE-robust). The LPM HOMO model already
    correlates ρ = 0.91 against NIST experimental IPs, so the Δ-correction
    targets calibration (MAE), not ranking.
  * LUMO residuals are trained on ``lumo_calibration_xtb.json`` — 231 GFN2-xTB
    single-point values calibrated to the B3LYP/6-311++G** scale. All values
    come from the *same* quantum-chemical method, so the set is free of
    between-source confound (verified: citation-only ρ = 0.0).

    The residual (Δ = reference − base) is regressed from ECFP4 fingerprints with a
Gaussian Process Regressor (GPR) using an RBF + WhiteKernel covariance.
GPR is preferred over kernel ridge because:

  1. It provides a calibrated standard deviation σ(Δ) for each prediction,
     which quantifies how far out-of-domain a molecule is and feeds into
     the conformal confidence discount.
  2. Out-of-domain predictions naturally shrink toward the mean residual
     (≈ 0 for a well-centred calibration set), so corrections degrade
     gracefully back to raw TOM without manual regularisation tuning.
  3. The marginal log-likelihood is optimised during hyperparameter search,
     balancing data fit against model complexity automatically.

Molecules with fingerprints far from every calibration molecule get a residual
near zero (GPR posterior mean → prior mean ≈ 0), so out-of-domain predictions
degrade gracefully back to the base model (LPM for HOMO, TOM for LUMO).

Determinism contract (pinned by TestMutationKillPins in
tests/test_delta_correction.py): the GPR is seeded (random_state=42), the RBF
length-scale is bounded to (0.5, 5.0) with warm-start threading through
FeedbackController refits, and the fitted scale is recoverable via
_extract_length_scale (its get_params fallback included). The LOO MAE and the
corrected CCO probe values are pinned exactly so single-operator mutants in
the LOO formula or the OOD damping cannot survive.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from typing import Any

import numpy as np  # phase2a-homo-init
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    WhiteKernel,
)

from aurelius.scoring.oracle.lone_pair import predict_lone_pair_homo
from aurelius.scoring.oracle.quantum import predict_tom_orbitals

logger = logging.getLogger(__name__)

_CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "data",
    "orbital_calibration.json",
)

_LUMO_CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "data",
    "lumo_calibration_xtb.json",
)

_GPR_KERNEL = ConstantKernel(1.0) * RBF(
    length_scale=1.0, length_scale_bounds=(0.5, 5.0)
) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))

# Length-scale trajectory log for bounded warm-start diagnostics.
LENGTH_SCALE_TRAJECTORY: list[float] = []

_GPR_KWARGS: dict[str, Any] = {
    "kernel": _GPR_KERNEL,
    "alpha": 1e-6,
    "normalize_y": True,
    "n_restarts_optimizer": 2,
    "random_state": 42,
}

# Below this calibration-set size the median/MAD outlier gate is disabled.
# The k·MAD rule needs a stable scale estimate: on small samples it flags a
# large fraction of *legitimate* residuals (measured: 3/20 seed entries and
# 5/30 seed+measured entries dropped in the wet-lab cycle), deleting exactly
# the hard molecules the residual model is meant to correct and erasing the
# holdout-MAE gain from ingesting fresh measurements (0.3202 → 0.3205 eV
# instead of → 0.3091 eV). Robust MAD statistics only become reliable at
# n ≳ 30, so below 32 entries the gate leaves the calibration untouched and
# lets the GPR fit the full (small) set. The sabotage-protection purpose of
# the gate is unaffected: refit paths that can carry poisoned labels combine
# the full calibration with the measured batch and always exceed 32 entries.
_MIN_OUTLIER_GATE_SIZE = 32


def _load_calibration() -> list[dict[str, float]]:
    """Load the DFT HOMO calibration set (orbital_calibration.json)."""
    with open(_CALIBRATION_PATH) as f:
        return json.load(f)


def _load_lumo_calibration_xtb() -> list[dict[str, float]]:
    """Load the internally consistent xTB LUMO calibration set.

    ADR-2026-08-09-02: LUMO residuals are trained on GFN2-xTB single-point
    values (calibrated to B3LYP/6-311++G** scale) instead of confounded DFT
    labels from multiple functionals/basis sets.
    """
    try:
        with open(_LUMO_CALIBRATION_PATH) as f:
            data = json.load(f)
        entries = data.get("entries", data) if isinstance(data, dict) else data
        if entries:
            return entries
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    logger.warning(
        "LUMO calibration lumo_calibration_xtb.json not found; "
        "falling back to orbital_calibration.json (confounded DFT labels)."
    )
    with open(_CALIBRATION_PATH) as f:
        return json.load(f)


# Perf Tier 1 caches (populated lazily; pure functions of canonical SMILES).
_ECFP_CACHE: dict[str, np.ndarray] = {}
_BASE_CACHE: dict[str, tuple[float, float]] = {}


def _ecfp4_vector(mol: Chem.Mol, n_bits: int = 2048) -> np.ndarray:
    """Encode a molecule as a dense ECFP4 bit vector.

    ECFP4 (Morgan radius 2, 2048 bits) captures local topology around each
    atom, which is the feature space in which TOM residuals are smooth.

    Perf Tier 1: memoized by canonical SMILES (pure function of input).
    The returned array is used read-only by callers (reshape views for
    sklearn predict, copies via np.stack), so sharing the cached object is
    bit-identical.
    """
    key = Chem.MolToSmiles(mol, canonical=True)
    cached = _ECFP_CACHE.get(key)
    if cached is not None and len(cached) == n_bits:
        return cached
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    vec = np.zeros(n_bits, dtype=np.float64)
    for bit in fp.GetOnBits():
        vec[bit] = 1.0
    if len(vec) == n_bits:
        _ECFP_CACHE[key] = vec
    return vec


def _cached_base(mol: Chem.Mol) -> tuple[float, float]:
    """Cached (LPM HOMO, TOM LUMO) base prediction pair for a molecule."""
    key = Chem.MolToSmiles(mol, canonical=True)
    cached = _BASE_CACHE.get(key)
    if cached is not None:
        return cached
    pair = (predict_lone_pair_homo(mol), predict_tom_orbitals(mol)[1])
    _BASE_CACHE[key] = pair
    return pair


def _parse_ood_set(
    ood_calibration_set: list[dict[str, float]] | None,
) -> tuple[list[dict[str, float]], list[str]]:
    """Parse OOD calibration entries, returning (entries, canonical_smiles).

    OOD entries are later duplicated for 2× weight in ``DeltaCorrection.__init__``.
    Entries with unparseable SMILES are silently skipped.
    """
    if ood_calibration_set is None:
        return [], []
    entries: list[dict[str, float]] = []
    smiles: list[str] = []
    for entry in ood_calibration_set:
        mol = Chem.MolFromSmiles(entry.get("smiles", ""))
        if mol is None:
            continue
        entries.append(entry)
        smiles.append(Chem.MolToSmiles(mol))
    return entries, smiles


def _build_kernel(init_length: float = 1.0) -> Any:
    """Build bounded RBF kernel warm-started at ``init_length`` (clipped to bounds)."""
    init = float(np.clip(init_length, 0.5, 5.0))
    return ConstantKernel(1.0) * RBF(
        length_scale=init, length_scale_bounds=(0.5, 5.0)
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))


def _extract_length_scale(model: Any) -> float | None:
    """Best-effort extraction of the RBF length_scale from a fitted GPR."""
    try:
        k = model.kernel_
        for attr in ("k1", "k2"):
            sub = getattr(k, attr, None)
            if sub is not None:
                inner = getattr(sub, "k2", sub)
                ls = getattr(inner, "length_scale", None)
                if ls is not None:
                    return float(np.asarray(ls).flat[0])
        params = k.get_params() if hasattr(k, "get_params") else {}
        for key in ("k1__k2__length_scale", "k2__length_scale"):
            if key in params:
                return float(np.asarray(params[key]).flat[0])
    except Exception:
        return None
    return None


def _robust_outlier_mask(
    residuals: np.ndarray, k: float = 2.5, max_iter: int = 10
) -> np.ndarray:
    """Iteratively flag extreme residual outliers via median/MAD re-estimation.

    Gap-2 robustness (sabotage): a refit calibration set can contain poisoned
    labels (mislabeled, drifted or failed measurements). A single-pass median/
    MAD gate fails because a systematically drifted cohort *inflates* the MAD
    and hides its own outliers. Iterating recomputes the robust centre (median)
    and scale (MAD) on the surviving points and re-gates the whole set, so the
    scale estimate peels back to the clean core and the drifted/mislabeled tail
    is flagged. Returns a boolean mask over ``residuals``.
    """
    keep = np.ones(len(residuals), dtype=bool)
    for _ in range(max_iter):
        med = float(np.median(residuals[keep]))
        mad = float(np.median(np.abs(residuals[keep] - med)))
        threshold = k * max(mad, 0.1)
        new_keep = np.abs(residuals - med) <= threshold
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
        if int(keep.sum()) < 3:
            break
    return keep


def _drop_outlier_entries(
    entries: list[dict[str, float]],
    value_key: str,
    k: float = 2.5,
    max_iter: int = 10,
) -> list[dict[str, float]]:
    """Drop calibration entries whose base residual is a robust outlier.

    The refit path (``DeltaCorrection.__init__`` and
    ``FeedbackController._refit_delta_correction``) appends feedback
    measurements into the GPR calibration set. Mislabeled, systematically
    drifted or otherwise poisoned labels produce residual outliers that, if
    kept, can push holdout MAE up (Gap 2). Entries whose residual deviates
    from the robust centre by more than ``k`` MADs are excluded from the
    training set; entries with unparseable SMILES are also dropped (they
    cannot be trained on anyway).

    The gate only runs on sets of at least ``_MIN_OUTLIER_GATE_SIZE``
    entries. On smaller sets the median/MAD scale estimate is too noisy and
    the k·MAD rule flags legitimate residuals (hard molecules the correction
    exists to model), which destroys the refit gain instead of protecting it.
    With the default k=2.5 the tighter threshold actively peels drifted or
    mislabeled labels off refit sets (which combine the full calibration with
    the measured batch and always exceed the gate size), while small clean
    calibration sets stay below the gate and are never touched.
    """
    if len(entries) < _MIN_OUTLIER_GATE_SIZE:
        return entries
    scored: list[tuple[dict[str, float], float]] = []
    for entry in entries:
        mol = Chem.MolFromSmiles(entry.get("smiles", ""))
        if mol is None:
            continue
        homo_base, lumo_base = _cached_base(mol)
        base_val = homo_base if value_key == "homo_eV" else lumo_base
        scored.append((entry, entry[value_key] - base_val))
    if len(scored) < _MIN_OUTLIER_GATE_SIZE:
        return [e for e, _ in scored]
    residuals = np.asarray([v for _, v in scored], dtype=np.float64)
    keep = _robust_outlier_mask(residuals, k, max_iter)
    n_dropped = int((~keep).sum())
    if n_dropped:
        logger.warning(
            "Delta-correction: excluded %d/%d poisoned calibration entries (%s)",
            n_dropped, len(scored), value_key,
        )
    return [e for (e, _), k_ in zip(scored, keep) if k_]


class DeltaCorrection:
    """GPR residual model mapping ECFP4 fingerprints to TOM HOMO/LUMO errors.

    Two independent Gaussian Process models are fit on the calibration residuals:
      * HOMO: trained on ``orbital_calibration.json`` DFT-B3LYP labels (MAE-robust).
      * LUMO: trained on ``lumo_calibration_xtb.json`` xTB labels (internally
        consistent, free of provenance confound — ADR-2026-08-09-02).

    A molecule's predicted mean residual is added to its raw TOM prediction to
    produce the corrected orbital energy. The associated GPR standard deviation
    quantifies prediction uncertainty and feeds into the conformal confidence
    discount in the selection layer.

    Optional OOD calibration set support: molecules from out-of-distribution
    chemical scaffolds can be included with 2× weight during training, improving
    correction accuracy for novel chemistries where TOM's particle-in-a-box
    model systematically fails (branched π-systems, through-bond coupling,
    hyperconjugation from C–F / C–O sigma bonds).
    """

    def __init__(
        self,
        calib: list[dict[str, float]] | None = None,
        calib_smiles: list[str] | None = None,
        lumo_calib: list[dict[str, float]] | None = None,
        lumo_calib_smiles: list[str] | None = None,
        ood_calibration_set: list[dict[str, float]] | None = None,
        init_length_scale: float | None = None,
    ) -> None:
        self._calib = calib if calib is not None else _load_calibration()
        self._lumo_calib = lumo_calib if lumo_calib is not None else _load_lumo_calibration_xtb()
        ood_entries, ood_smiles = _parse_ood_set(ood_calibration_set)

        # Gap-2 robustness: refitting on feedback measurements can inject
        # poisoned labels (mislabeled, drifted, failed). Exclude extreme
        # residual outliers so they cannot corrupt the GPR training set.
        self._calib = _drop_outlier_entries(self._calib, "homo_eV")
        self._lumo_calib = _drop_outlier_entries(self._lumo_calib, "lumo_eV")

        self._calib_smiles = [
            Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) for e in self._calib
            if Chem.MolFromSmiles(e["smiles"]) is not None
        ]
        self._lumo_calib_smiles = [
            Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) for e in self._lumo_calib
            if Chem.MolFromSmiles(e["smiles"]) is not None
        ]

        self._all_smiles = list(self._calib_smiles) + ood_smiles + ood_smiles

        self._X_homo, self._y_homo = self._build_features_targets(
            self._calib, ood_entries, "homo_eV"
        )
        self._X_lumo, self._y_lumo = self._build_features_targets(
            self._lumo_calib, ood_entries, "lumo_eV"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = dict(_GPR_KWARGS)
            if init_length_scale is not None:
                kw["kernel"] = _build_kernel(init_length_scale)
            self._homo_model = GaussianProcessRegressor(**kw).fit(
                self._X_homo, self._y_homo
            )
            self._lumo_model = GaussianProcessRegressor(**kw).fit(
                self._X_lumo, self._y_lumo
            )
        ls = _extract_length_scale(self._homo_model)
        if ls is not None:
            LENGTH_SCALE_TRAJECTORY.append(ls)
            logger.info("DeltaCorrection GPR length_scale=%.3f", ls)

        self._prior_std_homo = float(np.std(self._y_homo)) or 1.0
        self._prior_std_lumo = float(np.std(self._y_lumo)) or 1.0

    @property
    def calib_smiles_list(self) -> list[str]:
        """Canonical SMILES of the HOMO training entries (post outlier-drop).

        Acquisition novelty must be measured against what this model has
        actually seen, not the oracle's global calibration file.
        """
        return list(self._calib_smiles)

    @staticmethod
    def _build_features_targets(
        base_entries: list[dict[str, float]],
        ood_entries: list[dict[str, float]],
        value_key: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build ECFP4 feature matrix and base residual vector.

        ``value_key`` is ``"homo_eV"`` or ``"lumo_eV"``; the base orbital of
        the same name (LPM for HOMO, TOM for LUMO) is subtracted to produce the
        residual target. This keeps the training base identical to the base the
        production oracle (oracle.py / quantum.py) passes at evaluation time,
        closing the train/eval base mismatch (ADR-2026-08-11-02). OOD entries are
        duplicated for 2× weight. Entries with unparseable SMILES are skipped.
        """
        all_entries = base_entries + ood_entries + ood_entries
        valid = [e for e in all_entries
                 if Chem.MolFromSmiles(e.get("smiles", "")) is not None]
        n = len(valid)
        X = np.zeros((n, 2048), dtype=np.float64)
        y = np.zeros(n, dtype=np.float64)
        for i, entry in enumerate(valid):
            mol = Chem.MolFromSmiles(entry["smiles"])
            homo_base, lumo_base = _cached_base(mol)
            base_val = homo_base if value_key == "homo_eV" else lumo_base
            y[i] = entry[value_key] - base_val
            X[i] = _ecfp4_vector(mol)
        return X, y

    def predict_deltas(self, mol: Chem.Mol) -> tuple[float, float]:
        """Return (delta_homo, delta_lumo) mean residual predictions for a molecule."""
        x = _ecfp4_vector(mol).reshape(1, -1)
        return float(self._homo_model.predict(x)[0]), float(self._lumo_model.predict(x)[0])

    def predict_deltas_batch(
        self,
        mols: list[Chem.Mol],
        return_std: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Batch Δ-correction for many molecules, with optional MLX acceleration.

        Returns ``(d_homo, d_lumo, std_homo, std_lumo)`` where each is a 1-D
        array of shape ``(n_mols,)``. std arrays are None when ``return_std=False``.

        On Apple Silicon with MLX available, the GPR matrix operations run on
        the GPU. Otherwise falls back to a single batched sklearn predict.
        """
        from aurelius.utils.device import get_device

        n = len(mols)
        if n == 0:
            empty = np.array([], dtype=np.float32)
            return empty, empty, (empty if return_std else None), (empty if return_std else None)

        device = get_device()
        if device == "mlx":
            from aurelius.scoring.oracle.mlx_surrogate import predict_deltas_batch_mlx

            d_homo, std_homo = predict_deltas_batch_mlx(
                self._homo_model, mols, return_std=return_std
            )
            d_lumo, std_lumo = predict_deltas_batch_mlx(
                self._lumo_model, mols, return_std=return_std
            )
            return d_homo, d_lumo, std_homo, std_lumo

        # CPU fallback: single batched sklearn GPR predict over stacked ECFP4
        # matrix - one predict call per model - instead of per-molecule loop.
        X = np.stack([_ecfp4_vector(mol) for mol in mols])
        if return_std:
            d_homo_f64, std_homo_f64 = self._homo_model.predict(X, return_std=True)
            d_lumo_f64, std_lumo_f64 = self._lumo_model.predict(X, return_std=True)
            d_homo = np.asarray(d_homo_f64, dtype=np.float32)
            d_lumo = np.asarray(d_lumo_f64, dtype=np.float32)
            std_homo = np.asarray(std_homo_f64, dtype=np.float32)
            std_lumo = np.asarray(std_lumo_f64, dtype=np.float32)
        else:
            d_homo = np.asarray(self._homo_model.predict(X), dtype=np.float32)
            d_lumo = np.asarray(self._lumo_model.predict(X), dtype=np.float32)
            std_homo = None
            std_lumo = None
        return d_homo, d_lumo, std_homo, std_lumo

    def predict_deltas_with_uncertainty(
        self, mol: Chem.Mol
    ) -> tuple[float, float, float, float]:
        """Return (delta_homo, delta_lumo, std_homo, std_lumo) for a molecule.

        The standard deviations quantify how far out-of-domain the molecule is
        in ECFP4 space relative to the calibration set. Large σ means the
        correction is uncertain and should be damped (see ``predict_corrected``).
        """
        x = _ecfp4_vector(mol).reshape(1, -1)
        d_homo, std_homo = self._homo_model.predict(x, return_std=True)
        d_lumo, std_lumo = self._lumo_model.predict(x, return_std=True)
        return (
            float(d_homo[0]),
            float(d_lumo[0]),
            float(std_homo[0]),
            float(std_lumo[0]),
        )

    def predict_corrected_batch(
        self,
        mols: list[Chem.Mol],
        base: list[tuple[float, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return corrected (homo, lumo) arrays for many molecules.

        Uses batch Δ-correction with optional MLX acceleration. The OOD
        damping is applied per-molecule using the GPR uncertainty.

        Args:
            mols: List of RDKit molecules.
            base: Optional list of (homo, lumo) TOM predictions. Computed
                internally if not provided.

        Returns:
            (homo_array, lumo_array) each of shape (n_mols,).
        """
        n = len(mols)
        if n == 0:
            empty = np.array([], dtype=np.float32)
            return empty, empty

        d_homo, d_lumo, std_homo, std_lumo = self.predict_deltas_batch(mols, return_std=True)

        if base is None:
            from aurelius.scoring.oracle.lone_pair import predict_lone_pair_homo_batch
            from aurelius.scoring.oracle.quantum import predict_tom_orbitals_batch
            _, lumo_base = predict_tom_orbitals_batch(mols)
            homo_base = np.asarray(predict_lone_pair_homo_batch(mols), dtype=np.float32)
        else:
            homo_base = np.array([b[0] for b in base], dtype=np.float32)
            lumo_base = np.array([b[1] for b in base], dtype=np.float32)

        var_prior_homo = self._prior_std_homo ** 2  # type: ignore[operator]
        var_prior_lumo = self._prior_std_lumo ** 2  # type: ignore[operator]
        conf_homo = var_prior_homo / (var_prior_homo + std_homo ** 2)  # type: ignore[operator]
        conf_lumo = var_prior_lumo / (var_prior_lumo + std_lumo ** 2)  # type: ignore[operator]

        # PHASE-2a HOMO family fix (production path): HOMO-only lift for
        # high hetero density. Scaled by (1 - conf) so calibration-covered
        # molecules keep their fitted correction and only OOD molecules are
        # lifted. LUMO untouched.
        homo_corr = homo_base + d_homo * conf_homo  # type: ignore[operator]
        lumo_corr = lumo_base + d_lumo * conf_lumo  # type: ignore[operator]
        try:
            from aurelius.scoring.oracle.quantum import _homo_outlier_family_lift as _lift
            _lifts = np.array(
                [
                    _lift(m, sum(a.GetAtomicNum() == 9 for a in m.GetAtoms()))
                    for m in mols
                ],
                dtype=np.float32,
            )
            _ood_w = (1.0 - conf_homo).astype(np.float32)  # type: ignore[union-attr]
            homo_corr = homo_corr + _lifts * _ood_w  # type: ignore[operator]
        except Exception:
            pass

        return homo_corr, lumo_corr  # type: ignore[return-value]

    def predict_corrected(
        self, mol: Chem.Mol, base: tuple[float, float] | None = None
    ) -> tuple[float, float]:
        """Return corrected (homo_eV, lumo_eV) for a molecule.

        Falls back to the base model (LPM HOMO + TOM LUMO) if ``base`` is not
        supplied.  Out-of-domain corrections are damped using the GPR uncertainty: when σ
        is large the residual is shrunk toward zero so the result reverts to
        raw TOM.

        ADR-2026-08-07-09: the damping is the normal-normal posterior mean
        shrinkage factor

            conf = σ_prior² / (σ_prior² + σ_pred²)

        where σ_prior is the spread of the training residuals and σ_pred is
        the GPR posterior standard deviation. This is the standard shrinkage
        estimator: it is the exact posterior weight when both the prior over
        the residual and the likelihood are Gaussian, so it needs no tuned
        constant and adapts on its own when the calibration set grows.

        It replaces ``exp(-(σ/0.5)²)``, whose 0.5 eV cutoff was set by hand
        and turned out to be far too aggressive. Measured by leave-one-out
        cross-validation over the calibration set, the old rule retained a mean
        confidence of only 0.19, discarding 81% of the correction and leaving
        HOMO MAE at 1.026 eV against raw TOM's 1.165 — the Δ-layer was doing
        almost nothing. The shrinkage rule retains 0.79 and gives:

            HOMO  ρ 0.433 → 0.439,  MAE 1.026 → 0.580 eV
            LUMO  MAE 0.731 → ~0.59 eV (internally consistent xTB set)

        Note: the HOMO/LUMO values above are from different calibration sets
        (DFT for HOMO, xTB for LUMO — ADR-2026-08-09-02). LOO MAE is the
        average of both. The previously reported OOD ρ ≈ 0.51 came from a test
        that trained on its own evaluation molecules; see
        test_ood_spearman_improvement.
        """
        if base is not None:
            tom_homo, tom_lumo = base
        else:
            tom_homo, tom_lumo = _cached_base(mol)
        d_homo, d_lumo, std_homo, std_lumo = self.predict_deltas_with_uncertainty(mol)
        var_prior_homo = self._prior_std_homo ** 2  # type: ignore[operator]
        var_prior_lumo = self._prior_std_lumo ** 2  # type: ignore[operator]
        conf_homo = var_prior_homo / (var_prior_homo + std_homo ** 2)
        conf_lumo = var_prior_lumo / (var_prior_lumo + std_lumo ** 2)
        homo_corr = tom_homo + d_homo * conf_homo
        lumo_corr = tom_lumo + d_lumo * conf_lumo
        # PHASE-2a HOMO family fix: HOMO-only OOD-scaled lift, LUMO untouched.
        try:
            from aurelius.scoring.oracle.quantum import _homo_outlier_family_lift as _lift
            _n_f = sum(a.GetAtomicNum() == 9 for a in mol.GetAtoms())
            homo_corr = homo_corr + _lift(mol, _n_f) * (1.0 - conf_homo)
        except Exception:
            pass
        return homo_corr, lumo_corr

    def update_online(
        self, smiles: str, homo_tom: float, lumo_tom: float,
        homo_dft: float, lumo_dft: float
    ) -> None:
        """DEPRECATED — no-op with warning.

        ADR-2026-08-07-06: Online point-updates of the GPR are unsafe during
        long discovery runs. Each incremental ``partial_fit`` call perturbs
        the kernel hyperparameters and can drive the model into an
        overfitting or numerical-unstable regime, silently corrupting the
        Δ-correction applied to *all* subsequent candidates.

        Use ``FeedbackController.accumulate()`` + periodic
        ``FeedbackController.maybe_refit()`` instead.  ``maybe_refit``
        performs a *full* GPR retrain from the combined calibration +
        feedback set on a configurable interval (default every 5
        generations), which is both numerically stable and cheaper than
        repeated partial fits at EA-loop batch sizes.
        """
        import warnings

        warnings.warn(
            "DeltaCorrection.update_online() is deprecated (ADR-2026-08-07-06) "
            "and is now a no-op to prevent GPR state corruption during long "
            "discovery runs. Use FeedbackController.accumulate() + maybe_refit() "
            "for periodic batch refits instead.",
            DeprecationWarning,
            stacklevel=2,
        )
            # Graceful degradation: if online update fails, continue without it

    def loo_mae(self) -> float:
        """Leave-one-out cross-validation MAE (average of HOMO/LUMO errors, eV).

        Physical justification: LOO gives an honest estimate of how the
        residual model generalizes to unseen molecules — each calibration
        molecule is scored by a model that never saw it, mirroring how the
        correction is applied to novel EA candidates.

        Uses the analytical LOO formula for GPR instead of brute-force
        refitting, reducing cost from O(n⁴) to O(n³).

        HOMO LOO uses the DFT calibration set and the LPM base; LUMO LOO uses
        the xTB set and the TOM base (ADR-2026-08-09-02). Each model is evaluated
        on its own calibration molecules, against the same base the production
        oracle applies the correction to.
        """
        errors = []
        specs = [
            ("homo", self._y_homo, self._X_homo, self._calib, 0),
            ("lumo", self._y_lumo, self._X_lumo, self._lumo_calib, 1),
        ]
        for name, y, X, ref_entries, _idx in specs:
            n = len(X)
            if n == 0:
                continue
            model = self._homo_model if name == "homo" else self._lumo_model
            jitter = 1e-2 * np.eye(n)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                K = model.kernel_(X) + jitter
                K_inv = np.linalg.solve(K, np.eye(n))
                centered_y = y - y.mean()
                alpha_vec = K_inv @ centered_y
                diag_K_inv = np.diag(K_inv)
                diag_K_inv = np.where(
                    np.isfinite(diag_K_inv) & (np.abs(diag_K_inv) > 1e-12),
                    diag_K_inv, 1e-12,
                )
                loo_pred = y - alpha_vec / diag_K_inv

            for i in range(n):
                d_loo = float(loo_pred[i])
                mol = Chem.MolFromSmiles(ref_entries[i]["smiles"])
                base_val = (
                    predict_lone_pair_homo(mol)
                    if name == "homo"
                    else predict_tom_orbitals(mol)[1]
                )
                ref_val = ref_entries[i]["homo_eV" if name == "homo" else "lumo_eV"]
                pred_val = base_val + d_loo
                errors.append(abs(pred_val - ref_val))

        return float(np.mean(errors)) if errors else 0.0


_DEFAULT: DeltaCorrection | None = None


def get_delta_correction() -> DeltaCorrection:
    """Return the process-wide singleton Δ-correction model (lazy init)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = DeltaCorrection()
    return _DEFAULT


def predict_corrected_orbitals(mol: Chem.Mol) -> tuple[float, float]:
    """Public convenience wrapper: corrected (homo_eV, lumo_eV) for a molecule."""
    return get_delta_correction().predict_corrected(mol)


def compute_ood_spearman(
    ood_entries: list[dict[str, float]],
    model: DeltaCorrection | None = None,
) -> float:
    """Compute Spearman ρ between corrected HOMO predictions and DFT reference
    for out-of-distribution molecules.

    Physical justification: OOD Spearman ρ measures how well the Δ-correction
    model generalizes to novel chemical scaffolds not represented in the
    calibration set. A ρ > 0.30 indicates the correction captures meaningful
    electronic structure trends in OOD molecules, while ρ < 0.10 suggests
    the model is effectively reverting to raw TOM for novel scaffolds.

    Args:
        ood_entries: List of dicts with keys: smiles, homo_eV, lumo_eV.
        model: Optional DeltaCorrection instance. If None, uses the singleton.

    Returns:
        float: Spearman ρ between corrected HOMO and DFT HOMO for OOD molecules.
    """
    from scipy.stats import spearmanr

    if model is None:
        model = get_delta_correction()

    preds: list[float] = []
    refs: list[float] = []
    for entry in ood_entries:
        smiles = entry.get("smiles", "")
        ref_homo = entry.get("homo_eV")
        if ref_homo is None or not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        raw_h, raw_l = predict_tom_orbitals(mol)
        base_homo = predict_lone_pair_homo(mol)
        corr_h, corr_l = model.predict_corrected(mol, base=(base_homo, raw_l))
        preds.append(corr_h)
        refs.append(ref_homo)

    if len(preds) < 3:
        return 0.0
    rho, _ = spearmanr(preds, refs)
    return float(rho)
