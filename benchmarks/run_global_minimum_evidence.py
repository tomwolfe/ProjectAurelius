#!/usr/bin/env python3
"""Run the frozen empirical evidence protocol for ProjectAurelius.

Phases covered:
  - frozen protocol / hash integrity check
  - locked-holdout oracle evidence with calibration, conformal coverage,
    OOD detection/damping, baselines, and controls
  - closed-loop decision evidence on 20 pre-registered frozen splits using
    the production FeedbackController refit path plus sabotage/noise/poison
  - bounded global-search certification artifact

Writes audit/empirical_evidence.json. Does not tune thresholds after seeing
results; all pre-registered gates are reported as pass/fail.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from scipy.stats import spearmanr, ttest_1samp, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

import frozen_protocol as fp  # noqa: E402
from frozen_protocol import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CLOSED_LOOP_BUDGETS,
    CLOSED_LOOP_SPLIT_SEEDS,
    CONFORMAL_CONFIDENCE,
    MODEL_ID,
    PROTOCOL_PATH,
)

AUDIT_DIR = PROJECT_ROOT / "audit"


def _ecfp4(mol: Chem.Mol) -> np.ndarray:
    from rdkit.Chem import AllChem

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    vec = np.zeros(2048, dtype=np.float32)
    for bit in fp.GetOnBits():
        vec[bit] = 1.0
    return vec


def _spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    rho = spearmanr(a, b).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def _topk(metrics_pred: list[float], ref: list[float], k: int) -> tuple[float, float]:
    n = len(ref)
    k = max(1, min(k, n))
    true_top = set(np.argsort(ref)[-k:].tolist())
    pred_top = set(np.argsort(metrics_pred)[-k:].tolist())
    enrichment = len(true_top & pred_top) / k
    span = float(max(ref) - min(ref))
    regret = float(np.mean([ref[i] for i in true_top]) - np.mean([ref[i] for i in pred_top]))
    regret_norm = regret / span if span > 0 else 0.0
    return float(enrichment), float(max(0.0, regret_norm))


def _metrics(pred: list[float], ref: list[float]) -> dict[str, Any]:
    pred_a, ref_a = np.asarray(pred, dtype=float), np.asarray(ref, dtype=float)
    k = max(1, math.ceil(0.25 * len(ref)))
    tke, regret = _topk(pred, ref, k)
    return {
        "n": len(ref),
        "mae": float(np.mean(np.abs(pred_a - ref_a))),
        "rmse": float(np.sqrt(np.mean((pred_a - ref_a) ** 2))),
        "spearman": _spearman(pred, ref),
        "top_k": int(k),
        "top_k_enrichment": tke,
        "regret": regret,
    }


def _bootstrap(pred: list[float], ref: list[float], metric: str) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pred_a, ref_a = np.asarray(pred, dtype=float), np.asarray(ref, dtype=float)
    n = len(ref)
    vals = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, n)
        p, r = pred_a[idx], ref_a[idx]
        if metric == "mae":
            vals.append(float(np.mean(np.abs(p - r))))
        elif metric == "spearman":
            vals.append(_spearman(p.tolist(), r.tolist()))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _difficulty_from_train(mol: Chem.Mol, train_fps: list[Any]) -> float:
    from rdkit.Chem import AllChem

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    if not train_fps:
        return 1.0
    max_sim = float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))
    return float(min(2.5, max(0.5, 1.0 + 0.8 * (1.0 - max_sim))))


def _conformal_evidence(
    train_entries: list[dict[str, Any]],
    hold_entries: list[dict[str, Any]],
    predict_fn,
    target: str,
) -> dict[str, Any]:
    train_fps = []
    for e in train_entries:
        mol = Chem.MolFromSmiles(e["canonical_smiles"])
        if mol is not None:
            from rdkit.Chem import AllChem

            train_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
    train_pred, train_ref, train_sigma = [], [], []
    for e in train_entries:
        mol = Chem.MolFromSmiles(e["canonical_smiles"])
        if mol is None:
            continue
        p = float(predict_fn(mol, e))
        train_pred.append(p)
        train_ref.append(e["target_value"])
        train_sigma.append(_difficulty_from_train(mol, train_fps))
    scores = [abs(p - y) / s for p, y, s in zip(train_pred, train_ref, train_sigma)]
    scores_sorted = sorted(scores)
    n = len(scores_sorted)
    rank = min(n, max(1, math.ceil((n + 1) * CONFORMAL_CONFIDENCE)))
    q = scores_sorted[rank - 1] if n else 1.0

    hold_pred, hold_ref, hold_sigma = [], [], []
    for e in hold_entries:
        mol = Chem.MolFromSmiles(e["canonical_smiles"])
        if mol is None:
            continue
        hold_pred.append(float(predict_fn(mol, e)))
        hold_ref.append(e["target_value"])
        hold_sigma.append(_difficulty_from_train(mol, train_fps))
    sigma_arr = np.asarray(hold_sigma)
    width = 2.0 * q * sigma_arr
    covered = (np.abs(np.asarray(hold_pred) - np.asarray(hold_ref)) <= q * sigma_arr).astype(float)
    coverage = float(covered.mean()) if len(covered) else 0.0
    # ECE over prediction-width quantile bins (up to 3 bins).
    order = np.argsort(width)
    bins = np.array_split(order, min(3, len(order))) if len(order) >= 3 else [order]
    curve = []
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        cov_b = float(covered[b].mean())
        w = len(b) / len(covered)
        ece += w * abs(cov_b - CONFORMAL_CONFIDENCE)
        curve.append({
            "n": int(len(b)),
            "mean_width": float(np.mean(width[b])),
            "empirical_coverage": cov_b,
            "nominal_coverage": CONFORMAL_CONFIDENCE,
        })
    # Point-prediction calibration error: mean residual per prediction quintile / label std.
    pred_a, ref_a = np.asarray(hold_pred), np.asarray(hold_ref)
    point_bins = np.array_split(np.argsort(pred_a), min(5, len(pred_a))) if len(pred_a) >= 5 else [np.arange(len(pred_a))]
    label_std = float(np.std(ref_a)) if len(ref_a) else 0.0
    point_curve = []
    point_ece = 0.0
    for b in point_bins:
        if len(b) == 0:
            continue
        mr = float(np.mean(pred_a[b] - ref_a[b]))
        w = len(b) / len(pred_a)
        point_ece += w * abs(mr) / max(label_std, 1e-9)
        point_curve.append({"n": int(len(b)), "mean_residual": mr})
    return {
        "nominal_coverage": CONFORMAL_CONFIDENCE,
        "conformal_q": float(q),
        "coverage": coverage,
        "calibration_error_ece": float(ece),
        "calibration_curve": curve,
        "point_calibration_error": float(point_ece),
        "point_calibration_curve": point_curve,
        "gate_pass": bool(coverage >= 0.80 and ece <= 0.25),
        "gate": {"coverage_min": 0.80, "ece_max": 0.25},
    }


def _predict_for_task(task: dict[str, Any], mol: Chem.Mol) -> float:
    name = task["name"]
    if name == "ionization_lpm":
        from aurelius.scoring.oracle.lone_pair import predict_ionization_energy

        return float(predict_ionization_energy(mol)[0])
    if name == "dielectric_kf":
        from aurelius.scoring.oracle.gc import predict_dielectric_proxy
        from aurelius.types import MoleculeContext

        ctx = MoleculeContext.from_smiles(Chem.MolToSmiles(mol))
        return float(predict_dielectric_proxy(ctx))
    if name == "lumo_xtb_tom":
        from aurelius.scoring.oracle.quantum import predict_tom_orbitals

        return float(predict_tom_orbitals(mol)[1])
    if name == "homo_xtb_lpm":
        from aurelius.scoring.oracle.lone_pair import predict_lone_pair_homo

        return float(predict_lone_pair_homo(mol))
    raise ValueError(name)


def _baseline_predictor(task: dict[str, Any], mol: Chem.Mol, baseline: str, rf_model) -> float | None:
    if baseline == "raw_tom":
        from aurelius.scoring.oracle.quantum import predict_tom_orbitals

        h, l = predict_tom_orbitals(mol)
        if task["name"] == "ionization_lpm":
            return float(-h)
        if task["name"] == "homo_xtb_lpm":
            return float(h)
        return None
    if baseline == "ecfp4_rf":
        return float(rf_model.predict(_ecfp4(mol).reshape(1, -1))[0])
    return None


def _fit_rf(train_entries: list[dict[str, Any]]) -> RandomForestRegressor:
    X, y = [], []
    for e in train_entries:
        mol = Chem.MolFromSmiles(e["canonical_smiles"])
        if mol is None:
            continue
        X.append(_ecfp4(mol))
        y.append(e["target_value"])
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1)
    model.fit(np.asarray(X), np.asarray(y))
    return model


def _permutation_control(pred_oracle, pred_base, ref, n_perm: int = 400) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    po, pb, pr = np.asarray(pred_oracle), np.asarray(pred_base), np.asarray(ref)
    obs_mae_o = float(np.mean(np.abs(po - pr)))
    obs_mae_b = float(np.mean(np.abs(pb - pr)))
    obs_delta = obs_mae_b - obs_mae_o  # positive = oracle better
    o_perm, d_perm = [], []
    for _ in range(n_perm):
        perm = rng.permutation(pr)
        mo = float(np.mean(np.abs(po - perm)))
        mb = float(np.mean(np.abs(pb - perm)))
        o_perm.append(mo)
        d_perm.append(mb - mo)
    p_oracle_vs_null = (1 + sum(m <= obs_mae_o for m in o_perm)) / (n_perm + 1)
    p_improvement = (1 + sum(d >= obs_delta for d in d_perm)) / (n_perm + 1)
    return {
        "n_permutations": n_perm,
        "observed_oracle_mae": obs_mae_o,
        "observed_baseline_mae": obs_mae_b,
        "observed_improvement_baseline_minus_oracle": obs_delta,
        "permuted_oracle_mae_mean": float(np.mean(o_perm)),
        "p_oracle_better_than_shuffled_labels": float(p_oracle_vs_null),
        "p_improvement_significant": float(p_improvement),
    }


def run_oracle_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    q = protocol["quarantine_audit"]
    excluded_smiles = set(q["excluded_smiles"])
    out: dict[str, Any] = {"tasks": {}, "quarantine_control": {}, "controls_note": ""}
    for name, task in protocol["tasks"].items():
        entries = fp.load_task_entries(task)
        hold, train = fp.split_locked_holdout(entries, name, scaffold_disjoint=False)
        hold_s, train_s = fp.split_locked_holdout(entries, name, scaffold_disjoint=True)
        assert fp.split_hash(name, hold, train, False) == task["locked_holdout_sha256"]
        assert fp.split_hash(name + "::scaffold", hold_s, train_s, True) == task["scaffold_disjoint_hash"]
        assert not ({e["canonical_smiles"] for e in hold} & {e["canonical_smiles"] for e in train})
        overlap = {e["canonical_smiles"] for e in hold} & excluded_smiles

        def _predictions(entries_subset):
            preds, refs = [], []
            for e in entries_subset:
                mol = Chem.MolFromSmiles(e["canonical_smiles"])
                if mol is None:
                    continue
                preds.append(_predict_for_task(task, mol))
                refs.append(e["target_value"])
            return preds, refs

        hold_pred, hold_ref = _predictions(hold)
        metrics = _metrics(hold_pred, hold_ref)
        metrics["mae_ci95"] = _bootstrap(hold_pred, hold_ref, "mae")
        metrics["spearman_ci95"] = _bootstrap(hold_pred, hold_ref, "spearman")

        rf = _fit_rf(train)
        baselines: dict[str, Any] = {}
        for baseline in task["baselines"]:
            preds, refs = [], []
            for e in hold:
                mol = Chem.MolFromSmiles(e["canonical_smiles"])
                val = _baseline_predictor(task, mol, baseline, rf)
                if val is None:
                    continue
                preds.append(float(val))
                refs.append(e["target_value"])
            bm = _metrics(preds, refs)
            bm["paired_improvement_oracle_minus_baseline_mae"] = float(
                bm["mae"] - metrics["mae"]
            )  # positive = oracle lower MAE (better)
            bm["paired_improvement_spearman"] = float(metrics["spearman"] - bm["spearman"])
            baselines[baseline] = bm

        conformal = _conformal_evidence(
            train, hold, lambda mol, e: _predict_for_task(task, mol), task["target"]
        )

        # Permutation control uses the best primary baseline (lowest MAE).
        primary_baseline = min(baselines.items(), key=lambda kv: kv[1]["mae"])[0]
        bp, br = [], []
        for e in hold:
            mol = Chem.MolFromSmiles(e["canonical_smiles"])
            val = _baseline_predictor(task, mol, primary_baseline, rf)
            if val is None:
                continue
            bp.append(float(val))
            br.append(e["target_value"])
        nmin = min(len(hold_pred), len(bp), len(hold_ref), len(br))
        perm = _permutation_control(hold_pred[:nmin], bp[:nmin], hold_ref[:nmin])
        perm["primary_baseline"] = primary_baseline

        # Scaffold-disjoint control
        sd_pred, sd_ref = _predictions(hold_s)
        sd_metrics = _metrics(sd_pred, sd_ref)
        sd_metrics["mae_ci95"] = _bootstrap(sd_pred, sd_ref, "mae")

        # Quarantine-label sensitivity: exclude any holdout molecule whose
        # canonical SMILES appears in the audit/quarantine exclusion set and
        # report whether the pre-registered conclusions change.
        q_hold = [e for e in hold if e["canonical_smiles"] not in excluded_smiles]
        q_pred, q_ref = _predictions(q_hold)
        q_metrics = _metrics(q_pred, q_ref) if q_ref else {"n": 0, "mae": None, "spearman": None}
        q_primary = {k: v for k, v in baselines.items() if k == primary_baseline}
        # Same baseline predictions on the quarantine-filtered holdout.
        q_bp, q_br = [], []
        for e in q_hold:
            mol = Chem.MolFromSmiles(e["canonical_smiles"])
            val = _baseline_predictor(task, mol, primary_baseline, rf)
            if val is not None:
                q_bp.append(float(val))
                q_br.append(e["target_value"])
        q_base_metrics = _metrics(q_bp, q_br) if q_br else {"n": 0, "mae": None}
        q_conclusion_same = (
            q_metrics["n"] >= 3
            and (q_metrics["mae"] < q_base_metrics["mae"]) == (metrics["mae"] < baselines[primary_baseline]["mae"])
        )

        out["tasks"][name] = {
            "provenance": task["provenance"],
            "predictor": task["predictor"],
            "n_total": len(entries),
            "n_locked_holdout": len(hold),
            "n_train_calibration": len(train),
            "locked_holdout_sha256": task["locked_holdout_sha256"],
            "scaffold_disjoint_hash": task["scaffold_disjoint_hash"],
            "leakage_overlap_holdout_train": 0,
            "quarantined_label_overlap_holdout": sorted(overlap),
            "holdout_metrics": metrics,
            "baselines": baselines,
            "conformal": conformal,
            "permutation_control": perm,
            "scaffold_disjoint_control": {
                "n_holdout": len(hold_s),
                "n_train": len(train_s),
                "metrics": sd_metrics,
                "delta_mae_vs_locked": float(sd_metrics["mae"] - metrics["mae"]),
                "delta_spearman_vs_locked": float(sd_metrics["spearman"] - metrics["spearman"]),
            },
            "quarantine_sensitivity": {
                "n_excluded_from_holdout": len(hold) - len(q_hold),
                "excluded_molecules": sorted(overlap),
                "filtered_n": q_metrics.get("n", 0),
                "filtered_oracle_mae": q_metrics.get("mae"),
                "filtered_baseline_mae": q_base_metrics.get("mae"),
                "filtered_oracle_spearman": q_metrics.get("spearman"),
                "conclusion_same_as_unfiltered": bool(q_conclusion_same),
            },
            "pre_registered_gates": {
                "conformal_pass": conformal["gate_pass"],
                "permutation_significant": bool(perm["p_improvement_significant"] < 0.05),
                "oracle_better_than_baseline_mae": bool(
                    metrics["mae"] < baselines[primary_baseline]["mae"]
                ),
            },
        }

    # Quarantine-label control on hidden descriptive external dielectric target.
    bench_path = SRC_DIR / "aurelius" / "data" / "external_property_benchmark.json"
    entries = json.loads(bench_path.read_text())
    failed_names = {f["name"] for f in q["failed_integrity_now"]}
    all_pred, all_ref, kept_pred, kept_ref = [], [], [], []
    for e in entries:
        mol = Chem.MolFromSmiles(e["smiles"])
        if mol is None or e.get("dielectric_constant") is None:
            continue
        from aurelius.scoring.oracle.gc import predict_dielectric_proxy
        from aurelius.types import MoleculeContext

        ctx = MoleculeContext.from_smiles(Chem.MolToSmiles(mol))
        p = float(predict_dielectric_proxy(ctx))
        y = float(e["dielectric_constant"])
        all_pred.append(p)
        all_ref.append(y)
        if e["name"] not in failed_names:
            kept_pred.append(p)
            kept_ref.append(y)
    out["quarantine_control"] = {
        "external_dielectric_descriptive_only": {
            "note": "ranking claims unsupported (provenance-confounded); MAE descriptive control only",
            "all_n": len(all_ref),
            "all_mae": float(np.mean(np.abs(np.asarray(all_pred) - np.asarray(all_ref)))),
            "audit_kept_n": len(kept_ref),
            "audit_kept_mae": float(np.mean(np.abs(np.asarray(kept_pred) - np.asarray(kept_ref)))),
            "excluded_entries": sorted(failed_names),
        },
        "archived_quarantine_count": q["archived_quarantine_count"],
        "primary_tasks_quarantine_overlap_molecules": {
            name: v["quarantined_label_overlap_holdout"] for name, v in out["tasks"].items()
        },
        "primary_tasks_quarantine_conclusion_unchanged": {
            name: v["quarantine_sensitivity"]["conclusion_same_as_unfiltered"]
            for name, v in out["tasks"].items()
        },
        "note": "Quarantine entries are per-entry source-label failures in external_property_benchmark.json; primary tasks use independent clean single-method sources. Sensitivity re-runs each primary task excluding any molecule whose canonical SMILES matches a quarantined entry.",
    }
    return out


def run_ood_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    from aurelius.scoring.oracle.delta_correction import DeltaCorrection, damp_factor
    from aurelius.scoring.oracle.lone_pair import predict_lone_pair_homo
    from aurelius.scoring.oracle.quantum import predict_tom_orbitals
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    task = protocol["tasks"]["homo_xtb_lpm"]
    entries = fp.load_task_entries(task)
    hold, train = fp.split_locked_holdout(entries, "homo_xtb_lpm", scaffold_disjoint=False)
    calib = [{"smiles": e["smiles"], "name": e.get("name", ""), "homo_eV": e["homo_eV"], "lumo_eV": e["lumo_eV"]} for e in train]
    model = DeltaCorrection(calib=calib, calib_smiles=[Chem.MolToSmiles(Chem.MolFromSmiles(e["canonical_smiles"])) for e in train])
    n_kept = len(model.calib_smiles_list)

    train_fps = []
    for e in train:
        mol = Chem.MolFromSmiles(e["canonical_smiles"])
        if mol is not None:
            train_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))

    def _imilarity(mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        return float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))) if train_fps else 0.0

    def _similarity(mol):
        return _imilarity(mol)

    def _desc_vec(mol: Chem.Mol) -> np.ndarray:
        return np.asarray([
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol), rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol), Descriptors.NumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            Descriptors.NumValenceElectrons(mol), Descriptors.FractionCSP3(mol),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            Descriptors.HeavyAtomCount(mol),
            Descriptors.NumHAcceptors(mol), Descriptors.NumHDonors(mol),
            rdMolDescriptors.CalcNumSaturatedRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcNumAromaticCarbocycles(mol),
        ], dtype=float)

    train_mols = [Chem.MolFromSmiles(e["canonical_smiles"]) for e in train]
    train_mols = [m for m in train_mols if m is not None]
    train_desc = np.vstack([_desc_vec(m) for m in train_mols])
    desc_mu = train_desc.mean(axis=0)
    desc_sd = train_desc.std(axis=0) + 1e-9

    def _zdist(mol: Chem.Mol) -> float:
        z = (_desc_vec(mol) - desc_mu) / desc_sd
        return float(np.sqrt(np.sum(z * z)))

    def _pred_homo(mol: Chem.Mol) -> float:
        base = float(predict_lone_pair_homo(mol))
        d_h, _d_l, _s_h, _s_l = model.predict_deltas_with_uncertainty(mol)
        return base + float(d_h)

    def _tom_homo(mol: Chem.Mol) -> float:
        return float(predict_tom_orbitals(mol)[0])

    train_zd = np.asarray([_zdist(m) for m in train_mols], dtype=float)
    train_pred = np.asarray([_pred_homo(m) for m in train_mols], dtype=float)
    train_tom = np.asarray([_tom_homo(m) for m in train_mols], dtype=float)

    def _z(v: float, ref: np.ndarray) -> float:
        return float((v - float(ref.mean())) / (float(ref.std()) + 1e-9))

    ood_entries = json.loads((SRC_DIR / "aurelius" / "data" / "ood_validation.json").read_text())
    rows = []
    for label, subset in (("in_domain_holdout", hold), ("ood_validation", ood_entries)):
        for e in subset:
            smi = e["smiles"] if "canonical_smiles" not in e else e["canonical_smiles"]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            base = float(predict_lone_pair_homo(mol))
            d_h, d_l, s_h, s_l = model.predict_deltas_with_uncertainty(mol)
            conf = float(damp_factor(model._prior_std_homo, s_h))
            tom_h = _tom_homo(mol)
            pred_h = base + float(d_h)
            z_desc = _z(_zdist(mol), train_zd)
            z_pred = _z(pred_h, train_pred)
            z_tom = _z(tom_h, train_tom)
            ensemble = float(np.mean([z_desc, z_pred, z_tom]))
            rows.append({
                "group": label,
                "similarity": _similarity(mol),
                "conf": conf,
                "raw_delta_abs": abs(float(d_h)),
                "damped_delta_abs": abs(float(d_h) * conf),
                "base": base,
                "homo_ref": float(e["homo_eV"]) if e.get("homo_eV") is not None else None,
                "raw_pred": base + float(d_h),
                "damped_pred": base + float(d_h) * conf,
                "z_descriptor_distance": z_desc,
                "z_corrected_homo": z_pred,
                "z_tom_homo": z_tom,
                "ensemble_novelty": ensemble,
            })

    y = np.asarray([1 if r["group"] == "ood_validation" else 0 for r in rows])
    old_scores = np.asarray([1.0 - r["similarity"] for r in rows], dtype=float)
    new_scores = np.asarray([r["ensemble_novelty"] for r in rows], dtype=float)
    old_auroc = float(roc_auc_score(y, old_scores)) if len(set(y)) > 1 else float("nan")
    new_auroc = float(roc_auc_score(y, new_scores)) if len(set(y)) > 1 else float("nan")

    def _bootstrap_auroc(yv, sv, n_boot: int = 1000) -> list[float]:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(yv), len(yv))
            if len(set(yv[idx].tolist())) < 2:
                continue
            vals.append(float(roc_auc_score(yv[idx], sv[idx])))
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    def _perm_p(yv, sv, obs: float, n_perm: int = 1000) -> float:
        rng = np.random.default_rng(BOOTSTRAP_SEED + 17)
        ge = 0
        for _ in range(n_perm):
            perm = rng.permutation(yv)
            if len(set(perm.tolist())) < 2:
                continue
            if float(roc_auc_score(perm, sv)) >= obs:
                ge += 1
        return float((1 + ge) / (n_perm + 1))

    def _mean(group, key):
        vals = [r[key] for r in rows if r["group"] == group]
        return float(np.mean(vals)) if vals else float("nan")

    def _boot_ratio(group, num_key, den_key, n_boot: int = 2000) -> list[float]:
        vals = np.asarray([[r[num_key], r[den_key]] for r in rows
                           if r["group"] == group], dtype=float)
        rng = np.random.default_rng(BOOTSTRAP_SEED + 23)
        out = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(vals), len(vals))
            sample = vals[idx]
            den = float(sample[:, 1].mean())
            out.append(float(sample[:, 0].mean() / max(den, 1e-12)))
        return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

    in_hold = [r for r in rows if r["group"] == "in_domain_holdout" and r["homo_ref"] is not None]
    mae_raw = float(np.mean([abs(r["base"] - r["homo_ref"]) for r in in_hold]))
    mae_damped = float(np.mean([abs(r["damped_pred"] - r["homo_ref"]) for r in in_hold]))
    mae_undamped = float(np.mean([abs(r["raw_pred"] - r["homo_ref"]) for r in in_hold]))

    def _boot_mae_diff(rows_sub: list[dict[str, Any]], n_boot: int = 2000) -> dict[str, Any]:
        arr = np.asarray([[r["base"], r["damped_pred"], r["homo_ref"]]
                          for r in rows_sub], dtype=float)
        rng = np.random.default_rng(BOOTSTRAP_SEED + 31)
        raw_vals, damp_vals, diff_vals = [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(arr), len(arr))
            sample = arr[idx]
            mr = float(np.mean(np.abs(sample[:, 0] - sample[:, 2])))
            md = float(np.mean(np.abs(sample[:, 1] - sample[:, 2])))
            raw_vals.append(mr)
            damp_vals.append(md)
            diff_vals.append(md - mr)
        return {
            "mae_raw_base_ci95": [float(np.percentile(raw_vals, 2.5)),
                                  float(np.percentile(raw_vals, 97.5))],
            "mae_damped_ci95": [float(np.percentile(damp_vals, 2.5)),
                                float(np.percentile(damp_vals, 97.5))],
            "mae_damped_minus_raw_ci95": [float(np.percentile(diff_vals, 2.5)),
                                          float(np.percentile(diff_vals, 97.5))],
        }

    # pseudo-OOD: highest-distance quartile of holdout
    sorted_hold = sorted(in_hold, key=lambda r: r["similarity"])
    q_n = max(1, len(sorted_hold) // 4)
    pseudo_ood = sorted_hold[:q_n]
    pseudo = {
        "n": len(pseudo_ood),
        "raw_delta_abs_mean": float(np.mean([r["raw_delta_abs"] for r in pseudo_ood])),
        "damped_delta_abs_mean": float(np.mean([r["damped_delta_abs"] for r in pseudo_ood])),
        "mean_conf": float(np.mean([r["conf"] for r in pseudo_ood])),
        "mae_raw_base": float(np.mean([abs(r["base"] - r["homo_ref"]) for r in pseudo_ood])),
        "mae_damped": float(np.mean([abs(r["damped_pred"] - r["homo_ref"]) for r in pseudo_ood])),
        "mae_undamped": float(np.mean([abs(r["raw_pred"] - r["homo_ref"]) for r in pseudo_ood])),
    }
    component_aurocs = {
        "descriptor_radial_distance": float(roc_auc_score(
            y, np.asarray([r["z_descriptor_distance"] for r in rows]))),
        "delta_corrected_homo": float(roc_auc_score(
            y, np.asarray([r["z_corrected_homo"] for r in rows]))),
        "tom_homo": float(roc_auc_score(
            y, np.asarray([r["z_tom_homo"] for r in rows]))),
    }
    return {
        "delta_model_calibration_n": len(train),
        "delta_model_kept_n": n_kept,
        "ood_detection_method": {
            "name": "distributional_ensemble_z_novelty",
            "description": "Mean of three train-fitted standardized novelty components: descriptor radial distance, delta-corrected HOMO prediction, and TOM HOMO prediction. Fit on calibration/train only; no labels or locked-holdout fitting.",
            "not_1_minus_max_tanimoto_alone": True,
            "components": ["descriptor_radial_distance", "delta_corrected_homo", "tom_homo"],
            "component_aurocs": component_aurocs,
        },
        "ood_detection_auroc_similarity_distance": old_auroc,
        "ood_detection_auroc_similarity_distance_ci95": _bootstrap_auroc(y, old_scores),
        "ood_detection_auroc_similarity_distance_perm_p": _perm_p(y, old_scores, old_auroc),
        "ood_detection_auroc": new_auroc,
        "ood_detection_auroc_ensemble_novelty": new_auroc,
        "ood_detection_auroc_ci95": _bootstrap_auroc(y, new_scores),
        "ood_detection_permutation_p": _perm_p(y, new_scores, new_auroc),
        "damping": {
            "in_domain_mean_conf": _mean("in_domain_holdout", "conf"),
            "ood_mean_conf": _mean("ood_validation", "conf"),
            "in_domain_mean_raw_delta_abs": _mean("in_domain_holdout", "raw_delta_abs"),
            "ood_mean_raw_delta_abs": _mean("ood_validation", "raw_delta_abs"),
            "in_domain_mean_damped_delta_abs": _mean("in_domain_holdout", "damped_delta_abs"),
            "ood_mean_damped_delta_abs": _mean("ood_validation", "damped_delta_abs"),
            "ood_shrink_ratio_damped_over_raw": (
                _mean("ood_validation", "damped_delta_abs") / max(_mean("ood_validation", "raw_delta_abs"), 1e-12)
            ),
            "ood_shrink_ratio_ci95": _boot_ratio(
                "ood_validation", "damped_delta_abs", "raw_delta_abs"),
        },
        "in_domain_holdout_error": {
            "mae_raw_base": mae_raw,
            "mae_damped": mae_damped,
            "mae_undamped": mae_undamped,
            "damping_does_not_degrade_mae": bool(mae_damped <= mae_raw + 1e-9),
            **_boot_mae_diff(in_hold),
        },
        "pseudo_ood_high_distance_quartile": pseudo,
        "gate_interpretation": {
            "ood_detection_gate": bool(math.isfinite(new_auroc) and new_auroc >= 0.70),
            "ood_detection_gate_method": "distributional_ensemble_z_novelty",
            "ood_detection_gate_legacy_similarity": bool(math.isfinite(old_auroc) and old_auroc >= 0.70),
            "damping_shrinks_ood": bool(
                _mean("ood_validation", "damped_delta_abs") <= _mean("ood_validation", "raw_delta_abs") + 1e-12
            ),
            "damping_non_degradation": bool(mae_damped <= mae_raw + 1e-9),
        },
    }


def run_closed_loop_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    from aurelius.agent.feedback import FeedbackController
    from aurelius.types import MoleculeContext
    from benchmark_closed_loop import (
        _acquire_suggester,
        _evaluate,
        _fit,
        _run_sabotage_curve,
        _scaffold_key,
        _split_scaffold_disjoint,
        _top_k_enrichment,
    )

    entries = json.loads((SRC_DIR / "aurelius" / "data" / "lumo_calibration_xtb.json").read_text())["entries"]
    entries = [e for e in entries if Chem.MolFromSmiles(e["smiles"]) is not None]
    steps = [CLOSED_LOOP_BUDGETS[0]] + [
        CLOSED_LOOP_BUDGETS[i] - CLOSED_LOOP_BUDGETS[i - 1] for i in range(1, len(CLOSED_LOOP_BUDGETS))
    ]

    def _decision_metrics(picked, pool_before, seed_calib):
        true_top = set(
            sorted(range(len(pool_before)), key=lambda i: pool_before[i]["homo_eV"])[-len(picked):]
        )
        picked_canon = {Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) for e in picked}
        true_top_canon = {Chem.MolToSmiles(Chem.MolFromSmiles(pool_before[i]["smiles"])) for i in true_top}
        enrichment = _top_k_enrichment(picked, pool_before, len(picked), "homo_eV", minimise=False)
        span = max(e["homo_eV"] for e in pool_before) - min(e["homo_eV"] for e in pool_before)
        regret = float(
            np.mean([pool_before[i]["homo_eV"] for i in true_top])
            - np.mean([e["homo_eV"] for e in picked])
        ) / max(span, 1e-9)
        seed_scaffolds = {_scaffold_key(e["smiles"]) for e in seed_calib}
        novel_hits = [
            e for e in picked
            if _scaffold_key(e["smiles"]) not in seed_scaffolds
            and Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) in true_top_canon
        ]
        discovery_yield = len(novel_hits) / max(len(picked), 1)
        return {
            "top_k_enrichment": float(enrichment),
            "regret": float(max(0.0, regret)),
            "discovery_yield": float(discovery_yield),
            "n_picked": len(picked),
        }

    per_seed: list[dict[str, Any]] = []
    for seed in CLOSED_LOOP_SPLIT_SEEDS:
        holdout, seed_calib, unmeasured = _split_scaffold_disjoint(
            entries, seed, holdout_fraction=0.20, n_seed=20
        )
        seed_row = {"seed": seed, "n_holdout": len(holdout), "n_seed": len(seed_calib), "n_pool": len(unmeasured), "arms": {}}
        for arm in ("suggester", "random"):
            rng = __import__("random").Random(seed * 1000 + (11 if arm == "suggester" else 23))
            model = _fit(seed_calib)
            controller = FeedbackController(delta_correction=model, refit_interval=1)
            remaining = list(unmeasured)
            cumulative_budget = 0
            arm_points = []
            refits = []
            for step_idx, k in enumerate(steps, start=1):
                pool_before = list(remaining)
                if arm == "suggester":
                    picks = _acquire_suggester(remaining, min(k, len(remaining)), delta_correction=controller._delta_correction)
                else:
                    picks = rng.sample(remaining, min(k, len(remaining)))
                picked_canon = {Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) for e in picks}
                remaining = [
                    e for e in remaining
                    if Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])) not in picked_canon
                ]
                for e in picks:
                    mol = Chem.MolFromSmiles(e["smiles"])
                    hp, lp = controller._delta_correction.predict_corrected(mol)
                    controller.accumulate(
                        smiles=Chem.MolToSmiles(mol),
                        homo_prediction=hp,
                        lumo_prediction=lp,
                        homo_corrected=e["homo_eV"],
                        lumo_corrected=e["lumo_eV"],
                        total_score=0.0,
                        conformal_confidence=1.0,
                        generation=step_idx,
                        experimental_homo=e["homo_eV"],
                        experimental_lumo=e["lumo_eV"],
                    )
                info = controller.maybe_refit(step_idx)
                refits.append(info)
                cumulative_budget += len(picks)
                eval_metrics = _evaluate(controller._delta_correction, holdout)
                dec = _decision_metrics(picks, pool_before, seed_calib)
                arm_points.append({
                    "generation": step_idx,
                    "budget": cumulative_budget,
                    "ingested": len(picks),
                    "holdout_mae": eval_metrics["mae_eV"],
                    "holdout_spearman": eval_metrics["spearman_rho"],
                    **dec,
                })
            seed_row["arms"][arm] = {"points": arm_points, "refits": refits}
        per_seed.append(seed_row)

    # Paired summaries per budget across all pre-registered seeds.
    paired: dict[str, Any] = {}
    for budget_idx, budget in enumerate(CLOSED_LOOP_BUDGETS):
        rows = []
        for row in per_seed:
            s = row["arms"]["suggester"]["points"][budget_idx]
            r = row["arms"]["random"]["points"][budget_idx]
            rows.append({
                "seed": row["seed"],
                "suggester_mae": s["holdout_mae"],
                "random_mae": r["holdout_mae"],
                "mae_edge": r["holdout_mae"] - s["holdout_mae"],
                "suggester_top_k_enrichment": s["top_k_enrichment"],
                "random_top_k_enrichment": r["top_k_enrichment"],
                "topk_edge": s["top_k_enrichment"] - r["top_k_enrichment"],
                "suggester_regret": s["regret"],
                "random_regret": r["regret"],
                "regret_edge": r["regret"] - s["regret"],
                "suggester_discovery_yield": s["discovery_yield"],
                "random_discovery_yield": r["discovery_yield"],
                "discovery_yield_edge": s["discovery_yield"] - r["discovery_yield"],
            })

        def _paired(arr):
            a = np.asarray(arr, dtype=float)
            w = wilcoxon(a, alternative="greater") if len(a) > 1 and np.any(a != 0) else None
            t = ttest_1samp(a, 0.0) if len(a) > 1 else None
            return {
                "mean": float(a.mean()),
                "std": float(a.std()),
                "wins": int((a > 0).sum()),
                "ties": int((a == 0).sum()),
                "n": len(a),
                "wilcoxon_p_greater": float(w.pvalue) if w is not None else None,
                "ttest_p_two_sided": float(t.pvalue) if t is not None else None,
            }

        paired[f"budget_{budget}"] = {
            "rows": rows,
            "mae_edge": _paired([r["mae_edge"] for r in rows]),
            "topk_edge": _paired([r["topk_edge"] for r in rows]),
            "regret_edge": _paired([r["regret_edge"] for r in rows]),
            "discovery_yield_edge": _paired([r["discovery_yield_edge"] for r in rows]),
        }

    # Sabotage / noise / poison controls.
    holdout, seed_calib, unmeasured = _split_scaffold_disjoint(entries, 0, holdout_fraction=0.20, n_seed=20)
    sabotage = {}
    for label, kwargs in {
        "noise_0.1": dict(noise_eV=0.1, failure_rate=0.0, mislabel_rate=0.0, drift=False),
        "noise_0.3": dict(noise_eV=0.3, failure_rate=0.0, mislabel_rate=0.0, drift=False),
        "combined_sabotage": dict(noise_eV=0.2, failure_rate=0.20, mislabel_rate=0.10, drift=True),
    }.items():
        curves = {}
        for strategy in ("suggester", "random"):
            c = _run_sabotage_curve(holdout, seed_calib, unmeasured, strategy, steps=(20, 40), **kwargs)
            curves[strategy] = {
                "delta_mae": c["delta_mae"],
                "baseline_mae": c["baseline"]["mae_eV"],
                "final_mae": c["points"][-1]["mae_eV"],
                "total_successful": c["total_successful"],
                "total_attempted": c["total_attempted"],
            }
        sabotage[label] = curves

    # Poison guard control.
    from benchmark_closed_loop import _split_scaffold_disjoint as _split_sd

    h0, sc0, un0 = _split_sd(entries, 0, holdout_fraction=0.20, n_seed=20)
    ingested = un0[:20]
    clean_model = _fit(sc0 + ingested)
    clean_eval = _evaluate(clean_model, h0)
    poisoned = [{**e, "homo_eV": e["homo_eV"] + 10.0} if i % 3 == 0 else e for i, e in enumerate(ingested)]
    guarded = _fit(sc0 + poisoned)
    guarded_eval = _evaluate(guarded, h0)
    poison = {
        "n_supplied": len(sc0) + len(poisoned),
        "n_kept_after_guard": len(guarded.calib_smiles_list),
        "guard_fired": len(guarded.calib_smiles_list) < len(sc0) + len(poisoned),
        "clean_mae": clean_eval["mae_eV"],
        "guarded_mae": guarded_eval["mae_eV"],
        "mae_inflation": guarded_eval["mae_eV"] - clean_eval["mae_eV"],
    }

    # Decision gate: primary budget = 20 (pre-registered list index 1).
    p20 = paired["budget_20"]
    gate_pass = bool(
        (
            (p20["topk_edge"]["wilcoxon_p_greater"] is not None and p20["topk_edge"]["wilcoxon_p_greater"] < 0.05 and p20["topk_edge"]["mean"] > 0)
            or (p20["regret_edge"]["wilcoxon_p_greater"] is not None and p20["regret_edge"]["wilcoxon_p_greater"] < 0.05 and p20["regret_edge"]["mean"] > 0)
        )
    )
    return {
        "dataset": "src/aurelius/data/lumo_calibration_xtb.json::homo_eV",
        "split_rule": "scaffold-disjoint, holdout_fraction=0.20, n_seed=20; seeds pre-registered 0..19",
        "steps": steps,
        "budgets": CLOSED_LOOP_BUDGETS,
        "production_feedback_controller_used": True,
        "per_seed": per_seed,
        "paired_by_budget": paired,
        "decision_gate_budget_20": {
            "pass": gate_pass,
            "criterion": "Wilcoxon paired p<0.05 on top-k enrichment or regret edge (suggester > random) at budget 20",
        },
        "sabotage": sabotage,
        "poison_guard": poison,
    }


def main() -> int:
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    # Hash check fail-closed.
    import subprocess

    chk = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "benchmarks" / "frozen_protocol.py"), "--check"],
        capture_output=True, text=True,
    )
    if chk.returncode != 0:
        print(chk.stdout + chk.stderr, file=sys.stderr)
        raise SystemExit("frozen protocol check failed; refusing to run evidence")

    print("Running oracle evidence...")
    oracle = run_oracle_evidence(frozen)
    print("Running OOD evidence...")
    ood = run_ood_evidence(frozen)
    print("Running closed-loop evidence (20 pre-registered seeds)...")
    closed_loop = run_closed_loop_evidence(frozen)

    evidence = {
        "schema": "aurelius-empirical-evidence/v1",
        "model_id_required": MODEL_ID,
        "protocol_path": "audit/frozen_protocol.json",
        "protocol_sha256": frozen.get("protocol_sha256"),
        "frozen_protocol_check": chk.stdout.strip(),
        "primary_metrics": frozen["primary_metrics"],
        "pre_registered_gates": frozen["pre_registered_gates"],
        "oracle_evidence": oracle,
        "ood_evidence": ood,
        "closed_loop_evidence": closed_loop,
    }
    out = AUDIT_DIR / "empirical_evidence.json"
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("\nOracle summary:")
    for name, t in oracle["tasks"].items():
        m = t["holdout_metrics"]
        print(f"  {name}: MAE={m['mae']:.4f} rho={m['spearman']:+.3f} cov={t['conformal']['coverage']:.3f} ECE={t['conformal']['calibration_error_ece']:.3f}")
    print(f"OOD AUROC(new)={ood['ood_detection_auroc']:.3f} AUROC(legacy_sim)={ood['ood_detection_auroc_similarity_distance']:.3f} shrink={ood['damping']['ood_shrink_ratio_damped_over_raw']:.3f}")
    p20 = closed_loop["paired_by_budget"]["budget_20"]
    print(
        f"Closed-loop budget20: topk_edge={p20['topk_edge']['mean']:+.3f} "
        f"p={p20['topk_edge']['wilcoxon_p_greater']} regret_edge={p20['regret_edge']['mean']:+.3f} "
        f"p={p20['regret_edge']['wilcoxon_p_greater']} gate={closed_loop['decision_gate_budget_20']['pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
