"""Ablation: acquisition arms vs random vs random_top_k on scaffold-disjoint holdout.

Phase 5 evidence. Arms differ ONLY in suggest_experiments weights; the
splits, budget, refits, and verdict statistics mirror
benchmark_closed_loop._acquisition_comparison. New file justified: the
mandated EI-vs-uncertainty-vs-diversity-vs-random_top_k ablation has no
existing runner.
"""
import random
import sys

sys.path.insert(0, ".")

import numpy as np
from rdkit import Chem
from scipy.stats import ttest_1samp

import benchmarks.benchmark_closed_loop as CL

ARMS = {
    "default": None,  # DEFAULT_WEIGHTS (expected_impact 0.85 + novelty 0.15)
    "impact_only": {
        "uncertainty": 0.0, "expected_impact": 1.0, "novelty": 0.0,
        "doa_proximity": 0.0, "bias": 0.0, "bald": 0.0,
        "pareto_ucb": 0.0, "batch_ei": 0.0, "expected_improvement": 0.0,
    },
    "uncertainty": {
        "uncertainty": 0.85, "expected_impact": 0.0, "novelty": 0.15,
        "doa_proximity": 0.0, "bias": 0.0, "bald": 0.0,
        "pareto_ucb": 0.0, "batch_ei": 0.0, "expected_improvement": 0.0,
    },
    "diversity": {
        "uncertainty": 0.0, "expected_impact": 0.0, "novelty": 1.0,
        "doa_proximity": 0.0, "bias": 0.0, "bald": 0.0,
        "pareto_ucb": 0.0, "batch_ei": 0.0, "expected_improvement": 0.0,
    },
    "impact_novelty_half": {
        "uncertainty": 0.0, "expected_impact": 0.5, "novelty": 0.5,
        "doa_proximity": 0.0, "bias": 0.0, "bald": 0.0,
        "pareto_ucb": 0.0, "batch_ei": 0.0, "expected_improvement": 0.0,
    },
    "unc_impact_half": {
        "uncertainty": 0.5, "expected_impact": 0.5, "novelty": 0.0,
        "doa_proximity": 0.0, "bias": 0.0, "bald": 0.0,
        "pareto_ucb": 0.0, "batch_ei": 0.0, "expected_improvement": 0.0,
    },
}

HYBRID_ARMS = ("rtk_pool_uncertainty", "rtk_pool_diverse")

BUDGET = 20


def acquire_arm(unmeasured, k, refit, weights):
    from aurelius.agent.experiment_suggester import suggest_experiments

    by_canonical = {
        Chem.MolToSmiles(Chem.MolFromSmiles(e["smiles"])): e for e in unmeasured
    }
    try:
        suggestions = suggest_experiments(
            [e["smiles"] for e in unmeasured],
            top_n=k,
            properties=["homo"],
            weights=weights,
            delta_correction=refit,
            expand_pool=False,
        )
        chosen = [by_canonical[s.smiles] for s in suggestions if s.smiles in by_canonical]
    except Exception as exc:
        print(f"  (arm unavailable: {exc})")
        chosen = []
    if len(chosen) < k:
        seen = {id(e) for e in chosen}
        chosen += [e for e in unmeasured if id(e) not in seen][: k - len(chosen)]
    return chosen[:k]


def main():
    entries = CL._load_calibration("orbital_calibration.json")
    seeds = tuple(range(10))
    per_arm = {name: [] for name in list(ARMS) + ["random", "random_top_k"] + list(HYBRID_ARMS)}
    for seed in seeds:
        holdout, seed_calib, unmeasured = CL._split_scaffold_disjoint(entries, seed)
        eff = max(1, min(BUDGET, len(unmeasured)))
        base = CL._evaluate(CL._fit(seed_calib), holdout)
        refit = CL._fit(seed_calib)
        for name, w in ARMS.items():
            picks = acquire_arm(unmeasured, eff, refit, w)
            m = CL._evaluate(CL._fit(seed_calib + picks), holdout)
            per_arm[name].append((m["mae_eV"] - base["mae_eV"],
                                  m["spearman_rho"] - base["spearman_rho"]))
        rnd = random.Random(seed).sample(unmeasured, eff)
        m = CL._evaluate(CL._fit(seed_calib + rnd), holdout)
        per_arm["random"].append((m["mae_eV"] - base["mae_eV"],
                                  m["spearman_rho"] - base["spearman_rho"]))
        pool = random.Random(seed + 7919).sample(unmeasured, min(2 * eff, len(unmeasured)))
        try:
            mols = [Chem.MolFromSmiles(e["smiles"]) for e in pool]
            hp, _ = refit.predict_corrected_batch(mols)
            order = sorted(range(len(pool)), key=lambda i: -hp[i])[:eff]
        except Exception:
            order = list(range(min(eff, len(pool))))
        m = CL._evaluate(CL._fit(seed_calib + [pool[i] for i in order]), holdout)
        per_arm["random_top_k"].append((m["mae_eV"] - base["mae_eV"],
                                        m["spearman_rho"] - base["spearman_rho"]))
        # Hybrids: same rtk pool (identical seed), smarter ranking within it.
        # rtk_pool_uncertainty: rank the 2x pool by GPR std (epistemic
        # uncertainty within the decision-relevant region) instead of by
        # point prediction. rtk_pool_diverse: greedy max-min Tanimoto
        # within the pool (coverage of the top region).
        try:
            _, _, std_h, _ = refit.predict_deltas_batch(mols, return_std=True)
            u_order = sorted(range(len(pool)), key=lambda i: -float(std_h[i]))[:eff]
        except Exception:
            u_order = list(order)
        m = CL._evaluate(CL._fit(seed_calib + [pool[i] for i in u_order]), holdout)
        per_arm["rtk_pool_uncertainty"].append((m["mae_eV"] - base["mae_eV"],
                                               m["spearman_rho"] - base["spearman_rho"]))
        try:
            from rdkit import DataStructs
            fps = [Chem.RDKFingerprint(Chem.MolFromSmiles(e["smiles"])) for e in pool]
            picked = [int(order[0])]
            while len(picked) < min(eff, len(pool)):
                best, best_d = None, -1.0
                for i in range(len(pool)):
                    if i in picked:
                        continue
                    d = min(1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in picked)
                    if d > best_d:
                        best, best_d = i, d
                picked.append(best)
            d_order = picked
        except Exception:
            d_order = list(order)
        m = CL._evaluate(CL._fit(seed_calib + [pool[i] for i in d_order]), holdout)
        per_arm["rtk_pool_diverse"].append((m["mae_eV"] - base["mae_eV"],
                                            m["spearman_rho"] - base["spearman_rho"]))
    print(f"{'arm':>14s} {'dMAE':>9s} {'drho':>8s} | vs random p(mae/rho) | vs rtk p(mae/rho)")
    for name, vals in per_arm.items():
        if name in ("random", "random_top_k"):
            dmae = float(np.mean([v[0] for v in vals]))
            drho = float(np.mean([v[1] for v in vals]))
            print(f"{name:>14s} {dmae:>+9.4f} {drho:>+8.4f}")
    for name in list(ARMS) + list(HYBRID_ARMS):
        vals = per_arm[name]
        e_r = np.array([a[0] - b[0] for a, b in zip(per_arm["random"], vals)])
        e_rk = np.array([a[0] - b[0] for a, b in zip(per_arm["random_top_k"], vals)])
        g_r = np.array([b[1] - a[1] for a, b in zip(per_arm["random"], vals)])
        g_rk = np.array([b[1] - a[1] for a, b in zip(per_arm["random_top_k"], vals)])
        p = lambda x: float(ttest_1samp(x, 0.0).pvalue)  # noqa: E731
        print(f"{name:>20s} {np.mean([v[0] for v in vals]):>+9.4f} "
              f"{np.mean([v[1] for v in vals]):>+8.4f} | "
              f"{p(e_r):.4f}/{p(g_r):.4f} | {p(e_rk):.4f}/{p(g_rk):.4f}")


if __name__ == "__main__":
    main()
