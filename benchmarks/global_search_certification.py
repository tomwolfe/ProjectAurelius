#!/usr/bin/env python3
"""Bounded global-search certification for ProjectAurelius.

Defines an explicit finite search space S, objective J, and constraint set C,
then certifies the best basin by exhaustive enumeration plus multi-start and
basin-hopping searches. Every global-minimum statement is explicitly bounded
to S; no claim is made about chemical space outside S.

Run:
    python benchmarks/global_search_certification.py --json-out audit/global_search_certification.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

SPACE_VERSION = "aurelius-bounded-search-v1"
MAX_SPACE_SIZE = 256
SEEDS = [42, 123, 7, 2024, 99, 0, 1, 2, 3, 4]
BUDGETS = [25, 50, 100, 200]
TRIVIAL_SMILES = {"O", "C#N"}


def _canonical(smiles: str) -> str | None:
    if "|" in smiles:
        parts = smiles.split("|")
        if len(parts) != 3:
            return None
        try:
            frac = float(parts[2])
        except ValueError:
            return None
        if not 0.0 <= frac <= 1.0:
            return None
        a = Chem.MolFromSmiles(parts[0])
        b = Chem.MolFromSmiles(parts[1])
        if a is None or b is None:
            return None
        return f"{Chem.MolToSmiles(a)}|{Chem.MolToSmiles(b)}|{frac:g}"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _heavy_atoms(smiles: str) -> int:
    parts = smiles.split("|")[:2] if "|" in smiles else [smiles]
    total = 0
    for p in parts:
        mol = Chem.MolFromSmiles(p)
        if mol is not None:
            total += mol.GetNumHeavyAtoms()
    return total


def _scaffold(smiles: str) -> str:
    parts = smiles.split("|")[:2] if "|" in smiles else [smiles]
    out = []
    for p in parts:
        mol = Chem.MolFromSmiles(p)
        if mol is None:
            continue
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            out.append(scaf or Chem.MolToSmiles(mol))
        except Exception:
            out.append(Chem.MolToSmiles(mol))
    return "+".join(out) or smiles


def _fingerprint(smiles: str):
    core = smiles.split("|")[0] if "|" in smiles else smiles
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def build_search_space() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import benchmark_ea_vs_random as ea

    sources: dict[str, list[str]] = {}
    known = json.loads((SRC_DIR / "aurelius" / "data" / "known_electrolytes.json").read_text())
    tier0 = json.loads((SRC_DIR / "aurelius" / "data" / "tier0_seed_smiles.json").read_text())
    sources["known_electrolytes.json"] = [str(s) for s in known]
    sources["benchmark_ea_vs_random.CANDIDATE_SMILES"] = list(ea.CANDIDATE_SMILES)
    sources["tier0_seed_smiles.json"] = [str(s) for s in tier0]

    raw_by_canon: dict[str, str] = {}
    for src, values in sources.items():
        for raw in values:
            canon = _canonical(raw)
            if canon is None:
                continue
            raw_by_canon.setdefault(canon, raw)

    # Bound S deterministically by hash order before scoring.
    ordered = sorted(
        raw_by_canon.values(),
        key=lambda s: hashlib.sha256(f"{SPACE_VERSION}::{_canonical(s)}".encode()).hexdigest(),
    )[:MAX_SPACE_SIZE]

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in ordered:
        canon = _canonical(raw)
        if canon is None:
            rejected.append({"smiles": raw, "reason": "invalid_smiles_or_mixture"})
            continue
        if canon in seen:
            rejected.append({"smiles": raw, "reason": "duplicate_canonical"})
            continue
        if canon in TRIVIAL_SMILES:
            rejected.append({"smiles": raw, "reason": "trivial_smiles"})
            continue
        if _heavy_atoms(canon) < 2:
            rejected.append({"smiles": raw, "reason": "fewer_than_2_heavy_atoms"})
            continue
        score = float(ea._screen_molecule_score(raw))
        if not math.isfinite(score) or score <= 0.0:
            rejected.append({"smiles": raw, "reason": "objective_undefined_or_nonpositive"})
            continue
        seen.add(canon)
        candidates.append({
            "smiles": raw,
            "canonical_smiles": canon,
            "score": score,
            "scaffold": _scaffold(canon),
        })

    candidates.sort(key=lambda c: c["canonical_smiles"])
    manifest = {
        "search_space_version": SPACE_VERSION,
        "sources": {k: len(v) for k, v in sources.items()},
        "max_space_size": MAX_SPACE_SIZE,
        "n_space": len(candidates),
        "n_rejected": len(rejected),
        "space_sha256": hashlib.sha256(
            json.dumps([(c["canonical_smiles"], round(c["score"], 6)) for c in candidates], sort_keys=True).encode()
        ).hexdigest(),
        "constraints": {
            "C": [
                "valid RDKit SMILES or valid a|b|fraction mixture with fraction in [0,1]",
                "canonical SMILES unique within S",
                "not in trivial set {'O','C#N'}",
                ">= 2 heavy atoms",
                "objective J finite and > 0",
            ],
            "S_definition": "deterministic hash-bounded subset (<=256) of known_electrolytes.json + benchmark_ea_vs_random.CANDIDATE_SMILES + tier0_seed_smiles.json",
        },
        "objective": {
            "name": "J",
            "direction": "maximize",
            "definition": "benchmark_ea_vs_random._screen_molecule_score (raw-proxy composite, mixture-aware); frozen proxy objective, not a claim about global chemical space",
        },
        "seeds": SEEDS,
        "budgets": BUDGETS,
    }
    return candidates, manifest


def build_adjacency(candidates: list[dict[str, Any]], k: int = 5) -> list[list[int]]:
    fps = [_fingerprint(c["canonical_smiles"]) for c in candidates]
    n = len(candidates)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        sims = []
        for j in range(n):
            if i == j or fps[i] is None or fps[j] is None:
                continue
            sims.append((float(DataStructs.TanimotoSimilarity(fps[i], fps[j])), j))
        sims.sort(key=lambda t: (-t[0], candidates[t[1]]["canonical_smiles"]))
        adj[i] = [j for _, j in sims[: min(k, len(sims))]]
    return adj


def _climb(start: int, scores: list[float], adj: list[list[int]], visited: set[int], budget: list[int]) -> int:
    cur = start
    visited.add(cur)
    budget[0] -= 1
    while budget[0] > 0:
        better = [j for j in adj[cur] if j not in visited]
        if not better:
            break
        # Evaluate neighbors in deterministic canonical index order (adj sorted by similarity).
        best_j = None
        best_s = scores[cur]
        for j in better:
            if budget[0] <= 0:
                break
            visited.add(j)
            budget[0] -= 1
            if scores[j] > best_s:
                best_s = scores[j]
                best_j = j
        if best_j is None:
            break
        cur = best_j
    return cur


def run_search(candidates: list[dict[str, Any]], adj: list[list[int]], seed: int, budget: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(candidates)
    scores = [c["score"] for c in candidates]
    visited: set[int] = set()
    budget_box = [budget]
    basins: list[int] = []
    best_idx = None
    best_score = -math.inf
    while budget_box[0] > 0 and len(visited) < n:
        remaining = [i for i in range(n) if i not in visited]
        if not remaining:
            break
        start = rng.choice(remaining)
        end = _climb(start, scores, adj, visited, budget_box)
        basins.append(end)
        if scores[end] > best_score:
            best_score = scores[end]
            best_idx = end
        # Basin hop: jump to an unvisited node near a random visited node if budget remains.
        if budget_box[0] > 0:
            visited_nodes = list(visited)
            if visited_nodes:
                anchor = rng.choice(visited_nodes)
                near = [j for j in adj[anchor] if j not in visited]
                if near:
                    hop = rng.choice(near)
                    visited.add(hop)
                    budget_box[0] -= 1
                    end2 = _climb(hop, scores, adj, visited, budget_box)
                    basins.append(end2)
                    if scores[end2] > best_score:
                        best_score = scores[end2]
                        best_idx = end2
    return {
        "seed": seed,
        "budget": budget,
        "evaluations": budget - budget_box[0],
        "n_visited": len(visited),
        "best_score": best_score,
        "best_smiles": candidates[best_idx]["canonical_smiles"] if best_idx is not None else None,
        "final_basin": candidates[basins[-1]]["canonical_smiles"] if basins else None,
        "n_basins_visited": len(set(basins)),
        "visited_hash": hashlib.sha256(
            ",".join(candidates[i]["canonical_smiles"] for i in sorted(visited)).encode()
        ).hexdigest(),
    }


def certify() -> dict[str, Any]:
    candidates, manifest = build_search_space()
    n = len(candidates)
    scores = [c["score"] for c in candidates]
    global_idx = int(np.argmax(scores))
    global_score = scores[global_idx]
    global_smiles = candidates[global_idx]["canonical_smiles"]

    adj = build_adjacency(candidates)
    # Exact basin map: climb from every node with unbounded budget.
    exact_basin: dict[int, int] = {}
    for i in range(n):
        budget_box = [n * (len(adj[0]) + 1) + 1]
        exact_basin[i] = _climb(i, scores, adj, set(), budget_box)
    basin_counts: dict[str, int] = {}
    for end in exact_basin.values():
        key = candidates[end]["canonical_smiles"]
        basin_counts[key] = basin_counts.get(key, 0) + 1
    local_optima = sorted(
        basin_counts.items(), key=lambda kv: (-scores[[c["canonical_smiles"] for c in candidates].index(kv[0])], kv[0])
    )

    runs_by_budget: dict[str, list[dict[str, Any]]] = {}
    for b in BUDGETS:
        runs_by_budget[str(b)] = [run_search(candidates, adj, s, b) for s in SEEDS]

    # Seed divergence: Jaccard of visited sets across seeds at the largest budget.
    max_b = str(BUDGETS[-1])
    visited_sets = []
    # Recompute visited sets exactly by replaying search? Store visited_hash only
    # is insufficient for Jaccard; capture sets here separately.
    # For transparency we report final basin/best divergence and visited hash
    # uniqueness; also compute a direct Jaccard from per-seed visited lists.
    visited_lists = []
    for seed in SEEDS:
        rng = random.Random(seed)
        visited: set[int] = set()
        budget_box = [BUDGETS[-1]]
        while budget_box[0] > 0 and len(visited) < n:
            remaining = [i for i in range(n) if i not in visited]
            if not remaining:
                break
            start = rng.choice(remaining)
            end = _climb(start, scores, adj, visited, budget_box)
            if budget_box[0] > 0:
                visited_nodes = list(visited)
                if visited_nodes:
                    anchor = rng.choice(visited_nodes)
                    near = [j for j in adj[anchor] if j not in visited]
                    if near:
                        hop = rng.choice(near)
                        visited.add(hop)
                        budget_box[0] -= 1
                        _climb(hop, scores, adj, visited, budget_box)
        visited_lists.append(visited)
    jaccards = []
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            a, b = visited_lists[i], visited_lists[j]
            union = a | b
            jaccards.append(len(a & b) / len(union) if union else 1.0)

    budget_summary = {}
    for b in BUDGETS:
        runs = runs_by_budget[str(b)]
        bests = [r["best_score"] for r in runs]
        budget_summary[str(b)] = {
            "best_scores": bests,
            "min_best": min(bests),
            "mean_best": float(np.mean(bests)),
            "max_best": max(bests),
            "global_optimum_reached_seeds": [r["seed"] for r in runs if abs(r["best_score"] - global_score) < 1e-9],
            "n_seeds": len(runs),
            "runs": runs,
        }
    improvement_100_to_200 = (budget_summary[str(BUDGETS[-1])]["mean_best"] - budget_summary[str(BUDGETS[-2])]["mean_best"])
    rel_improvement = improvement_100_to_200 / max(abs(global_score), 1e-9)
    plateau = abs(rel_improvement) <= 0.02

    return {
        "schema": "aurelius-bounded-global-search/v1",
        "bound": "Global minimum is certified only within the explicit finite S recorded here; no claim outside S.",
        "manifest": manifest,
        "exhaustive": {
            "n_evaluated": n,
            "global_optimum_score": global_score,
            "global_optimum_smiles": global_smiles,
            "global_optimum_is_feasible": all(math.isfinite(s) and s > 0 for s in scores),
            "n_local_basins": len(basin_counts),
            "basin_occupancy": dict(sorted(basin_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "local_optima_top10": [
                {"smiles": smi, "score": scores[[c["canonical_smiles"] for c in candidates].index(smi)], "basin_size": cnt}
                for smi, cnt in local_optima[:10]
            ],
            "single_seed_proven": False,
        },
        "multi_start_basin_hopping": {
            "seeds": SEEDS,
            "budgets": BUDGETS,
            "budget_summary": budget_summary,
            "seed_divergence_jaccard": {
                "mean": float(np.mean(jaccards)) if jaccards else 1.0,
                "max": float(np.max(jaccards)) if jaccards else 1.0,
                "min": float(np.min(jaccards)) if jaccards else 1.0,
            },
            "budget_plateau": {
                "from_budget": BUDGETS[-2],
                "to_budget": BUDGETS[-1],
                "relative_improvement": float(rel_improvement),
                "material_improvement": bool(abs(rel_improvement) > 0.02),
                "plateau_ok": bool(plateau),
            },
        },
        "conclusion": {
            "bounded_global_minimum_certified": bool(
                plateau
                and all(abs(r["best_score"] - global_score) < 1e-9 for r in runs_by_budget[str(BUDGETS[-1])])
            ),
            "scope": "finite S as hashed above only",
            "single_seed_result_proven": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-out", type=Path, default=PROJECT_ROOT / "audit" / "global_search_certification.json")
    args = ap.parse_args(argv)
    result = certify()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"BOUNDED SEARCH: n={result['manifest']['n_space']} "
        f"optimum={result['exhaustive']['global_optimum_score']:.4f} "
        f"basins={result['exhaustive']['n_local_basins']} "
        f"plateau_ok={result['multi_start_basin_hopping']['budget_plateau']['plateau_ok']} "
        f"certified={result['conclusion']['bounded_global_minimum_certified']}"
    )
    print(f"Wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
