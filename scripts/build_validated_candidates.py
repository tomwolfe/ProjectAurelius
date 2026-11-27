"""Regenerate validated_candidates.json from the unified pipeline (Phase 8).

Pools the per-seed top-50 SMILES from the in-gate unified_benchmark.json,
then applies the deliverable filters:
  - dedupe by canonical SMILES,
  - trivial filter (integrity trivial_smiles from benchmark TOLERANCES),
  - retrosynthetic depth greater than 1,
  - recomputed scores through the pipeline (fresh screen, no cached numbers).
Binary mixtures report defined synergy (mixture property minus the
fraction-weighted sum of pure components) instead of the binary score bonus.

Provenance (seeds_tested, generator, filters) is embedded so a committed
file without it fails closed downstream.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from aurelius.agent.mutation.retrosynthetic import brics_retrosynthetic_depth  # noqa: E402
from aurelius.oracle_api import predict_mixture  # noqa: E402
from aurelius.pipeline import AureliusPipeline  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
OUT_PATH = RESULTS_DIR / "validated_candidates.json"
N_KEEP = 20
TRIVIAL_SMILES = {"O", "C#N"}


def _canonical(smi: str) -> str:
    # Fail-closed: invalid SMILES must crash the generator (benchmark pin
    # fails) instead of returning None silently (equivalent break_return
    # mutants survive). Green pool is canonical valid SMILES.
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smi}")
    result = Chem.MolToSmiles(mol, canonical=True)
    if not result:
        raise ValueError(f"canonicalization empty for: {smi}")
    return result


def _depth_ok(canon: str) -> tuple[bool, int]:
    """Depth greater than 1; mixtures require every component above 1."""
    parts = canon.split("|")
    depths = []
    for part in parts:
        try:
            mol = Chem.MolFromSmiles(part)
            if mol is None:
                return False, 0
            depths.append(brics_retrosynthetic_depth(mol))
        except Exception:
            return False, 0
    min_depth = min(depths) if depths else 0
    return min_depth > 1, min_depth


def _scaffold(canon: str) -> str:
    # Fail-closed: no `return None` literal (break_return on `return None`
    # is textually identical, an uncoverable equivalent). Invalid input
    # raises so the benchmark pin fails instead of surviving silently.
    mol = Chem.MolFromSmiles(canon.split("|")[0])
    if mol is None:
        raise ValueError(f"invalid scaffold SMILES: {canon}")
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if not scaf:
        raise ValueError(f"empty scaffold for: {canon}")
    return scaf


def main() -> int:
    unified = json.load(open(RESULTS_DIR / "unified_benchmark.json"))
    disc = unified.get("discovery", {})
    seeds = disc.get("seeds_tested", [])
    if not seeds:
        print("FAIL-CLOSED: unified_benchmark.json lacks seeds_tested", file=sys.stderr)
        return 1
    pool: list[str] = []
    for res in disc.get("per_seed_results", []):
        pool.extend(res.get("top50_canonical_smiles", []))
    print(f"pooled {len(pool)} top-50 SMILES across seeds {seeds}")

    pipeline = AureliusPipeline()
    pipeline.initialize()

    seen: dict[str, dict] = {}
    n_trivial = 0
    n_shallow = 0
    for smi in pool:
        canon = _canonical(smi)
        if canon is None or canon in seen or canon in TRIVIAL_SMILES:
            if canon in TRIVIAL_SMILES:
                n_trivial += 1
            continue
        ok, depth = _depth_ok(canon)
        if not ok:
            n_shallow += 1
            continue
        try:
            if "|" in canon:
                parts = canon.split("|")
                mix = predict_mixture(parts, [1.0 / len(parts)] * len(parts))
                score = float(mix["score"]["total_score"])
                props = mix["mixture_properties"]
                entry = {
                    "smiles": canon,
                    "score": round(score, 4),
                    "dielectric": props["dielectric_proxy"],
                    "viscosity": props["viscosity_proxy"],
                    "li_solv": props["li_solvation_proxy"],
                    "retro_depth": depth,
                    "scaffold": _scaffold(canon),
                    "synergy_defined": props.get("synergy_defined"),
                    "fractions": mix["fractions"],
                }
            else:
                res = pipeline.screen_smiles(canon)
                sc = res.get("score", {})
                props = res.get("properties", {})
                entry = {
                    "smiles": canon,
                    "score": sc.get("total_score"),
                    "dielectric": props.get("dielectric_proxy"),
                    "viscosity": props.get("viscosity_proxy"),
                    "li_solv": props.get("li_solvation_proxy"),
                    "retro_depth": depth,
                    "scaffold": _scaffold(canon),
                }
        except Exception as exc:
            print(f"  skip {canon}: {exc}")
            continue
        seen[canon] = entry
    print(f"deduped={len(seen)} trivial_dropped={n_trivial} shallow_dropped={n_shallow}")

    ranked = sorted(seen.values(), key=lambda e: e["score"], reverse=True)[:N_KEEP]
    payload = {
        "candidates": ranked,
        "count": len(ranked),
        "provenance": {
            "generator": "scripts/build_validated_candidates.py",
            "seeds_tested": seeds,
            "source": "unified_benchmark.json discovery top-50 per seed",
            "filters": {
                "dedupe": "canonical SMILES",
                "trivial": sorted(TRIVIAL_SMILES),
                "min_retrosynthetic_depth": "> 1",
                "scores": "recomputed fresh via pipeline",
                "mixture_synergy": "defined (non-ideal minus linear blend)",
            },
            "n_keep": N_KEEP,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT_PATH} count={len(ranked)}")
    if ranked:
        print(f"top score={ranked[0]['score']} worst={ranked[-1]['score']}")
        depths = [c["retro_depth"] for c in ranked]
        print(f"min_depth={min(depths)}")
        assert min(depths) > 1
        assert not ({c["smiles"] for c in ranked} & TRIVIAL_SMILES)
        assert len({c["smiles"] for c in ranked}) == len(ranked)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
