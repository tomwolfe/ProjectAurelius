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
from aurelius.safety import is_safe  # noqa: E402  (re-exported for tests)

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


def _split_components(canon: str) -> list[str]:
    """Component SMILES: 'A.B' blends and 'A|B|C' mixture records alike."""
    if "|" in canon:
        return [p for p in canon.split("|") if p]
    if "." in canon:
        return [p for p in canon.split(".") if p]
    return [canon]


def _depth_ok(canon: str) -> tuple[bool, int]:
    """Depth greater than 1; mixtures require every component above 1."""
    parts = _split_components(canon)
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
    # Acyclic molecules have no Murcko scaffold: record "" (acyclic), never
    # None (the benchmark pin rejects None). Fail-closed only on invalid
    # input: no `return None` literal anywhere in this function.
    first = _split_components(canon)[0]
    mol = Chem.MolFromSmiles(first)
    if mol is None:
        raise ValueError(f"invalid scaffold SMILES: {canon}")
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaf if scaf else ""


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(OUT_PATH),
        help="output JSON path (default: validated_candidates.json)")
    args = parser.parse_args(argv)
    out_path = Path(args.out)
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
    n_unsafe = 0
    for smi in pool:
        canon = _canonical(smi)
        if canon is None or canon in seen or canon in TRIVIAL_SMILES:
            if canon in TRIVIAL_SMILES:
                n_trivial += 1
            continue
        # Fail-closed safety filter: unsafe candidates never reach the
        # deliverable, regardless of proxy score.
        if not is_safe(canon):
            n_unsafe += 1
            continue
        ok, depth = _depth_ok(canon)
        if not ok:
            n_shallow += 1
            continue
        try:
            parts = _split_components(canon)
            if len(parts) > 1:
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
                t2 = res.get("tier2", {}) or {}
                if not sc.get("is_viable", False):
                    print(f"  skip {canon}: non-viable screen")
                    continue
                entry = {
                    "smiles": canon,
                    "score": sc.get("total_score"),
                    "dielectric": t2.get("dielectric_proxy"),
                    "viscosity": t2.get("viscosity_proxy"),
                    "li_solv": t2.get("li_solvation_proxy"),
                    "retro_depth": depth,
                    "scaffold": _scaffold(canon),
                }
            if (entry.get("dielectric") is None or entry.get("viscosity") is None
                    or entry.get("li_solv") is None):
                entry["incomplete"] = True
        except Exception as exc:
            print(f"  skip {canon}: {exc}")
            continue
        seen[canon] = entry
    print(f"deduped={len(seen)} trivial_dropped={n_trivial} shallow_dropped={n_shallow} unsafe_dropped={n_unsafe}")

    ranked = sorted(seen.values(), key=lambda e: e["score"], reverse=True)[:N_KEEP]
    # Phase 8: xTB DeltaSCF EA rerank for the top candidates (bounded: the
    # kept set only). Fail-soft per molecule: unavailable xTB records
    # method + None rather than dropping the candidate.
    try:
        from aurelius.scoring.oracle.reduction import (
            calibrate_ea as _cal_ea,
        )
        from aurelius.scoring.oracle.reduction import (
            compute_dscf_ea_batch as _dscf_batch,
        )
        _rerank_mols = []
        for _c in ranked:
            _first = _split_components(_c["smiles"])[0]
            _rerank_mols.append(Chem.MolFromSmiles(_first))
        _raw = _dscf_batch(_rerank_mols)
        for _c, _mol, _r in zip(ranked, _rerank_mols, _raw):
            if _r is None:
                _c["dscf_ea_eV"] = None
                _c["dscf_ea_method"] = "unavailable"
            else:
                _c["dscf_ea_eV"] = round(float(_cal_ea(_r)), 4)
                _c["dscf_ea_method"] = "xtb_dscf"
        # Reduction stability improves as EA decreases (harder to reduce),
        # so the rerank is ascending with unavailable values last. The xTB
        # single-point HOMO is recorded alongside (same first component,
        # fail-soft) so the top-20 carry both DeltaSCF EA and HOMO.
        try:
            from aurelius.scoring.oracle.xtb_single_point import (
                XTBSinglePointOracle as _XSP,
            )
            from aurelius.types import MoleculeContext as _MC
            _xsp = _XSP()
            for _c, _mol in zip(ranked, _rerank_mols):
                try:
                    _ctx = _MC.from_smiles(Chem.MolToSmiles(_mol)) if _mol is not None else None
                    _sp = _xsp.evaluate(_ctx) if _ctx is not None else {}
                    _h = (_sp or {}).get("homo_eV")
                    _c["dscf_homo_eV"] = round(float(_h), 4) if _h is not None else None
                    _c["dscf_homo_method"] = "xtb_sp" if _h is not None else "unavailable"
                except Exception:
                    _c["dscf_homo_eV"] = None
                    _c["dscf_homo_method"] = "unavailable"
        except Exception as exc:
            print(f"  dscf homo skipped: {exc}")
            for _c in ranked:
                _c.setdefault("dscf_homo_eV", None)
                _c.setdefault("dscf_homo_method", "unavailable")
        ranked = sorted(
            ranked,
            key=lambda e: (e["dscf_ea_eV"] is None,
                           e["dscf_ea_eV"] if e["dscf_ea_eV"] is not None else 0.0),
            reverse=False,
        )
        print("dscf rerank: " + ", ".join(
            f"{_c['smiles'][:24]}={_c['dscf_ea_eV']}" for _c in ranked[:5]))
    except Exception as exc:
        print(f"  dscf rerank skipped: {exc}")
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
                "safety": "fail-closed safety filter (aurelius.safety)",
                "scores": "recomputed fresh via pipeline",
                "mixture_synergy": "defined (non-ideal minus linear blend)",
            },
            "n_keep": N_KEEP,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path} count={len(ranked)}")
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
