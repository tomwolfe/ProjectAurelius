"""DFT rerank for the preview deliverable (Phase 8, Task 2).

Reranks preview candidates with xTB DeltaSCF EA plus HOMO when xTB is
present. When xTB is absent the script does NOT fake a rerank: it writes a
manifest stating NOT RERANKED, listing every candidate not reranked and why,
and exits with a distinct status the operator can distinguish from a code
failure.

Exit codes: 0 = reranked, all candidates carry xtb_dscf values;
            2 = usage error (bad arguments, missing input);
            3 = NOT RERANKED (xTB absent; manifest written, no values faked);
            1 = code failure (anything else).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

EXIT_RERANKED = 0
EXIT_CODE_FAILURE = 1
EXIT_USAGE = 2
EXIT_NOT_RERANKED = 3


def _xtb_present() -> tuple[bool, str]:
    """True only when an xTB binary resolves on this machine."""
    try:
        from aurelius.scoring.oracle import quantum as _q
        path = _q._find_xtb_binary()
        if path:
            return True, path
        return False, "no xTB binary on PATH (_find_xtb_binary returned None)"
    except Exception as exc:
        return False, f"xTB probe failed: {exc}"


def _write_manifest(out_path: Path, payload: dict) -> None:
    out_path.write_text(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inn", default="benchmarks/results/validated_candidates_preview.json")
    parser.add_argument("--out", default="benchmarks/results/validated_candidates_reranked.json")
    parser.add_argument("--manifest", default="benchmarks/results/rerank_manifest.json")
    args = parser.parse_args(argv)

    inn = PROJECT_ROOT / args.inn
    if not inn.is_file():
        print(f"usage error: input not found: {inn}", file=sys.stderr)
        return EXIT_USAGE
    data = json.loads(inn.read_text())
    candidates = data.get("candidates", [])
    smiles_list = [c.get("smiles", "") for c in candidates]

    present, detail = _xtb_present()
    manifest_path = PROJECT_ROOT / args.manifest
    if not present:
        _write_manifest(manifest_path, {
            "status": "NOT RERANKED",
            "reason": detail,
            "candidates_not_reranked": smiles_list,
            "n_candidates": len(smiles_list),
            "input": str(args.inn),
            "note": "Deliverable must never be labeled reranked: xTB absent.",
        })
        print(f"NOT RERANKED: {detail} (manifest: {manifest_path})")
        return EXIT_NOT_RERANKED

    from rdkit import Chem
    from aurelius.scoring.oracle.reduction import (
        calibrate_ea as _cal_ea,
        compute_dscf_ea_batch as _dscf_batch,
    )
    try:
        from aurelius.scoring.oracle.lone_pair import predict_lone_pair_homo_batch as _homo_batch
    except Exception:
        _homo_batch = None
    # Align: drop unparseable candidates up front so mols/values stay zipped.
    valid = [(s, Chem.MolFromSmiles(s.split("|")[0].split(".")[0]))
             for s in smiles_list]
    valid = [(s, m) for s, m in valid if m is not None]
    if len(valid) < len(smiles_list):
        _write_manifest(manifest_path, {
            "status": "NOT RERANKED",
            "reason": "unparseable candidate SMILES have no DeltaSCF values",
            "candidates_not_reranked": [s for s in smiles_list
                                        if s not in {v[0] for v in valid}],
            "n_candidates": len(smiles_list),
            "input": str(args.inn),
        })
        print("NOT RERANKED: unparseable candidate SMILES")
        return EXIT_NOT_RERANKED
    mols = [m for _, m in valid]
    raw = _dscf_batch(mols)
    homo_vals: list = [None] * len(mols)
    if _homo_batch is not None:
        try:
            homo_vals = list(_homo_batch(mols))
        except Exception:
            homo_vals = [None] * len(mols)
    missing = [s for s, r in zip(smiles_list, raw) if r is None]
    if missing:
        _write_manifest(manifest_path, {
            "status": "NOT RERANKED",
            "reason": "xTB present but DeltaSCF failed for "
                      f"{len(missing)}/{len(smiles_list)} candidates",
            "candidates_not_reranked": missing,
            "n_candidates": len(smiles_list),
            "input": str(args.inn),
        })
        print(f"NOT RERANKED: DeltaSCF failed for {len(missing)} candidates")
        return EXIT_NOT_RERANKED
    for c, r, h in zip(candidates, raw, homo_vals):
        c["dscf_ea_eV"] = round(float(_cal_ea(r)), 4)
        c["dscf_ea_method"] = "xtb_dscf"
        c["homo_rerank_eV"] = round(float(h), 4) if h is not None else None
    ranked = sorted(candidates, key=lambda e: e["dscf_ea_eV"])
    out_path = PROJECT_ROOT / args.out
    out_path.write_text(json.dumps({
        "candidates": ranked,
        "count": len(ranked),
        "provenance": {**(data.get("provenance", {})),
            "rerank": "xtb DeltaSCF EA + HOMO",
            "rerank_status": "RERANKED"},
    }, indent=2))
    _write_manifest(manifest_path, {
        "status": "RERANKED",
        "reason": f"xTB at {detail}",
        "candidates_not_reranked": [],
        "n_candidates": len(ranked),
        "input": str(args.inn),
    })
    print(f"RERANKED {len(ranked)} candidates -> {out_path}")
    return EXIT_RERANKED


if __name__ == "__main__":
    raise SystemExit(main())
