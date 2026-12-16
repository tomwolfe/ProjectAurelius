#!/usr/bin/env python3
"""Frozen benchmark and locked-holdout protocol for ProjectAurelius.

This module defines the pre-registered evidence base used by
``benchmarks/run_global_minimum_evidence.py``. It is deliberately
read-only with respect to source benchmark labels: quarantine and
confound exclusions are recorded in the protocol manifest, never applied
by rewriting label files.

Usage:
    python benchmarks/frozen_protocol.py --write   # write audit/frozen_protocol.json
    python benchmarks/frozen_protocol.py --check   # verify hashes of frozen inputs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

PROTOCOL_VERSION = "aurelius-frozen-protocol-v1"
MODEL_ID = "opencode-go/deepseek-v4.1-flash"
PROTOCOL_PATH = PROJECT_ROOT / "audit" / "frozen_protocol.json"
DATA_DIR = SRC_DIR / "aurelius" / "data"
BENCH_DATA_DIR = PROJECT_ROOT / "benchmarks" / "data"

LOCKED_HOLDOUT_FRACTION = 0.20
LOCKED_HOLDOUT_MIN_N = 10
CONFORMAL_CONFIDENCE = 0.90
CLOSED_LOOP_SPLIT_SEEDS = list(range(20))
CLOSED_LOOP_BUDGETS = [10, 20, 40]
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_RESAMPLES = 2000

PRIMARY_METRICS = [
    "held_out_mae",
    "held_out_spearman",
    "calibration_error_ece",
    "conformal_coverage",
    "top_k_enrichment",
    "regret",
    "discovery_yield",
]

PRE_REGISTERED_GATES = {
    "locked_holdout_integrity": "hashes match; zero train/calibration/pool overlap with locked holdout",
    "conformal_coverage_min": 0.80,
    "conformal_nominal": CONFORMAL_CONFIDENCE,
    "calibration_ece_max": 0.25,
    "oracle_permutation_p_max": 0.05,
    "improvement_margin_mae": 0.0,
    "closed_loop_paired_p_max": 0.05,
    "closed_loop_decision_metric": "top_k_enrichment or regret (paired over 20 frozen splits)",
    "global_search_budget_plateau_relative": 0.02,
}


def top_k_enrichment_fraction(overlap: float, k: float) -> float:
    """Bounded top-k enrichment: overlap in true top-k divided by k, clipped to [0, 1]."""
    if k <= 0:
        return 0.0
    return float(min(1.0, max(0.0, overlap / k)))


def normalized_regret(best_mean: float, chosen_mean: float, span: float) -> float:
    """Bounded normalised regret: max(0, (best - chosen) / span) for positive span."""
    if span <= 0:
        return 0.0
    return float(max(0.0, (best_mean - chosen_mean) / span))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def scaffold_key(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"invalid:{smiles}"
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if scaf:
            return scaf
    except Exception:
        pass
    return Chem.MolToSmiles(mol)


def _hash_rank(task: str, key: str) -> str:
    return hashlib.sha256(f"{PROTOCOL_VERSION}::{task}::{key}".encode()).hexdigest()


def load_task_entries(task: dict[str, Any]) -> list[dict[str, Any]]:
    path = PROJECT_ROOT / task["source_path"]
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries", data.get("solvents", [])) if isinstance(data, dict) else data
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in entries:
        canon = canonical_smiles(raw["smiles"])
        if canon is None or canon in seen:
            continue
        value = raw.get(task["target"])
        if value is None:
            continue
        seen.add(canon)
        out.append({**raw, "canonical_smiles": canon, "target_value": float(value)})
    return sorted(out, key=lambda e: e["canonical_smiles"])


def split_locked_holdout(
    entries: list[dict[str, Any]],
    task_name: str,
    fraction: float = LOCKED_HOLDOUT_FRACTION,
    scaffold_disjoint: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic provenance-hash split (no label peeking).

    ``scaffold_disjoint=True`` selects whole Murcko-scaffold groups by the
    hash of the scaffold key so no scaffold crosses the split.
    """
    n = len(entries)
    n_hold = max(LOCKED_HOLDOUT_MIN_N, int(fraction * n)) if n >= LOCKED_HOLDOUT_MIN_N else max(1, int(fraction * n))
    if scaffold_disjoint:
        groups: dict[str, list[dict[str, Any]]] = {}
        for e in entries:
            groups.setdefault(scaffold_key(e["canonical_smiles"]), []).append(e)
        ordered = sorted(groups.items(), key=lambda kv: _hash_rank(task_name + "::scaffold", kv[0]))
        hold: list[dict[str, Any]] = []
        train: list[dict[str, Any]] = []
        for _key, group in ordered:
            if len(hold) < n_hold:
                hold.extend(group)
            else:
                train.extend(group)
        return sorted(hold, key=lambda e: e["canonical_smiles"]), sorted(train, key=lambda e: e["canonical_smiles"])
    ordered_entries = sorted(entries, key=lambda e: _hash_rank(task_name, e["canonical_smiles"]))
    hold = ordered_entries[:n_hold]
    train = ordered_entries[n_hold:]
    return (
        sorted(hold, key=lambda e: e["canonical_smiles"]),
        sorted(train, key=lambda e: e["canonical_smiles"]),
    )


def split_hash(task_name: str, holdout: list[dict[str, Any]], train: list[dict[str, Any]], scaffold_disjoint: bool) -> str:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "task": task_name,
        "scaffold_disjoint": scaffold_disjoint,
        "holdout": [(e["canonical_smiles"], e["target_value"]) for e in holdout],
        "train": [(e["canonical_smiles"], e["target_value"]) for e in train],
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


TASKS: list[dict[str, Any]] = [
    {
        "name": "ionization_lpm",
        "source_path": "src/aurelius/data/experimental_ionization.json",
        "target": "ip_eV",
        "property": "ionization_energy_eV",
        "predictor": "lpm_ionization",
        "lower_is_better": False,
        "provenance": "NIST single-source ionization energies; audit_label_confound clean (caption_rho=0)",
        "baselines": ["raw_tom", "ecfp4_rf"],
    },
    {
        "name": "dielectric_kf",
        "source_path": "benchmarks/data/dielectric_verified.json",
        "target": "dielectric_constant",
        "property": "dielectric_constant",
        "predictor": "gc_dielectric_proxy",
        "lower_is_better": False,
        "provenance": "CRC 97th / Xu Chem Rev 104 verified set; structural integrity + formula checks",
        "baselines": ["ecfp4_rf"],
    },
    {
        "name": "lumo_xtb_tom",
        "source_path": "src/aurelius/data/lumo_calibration_xtb.json",
        "target": "lumo_eV",
        "property": "lumo_eV",
        "predictor": "tom_lumo",
        "lower_is_better": False,
        "provenance": "Single-method internally consistent xTB LUMO calibration set; audit_label_confound clean (caption_rho=0)",
        "baselines": ["ecfp4_rf"],
    },
    {
        "name": "homo_xtb_lpm",
        "source_path": "src/aurelius/data/lumo_calibration_xtb.json",
        "target": "homo_eV",
        "property": "homo_eV",
        "predictor": "lpm_homo",
        "lower_is_better": False,
        "provenance": "Single-method internally consistent xTB HOMO calibration set; audit_label_confound clean (caption_rho=0)",
        "baselines": ["raw_tom", "ecfp4_rf"],
    },
]

CONFOUNDED_EXCLUDED = [
    {"file": "src/aurelius/data/external_property_benchmark.json", "targets": ["homo_eV", "lumo_eV", "dielectric_constant", "viscosity_cP", "donor_number"]},
    {"file": "src/aurelius/data/orbital_calibration.json", "targets": ["homo_eV", "lumo_eV"]},
]


def quarantine_audit() -> dict[str, Any]:
    import audit_benchmark_integrity as integrity

    bench_path = DATA_DIR / "external_property_benchmark.json"
    entries = json.loads(bench_path.read_text(encoding="utf-8"))
    verified = integrity.load_verified()
    kept, failed = [], []
    for entry in entries:
        reasons = integrity.audit_entry(entry, verified)
        if reasons:
            failed.append({"name": entry.get("name"), "smiles": entry.get("smiles"), "reasons": reasons})
        else:
            kept.append(entry)
    archived = json.loads((BENCH_DATA_DIR / "quarantined_benchmark_entries.json").read_text(encoding="utf-8"))
    return {
        "benchmark_file": "src/aurelius/data/external_property_benchmark.json",
        "benchmark_sha256": sha256_file(bench_path),
        "total_entries": len(entries),
        "passing_entries": len(kept),
        "failed_integrity_now": failed,
        "archived_quarantine_count": len(archived),
        "archived_quarantine_sha256": sha256_file(BENCH_DATA_DIR / "quarantined_benchmark_entries.json"),
        "excluded_smiles": sorted({canonical_smiles(e["smiles"]) for e in failed + archived if canonical_smiles(e["smiles"])}),
    }


def confound_audit() -> dict[str, Any]:
    import audit_label_confound as confound

    rows = []
    for name, targets in confound.AUDIT_TARGETS.items():
        path = DATA_DIR / name
        if path.exists():
            rows.extend(confound.audit_file(str(path), targets))
    return {
        "citation_rho_limit": confound.CITATION_RHO_LIMIT,
        "between_source_limit": confound.BETWEEN_SOURCE_LIMIT,
        "rows": rows,
        "confounded": [f"{r['file']}::{r['target']}" for r in rows if r["confounded"]],
        "clean_controls": [f"{r['file']}::{r['target']}" for r in rows if not r["confounded"]],
    }


def build_protocol() -> dict[str, Any]:
    source_hashes: dict[str, str] = {}
    task_manifests: dict[str, Any] = {}
    for task in TASKS:
        path = PROJECT_ROOT / task["source_path"]
        source_hashes[task["source_path"]] = sha256_file(path)
        entries = load_task_entries(task)
        hold, train = split_locked_holdout(entries, task["name"], scaffold_disjoint=False)
        hold_s, train_s = split_locked_holdout(entries, task["name"], scaffold_disjoint=True)
        task_manifests[task["name"]] = {
            **task,
            "n_entries": len(entries),
            "n_locked_holdout": len(hold),
            "n_train_calibration": len(train),
            "locked_holdout_sha256": split_hash(task["name"], hold, train, False),
            "scaffold_disjoint_hash": split_hash(task["name"] + "::scaffold", hold_s, train_s, True),
            "n_scaffold_holdout": len(hold_s),
            "holdout_scaffolds": sorted({scaffold_key(e["canonical_smiles"]) for e in hold}),
            "scaffold_disjoint_holdout_scaffolds": sorted({scaffold_key(e["canonical_smiles"]) for e in hold_s}),
        }
    cl_path = DATA_DIR / "lumo_calibration_xtb.json"
    source_hashes["src/aurelius/data/experimental_ionization.json"] = sha256_file(DATA_DIR / "experimental_ionization.json")
    q = quarantine_audit()
    c = confound_audit()
    return {
        "schema": "aurelius-global-minimum-protocol/v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_for": "ProjectAurelius bounded global-minimum evidence package",
        "model_id_required": MODEL_ID,
        "source_file_hashes": source_hashes,
        "locked_holdout_fraction": LOCKED_HOLDOUT_FRACTION,
        "locked_holdout_rule": "SHA-256(PROTOCOL_VERSION::task::canonical_smiles) smallest n; labels never inspected",
        "split_rule_scaffold_disjoint": "Murcko scaffold groups ordered by SHA-256(PROTOCOL_VERSION::task::scaffold::scaffold_key); whole groups held out",
        "conformal_confidence": CONFORMAL_CONFIDENCE,
        "closed_loop_split_seeds": CLOSED_LOOP_SPLIT_SEEDS,
        "closed_loop_budgets": CLOSED_LOOP_BUDGETS,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES},
        "primary_metrics": PRIMARY_METRICS,
        "pre_registered_gates": PRE_REGISTERED_GATES,
        "tasks": task_manifests,
        "excluded_confounded_targets": CONFOUNDED_EXCLUDED,
        "quarantine_audit": q,
        "label_confound_audit": c,
        "closed_loop_dataset": {
            "source_path": "src/aurelius/data/lumo_calibration_xtb.json",
            "sha256": sha256_file(cl_path),
            "target": "homo_eV",
            "reason": "Clean single-source xTB target; avoids provenance-confounded orbital_calibration ranking",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write audit/frozen_protocol.json")
    ap.add_argument("--check", action="store_true", help="Verify frozen protocol and source hashes")
    args = ap.parse_args(argv)
    if args.write:
        protocol = build_protocol()
        protocol["protocol_sha256"] = sha256_bytes(
            json.dumps({k: v for k, v in protocol.items() if k != "protocol_sha256"}, sort_keys=True).encode()
        )
        PROTOCOL_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {PROTOCOL_PATH}")
        print(f"protocol_sha256={protocol['protocol_sha256']}")
        for name, t in protocol["tasks"].items():
            print(
                f"  {name}: n={t['n_entries']} holdout={t['n_locked_holdout']} "
                f"split={t['locked_holdout_sha256'][:16]}"
            )
        return 0
    if args.check:
        if not PROTOCOL_PATH.exists():
            print(f"MISSING {PROTOCOL_PATH}", file=sys.stderr)
            return 1
        frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        fresh = build_protocol()
        problems = []
        for path, digest in frozen["source_file_hashes"].items():
            actual = sha256_file(PROJECT_ROOT / path)
            if actual != digest:
                problems.append(f"source hash drift {path}: {actual} != {digest}")
        for name, task in frozen["tasks"].items():
            for key in ("locked_holdout_sha256", "scaffold_disjoint_hash", "n_entries", "n_locked_holdout"):
                if fresh["tasks"][name][key] != task[key]:
                    problems.append(f"split drift {name}.{key}")
        if problems:
            print("FROZEN PROTOCOL CHECK FAILED", file=sys.stderr)
            for p in problems:
                print("  " + p, file=sys.stderr)
            return 1
        print(f"FROZEN PROTOCOL OK protocol_sha256={frozen.get('protocol_sha256', '')}")
        return 0
    print(ap.format_help())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
