"""Pins for the frozen global-minimum protocol and new contract claims."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

import frozen_protocol as fp  # noqa: E402


def test_frozen_protocol_file_matches_sources():
    frozen = json.loads(fp.PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert frozen["protocol_version"] == fp.PROTOCOL_VERSION
    assert frozen["model_id_required"] == "opencode-go/deepseek-v4.1-flash"
    assert set(frozen["primary_metrics"]) == {
        "held_out_mae", "held_out_spearman", "calibration_error_ece",
        "conformal_coverage", "top_k_enrichment", "regret", "discovery_yield",
    }
    fresh = fp.build_protocol()
    for name, task in frozen["tasks"].items():
        assert fresh["tasks"][name]["locked_holdout_sha256"] == task["locked_holdout_sha256"]
        assert fresh["tasks"][name]["scaffold_disjoint_hash"] == task["scaffold_disjoint_hash"]
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "benchmarks" / "frozen_protocol.py"), "--check"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_locked_holdout_is_deterministic_and_disjoint():
    for name, task in json.loads(fp.PROTOCOL_PATH.read_text())["tasks"].items():
        entries = fp.load_task_entries(task)
        hold1, train1 = fp.split_locked_holdout(entries, name)
        hold2, train2 = fp.split_locked_holdout(entries, name)
        assert [e["canonical_smiles"] for e in hold1] == [e["canonical_smiles"] for e in hold2]
        assert [e["canonical_smiles"] for e in train1] == [e["canonical_smiles"] for e in train2]
        assert not ({e["canonical_smiles"] for e in hold1} & {e["canonical_smiles"] for e in train1})
        hold_s, train_s = fp.split_locked_holdout(entries, name, scaffold_disjoint=True)
        hold_scafs = {fp.scaffold_key(e["canonical_smiles"]) for e in hold_s}
        train_scafs = {fp.scaffold_key(e["canonical_smiles"]) for e in train_s}
        assert not (hold_scafs & train_scafs)


def test_new_decision_metric_runtime_functions_bounds_and_exactness():
    assert fp.top_k_enrichment_fraction(1, 2) == pytest.approx(0.5)
    assert fp.top_k_enrichment_fraction(0, 5) == 0.0
    assert fp.top_k_enrichment_fraction(10, 5) == 1.0
    assert fp.top_k_enrichment_fraction(-1, 5) == 0.0
    assert fp.normalized_regret(10, 4, 5) == pytest.approx(1.2)
    assert fp.normalized_regret(1, 2, 5) == 0.0
    assert fp.normalized_regret(10, 4, 5) >= 0.0
    assert fp.normalized_regret(10, 6, 5) <= fp.normalized_regret(10, 4, 5)


def test_contracts_cover_runtime_bridge_and_lean_export():
    contracts = json.loads((PROJECT_ROOT / "contracts" / "aurelius_contracts.json").read_text())["contracts"]
    ids = [c["id"] for c in contracts]
    assert {"scoreW", "tier1Pass", "topKEnrich", "regretBound"} <= set(ids)
    assert len(ids) == len(set(ids)) == 15
    # Import bridge module and compare declared P0 contracts.
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import check_aurelius_runtime_equivalence as bridge
    assert set(ids) == {name for name, _p, _f in bridge.CONTRACTS}
    lean = (PROJECT_ROOT.parent / "QED" / "AureliusExport.lean").read_text()
    assert "sorry" not in lean.lower()
    for theorem in ("scoring_mono_right", "tier1_complete", "tier1_reject_mw",
                    "topk_enrichment_bounds", "regret_bounds", "regret_mono_chosen",
                    "gaussian_peak", "sigmoid_complement", "scoring_grounding_mono",
                    "novelScore_untouched", "mixScore_noncomplementary_zero",
                    "wTotal_weights_sum_one", "eaSol_identity", "eaSolCal_identity"):
        assert theorem in lean


@pytest.mark.parametrize("mutant", ["scoreW", "topKEnrich", "regretBound"])
def test_new_contract_mutants_are_killed(mutant):
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_aurelius_runtime_equivalence.py"),
         "--mutant", mutant, "--skip-lean-probe"],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode != 0, f"mutant {mutant} survived: {proc.stdout[-1000:]}"


def test_evidence_artifacts_report_all_pre_registered_seeds_and_gates():
    ev_path = PROJECT_ROOT / "audit" / "empirical_evidence.json"
    if not ev_path.exists():
        pytest.skip("empirical evidence not generated in this checkout")
    ev = json.loads(ev_path.read_text())
    assert ev["model_id_required"] == "opencode-go/deepseek-v4.1-flash"
    assert ev["frozen_protocol_check"].startswith("FROZEN PROTOCOL OK")
    assert set(ev["oracle_evidence"]["tasks"]) == {
        "ionization_lpm", "dielectric_kf", "lumo_xtb_tom", "homo_xtb_lpm",
    }
    for task in ev["oracle_evidence"]["tasks"].values():
        assert "calibration_error_ece" in task["conformal"]
        assert "coverage" in task["conformal"]
        assert task["leakage_overlap_holdout_train"] == 0
        assert "permutation_control" in task
        assert "scaffold_disjoint_control" in task
        assert "quarantine_sensitivity" in task
    cl = ev["closed_loop_evidence"]
    assert cl["production_feedback_controller_used"] is True
    assert [r["seed"] for r in cl["per_seed"]] == list(range(20))
    for seed_row in cl["per_seed"]:
        for arm in ("suggester", "random"):
            assert len(seed_row["arms"][arm]["points"]) == 3
            for p in seed_row["arms"][arm]["points"]:
                assert {"top_k_enrichment", "regret", "discovery_yield"} <= set(p)
    assert "sabotage" in cl and "poison_guard" in cl
    assert "ood_detection_auroc_similarity_distance" in ev["ood_evidence"]
    assert "damping" in ev["ood_evidence"]
    assert ev["ood_evidence"]["ood_detection_method"]["not_1_minus_max_tanimoto_alone"] is True
    assert "ood_detection_auroc_ci95" in ev["ood_evidence"]
    assert "ood_detection_permutation_p" in ev["ood_evidence"]
    if (PROJECT_ROOT / "audit" / "oracle_gap_options.json").exists():
        go = json.loads((PROJECT_ROOT / "audit" / "oracle_gap_options.json").read_text())
        assert go["decision"]["claim_narrowed"] is True
        assert set(go["tasks"]) == {"homo_xtb_lpm", "lumo_xtb_tom"}
