#!/usr/bin/env python3
"""Fail-closed verification of the committed global-minimum evidence package."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
MODEL = "opencode-go/deepseek-v4.1-flash"


def main() -> int:
    problems: list[str] = []
    ev_path = AUDIT / "GLOBAL_MINIMUM_EVIDENCE.json"
    md_path = AUDIT / "GLOBAL_MINIMUM_EVIDENCE.md"
    if not ev_path.exists():
        problems.append("missing audit/GLOBAL_MINIMUM_EVIDENCE.json")
    if not md_path.exists() or md_path.stat().st_size == 0:
        problems.append("missing/empty audit/GLOBAL_MINIMUM_EVIDENCE.md")
    if problems:
        print("GLOBAL MINIMUM EVIDENCE FAILED: " + "; ".join(problems), file=sys.stderr)
        return 1
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "frozen_protocol.py"), "--check"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        problems.append("frozen protocol check failed: " + (proc.stdout + proc.stderr).strip())
    ev = json.loads(ev_path.read_text())
    required = [
        "metadata", "frozen_protocol", "empirical_evidence",
        "global_search_certification", "contract_evidence",
        "oracle_gap_options", "tether_evidence", "cleanroom_evidence",
        "formal_provenance", "remaining_gaps_and_risks",
    ]
    for key in required:
        if key not in ev:
            problems.append(f"missing evidence section {key}")
    if ev.get("metadata", {}).get("model_id_required") != MODEL:
        problems.append("wrong required model in evidence metadata")
    frozen = ev.get("frozen_protocol", {})
    emp = ev.get("empirical_evidence", {})
    if emp.get("protocol_sha256") != frozen.get("protocol_sha256"):
        problems.append("empirical protocol_sha256 does not match frozen protocol")
    if not str(emp.get("frozen_protocol_check", "")).startswith("FROZEN PROTOCOL OK"):
        problems.append("empirical frozen_protocol_check not OK")
    tasks = emp.get("oracle_evidence", {}).get("tasks", {})
    if set(tasks) != {"ionization_lpm", "dielectric_kf", "lumo_xtb_tom", "homo_xtb_lpm"}:
        problems.append(f"unexpected primary oracle tasks: {sorted(tasks)}")
    for name, t in tasks.items():
        if t.get("leakage_overlap_holdout_train") != 0:
            problems.append(f"{name}: holdout/train leakage flag nonzero")
        conf = t.get("conformal", {})
        for k in ("coverage", "calibration_error_ece", "calibration_curve", "gate_pass"):
            if k not in conf:
                problems.append(f"{name}: missing conformal field {k}")
        for k in ("permutation_control", "scaffold_disjoint_control", "quarantine_sensitivity"):
            if k not in t:
                problems.append(f"{name}: missing control {k}")
    ood = emp.get("ood_evidence", {})
    if "ood_detection_auroc_similarity_distance" not in ood or "damping" not in ood:
        problems.append("OOD evidence incomplete")
    if not ood.get("gate_interpretation", {}).get("ood_detection_gate"):
        problems.append("OOD pre-registered detection gate did not pass")
    if ood.get("ood_detection_method", {}).get("not_1_minus_max_tanimoto_alone") is not True:
        problems.append("OOD detection method is missing or is 1-max Tanimoto alone")
    if "ood_detection_auroc_ci95" not in ood or "ood_detection_permutation_p" not in ood:
        problems.append("OOD detection CIs/controls missing")
    if "ood_shrink_ratio_ci95" not in ood.get("damping", {}):
        problems.append("OOD damping shrink CI missing")
    if "mae_damped_minus_raw_ci95" not in ood.get("in_domain_holdout_error", {}):
        problems.append("OOD error non-degradation CI missing")
    go = ev.get("oracle_gap_options", {})
    if not go.get("decision", {}).get("claim_narrowed"):
        problems.append("HOMO/LUMO gap decision did not record narrowed claim")
    for task_name in ("homo_xtb_lpm", "lumo_xtb_tom"):
        if task_name not in go.get("tasks", {}):
            problems.append(f"oracle gap options missing task {task_name}")
        else:
            for split_name in ("locked", "scaffold_disjoint"):
                if split_name not in go["tasks"][task_name].get("splits", {}):
                    problems.append(f"oracle gap options missing {task_name}/{split_name}")
    cl = emp.get("closed_loop_evidence", {})
    seeds = [r.get("seed") for r in cl.get("per_seed", [])]
    if seeds != list(range(20)):
        problems.append(f"closed-loop pre-registered seeds mismatch: {seeds}")
    if cl.get("production_feedback_controller_used") is not True:
        problems.append("production FeedbackController path not recorded")
    if not cl.get("decision_gate_budget_20", {}).get("pass"):
        problems.append("closed-loop decision gate did not pass")
    for b in ("budget_10", "budget_20", "budget_40"):
        if b not in cl.get("paired_by_budget", {}):
            problems.append(f"missing closed-loop paired summary {b}")
    if "sabotage" not in cl or "poison_guard" not in cl:
        problems.append("sabotage/poison evidence missing")

    search = ev.get("global_search_certification", {})
    if not search.get("multi_start_basin_hopping", {}).get("budget_plateau", {}).get("plateau_ok"):
        problems.append("global search budget plateau not ok")
    if not search.get("conclusion", {}).get("bounded_global_minimum_certified"):
        problems.append("bounded global minimum not certified")
    if search.get("conclusion", {}).get("single_seed_result_proven") is not False:
        problems.append("single-seed handling not explicit")

    ce = ev.get("contract_evidence", {})
    exp = ce.get("export_gate", {}).get("report") or {}
    if not exp.get("ok") or exp.get("violations"):
        problems.append("export gate evidence not ok")
    if len(exp.get("declarations", [])) != 38:
        problems.append(f"expected 38 Lean theorems, got {len(exp.get('declarations', []))}")
    br = ce.get("runtime_bridge", {}).get("report") or {}
    br_contracts = {k: v for k, v in br.get("contracts", {}).items() if k != "lean_exact_probe"}
    if not br.get("ok") or len(br_contracts) != 15:
        problems.append("runtime bridge evidence not 15/15 ok")
    mut = ce.get("mutation_suite", {}).get("report") or {}
    if not mut.get("ok") or mut.get("killed") != 15 or mut.get("total") != 15:
        problems.append("mutation suite evidence not 15/15 killed")
    if ce.get("qed_tests", {}).get("exit_code") != 0:
        problems.append("QED axiom audit tests evidence not green")
    if ce.get("qed_suite", {}).get("exit_code") != 0:
        problems.append("QED run_tests evidence not green")

    te = ev.get("tether_evidence", {})
    sessions = te.get("sessions", [])
    if not sessions:
        problems.append("no Tether mission evidence sessions recorded")
    for s in sessions:
        if s.get("model") != MODEL or s.get("required_model") != MODEL:
            problems.append(f"Tether session {s.get('session_id')} model pin not recorded as {MODEL}")
        if s.get("status") not in ("completed", "success"):
            problems.append(f"Tether session {s.get('session_id')} status {s.get('status')}")

    cr = ev.get("cleanroom_evidence") or {}
    if not cr:
        problems.append("no clean-room evidence recorded")
    else:
        if cr.get("ok") is not True:
            problems.append("clean-room evidence not ok")
        for cmd in cr.get("commands", []):
            if cmd.get("exit_code") != 0:
                problems.append(f"clean-room command failed: {cmd.get('command')} exit={cmd.get('exit_code')}")

    if not ev.get("remaining_gaps_and_risks"):
        problems.append("remaining gaps/risks section empty")
    if problems:
        print("GLOBAL MINIMUM EVIDENCE FAILED: " + "; ".join(problems), file=sys.stderr)
        return 1
    print(
        "GLOBAL MINIMUM EVIDENCE OK: frozen protocol hashes match; 4 locked-holdout tasks; "
        "20 pre-registered closed-loop seeds; 38 Lean theorems; 15/15 runtime contracts and mutants; "
        "bounded search plateau certified; Tether model pin and clean-room recorded."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
