#!/usr/bin/env python3
"""Collect formal/runtime contract evidence into audit/contract_evidence.json."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
AUDIT = ROOT / "audit"
QED = WORKSPACE / "QED"
MODEL = "opencode-go/deepseek-v4.1-flash"
REPOS = ["DRIFT", "Emergentia", "QED", "tether", "VeriTrial", "ProjectAurelius"]


def _run(cmd, cwd):
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    return {
        "command": " ".join(str(c) for c in cmd),
        "cwd": str(cwd),
        "exit_code": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def _shas():
    out = {}
    for name in REPOS:
        p = WORKSPACE / name
        proc = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True)
        out[name] = proc.stdout.strip() if proc.returncode == 0 else None
    return out


def main() -> int:
    AUDIT.mkdir(parents=True, exist_ok=True)
    bridge = ROOT / "scripts" / "check_aurelius_runtime_equivalence.py"

    export_out = AUDIT / "aurelius_export_axioms.json"
    export_cmd = [sys.executable, str(QED / "scripts" / "check_aurelius_export.py"),
                  "--json-out", str(export_out)]
    export_run = _run(export_cmd, QED)
    export_report = json.loads(export_out.read_text()) if export_out.exists() else None

    bench_out = AUDIT / "runtime_bridge.json"
    bridge_cmd = [sys.executable, str(bridge), "--json-out", str(bench_out)]
    bridge_run = _run(bridge_cmd, ROOT)
    bridge_report = json.loads(bench_out.read_text()) if bench_out.exists() else None

    mut_run = _run([sys.executable, str(bridge), "--mutation-suite"], ROOT)
    mut_report = None
    if "{" in mut_run["stdout_tail"]:
        try:
            mut_report = json.JSONDecoder().raw_decode(mut_run["stdout_tail"][mut_run["stdout_tail"].find("{"):])[0]
        except Exception:
            # stdout_tail may be truncated; rerun full capture parse
            proc = subprocess.run([sys.executable, str(bridge), "--mutation-suite"],
                                  cwd=str(ROOT), capture_output=True, text=True)
            mut_report = json.JSONDecoder().raw_decode(proc.stdout[proc.stdout.find("{"):])[0]
    (AUDIT / "mutation_evidence.json").write_text(json.dumps(mut_report, indent=2, sort_keys=True) + "\n")

    qed_tests = _run([sys.executable, "-m", "pytest", "test_axiom_audit.py", "-q", "--no-cov"], QED)
    qed_suite = _run([sys.executable, "run_tests.py"], QED)

    evidence = {
        "schema": "aurelius-contract-evidence/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id_required": MODEL,
        "repo_shas": _shas(),
        "export_gate": {"run": export_run, "report": export_report},
        "runtime_bridge": {"run": bridge_run, "report": bridge_report},
        "mutation_suite": {"run": {k: v for k, v in mut_run.items() if k != "stdout_tail"}, "report": mut_report},
        "qed_tests": qed_tests,
        "qed_suite": qed_suite,
    }
    out = AUDIT / "contract_evidence.json"
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    ok = (
        export_run["exit_code"] == 0
        and bridge_run["exit_code"] == 0
        and mut_run["exit_code"] == 0
        and mut_report is not None and mut_report.get("ok")
        and qed_tests["exit_code"] == 0
        and qed_suite["exit_code"] == 0
    )
    print(f"CONTRACT EVIDENCE {'OK' if ok else 'FAILED'} -> {out}")
    print(f"  export declarations={len((export_report or {}).get('declarations', []))}")
    print(f"  runtime contracts={len([k for k in (bridge_report or {}).get('contracts', {}) if k != 'lean_exact_probe'])}")
    print(f"  mutation={mut_report.get('killed') if mut_report else None}/{mut_report.get('total') if mut_report else None}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
