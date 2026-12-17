#!/usr/bin/env python3
"""Clean-room release gate: fresh local clone + fresh venv + full fast/contract/QED gates."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
AUDIT = ROOT / "audit"
MODEL = "opencode-go/deepseek-v4.1-flash"
REPOS = ["ProjectAurelius", "QED", "tether"]


def _run(cmd, cwd, env=None, timeout=2400):
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                              env=env, timeout=timeout)
        return {
            "command": " ".join(str(c) for c in cmd),
            "cwd": str(cwd),
            "exit_code": proc.returncode,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-2000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": " ".join(str(c) for c in cmd),
            "cwd": str(cwd),
            "exit_code": 124,
            "stdout_tail": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": "timeout",
        }


def main() -> int:
    base = Path(tempfile.mkdtemp(prefix="aurelius_cleanroom_"))
    shas = {}
    results = []
    env_info = {}
    try:
        # 1. Fresh local clones at exact current HEADs.
        for name in REPOS:
            src = WORKSPACE / name
            head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
            shas[name] = head
            dest = base / name
            subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(src), str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "checkout", "-q", head], check=True)
            # QED's pinned Lean toolchain/Mathlib build cache is a large
            # ignored environment artifact (same handling as Tether's clean
            # room). Code and .lean sources are still cloned fresh at HEAD.
            if name == "QED" and (src / ".lake").is_dir():
                shutil.copytree(src / ".lake", dest / ".lake", symlinks=True)
        # 2. Fresh venv; install the three projects without network dependency resolution.
        venv = base / "venv"
        r = _run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], base)
        results.append(r)
        py = str(venv / "bin" / "python")
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        for proj in ["ProjectAurelius", "tether"]:
            r = _run([py, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-q",
                      "-e", str(base / proj)], base, env=env, timeout=600)
            results.append(r)
        env_info = {
            "fresh_venv": str(venv),
            "system_site_packages": True,
            "python": subprocess.run([py, "--version"], capture_output=True, text=True).stdout.strip(),
            "install": "pip install --no-build-isolation --no-deps -q -e <project> (offline; deps from system site-packages)",
            "qed_lake_env": "copied from parent QED/.lake into fresh clone (pinned Lean 4.33.0 Mathlib build cache; .lean sources from fresh git clone)",
            "base_dir": str(base),
        }
        pa = base / "ProjectAurelius"
        qed = base / "QED"
        teth = base / "tether"
        commands = [
            ([py, "benchmarks/frozen_protocol.py", "--check"], pa, 300),
            ([py, "benchmarks/audit_benchmark_integrity.py"], pa, 300),
            ([py, "benchmarks/audit_label_confound.py"], pa, 300),
            ([py, "scripts/check_aurelius_runtime_equivalence.py"], pa, 600),
            ([py, "scripts/check_aurelius_runtime_equivalence.py", "--mutation-suite"], pa, 900),
            ([py, "-m", "pytest", "-m", "not slow", "-q", "--no-cov"], pa, 1200),
            ([py, "scripts/check_aurelius_export.py"], qed, 600),
            ([py, "-m", "pytest", "test_axiom_audit.py", "-q", "--no-cov"], qed, 600),
            ([py, "run_tests.py"], qed, 600),
            ([py, "-m", "pytest", "tests/test_model_pin.py", "tests/test_core.py", "-q", "--no-cov"], teth, 600),
        ]
        for cmd, cwd, timeout in commands:
            results.append(_run(cmd, cwd, env=env, timeout=timeout))
        # Record evidence if present in the clone; verify script only if final
        # evidence exists in the cloned commit.
        if (pa / "audit" / "GLOBAL_MINIMUM_EVIDENCE.json").exists():
            results.append(_run([py, "scripts/verify_global_minimum_evidence.py"], pa, env=env, timeout=600))
        ok = all(r["exit_code"] == 0 for r in results)
        payload = {
            "schema": "aurelius-cleanroom-evidence/v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_id_required": MODEL,
            "repo_shas": shas,
            "environment": env_info,
            "commands": results,
            "ok": ok,
        }
        out = AUDIT / "cleanroom_evidence.json"
        out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"CLEANROOM RELEASE GATE {'OK' if ok else 'FAILED'} -> {out}")
        for r in results:
            print(f"  exit={r['exit_code']} {r['command']}")
        return 0 if ok else 1
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
