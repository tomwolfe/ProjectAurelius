#!/usr/bin/env python3
"""Collect pinned-model Tether mission evidence into audit/tether_evidence.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
TETHER_SESSIONS = WORKSPACE / "tether" / ".tether" / "sessions"
TARGET_MISSIONS = {
    "aurelius-export-gate",
    "aurelius-runtime-bridge",
    "aurelius-cleanroom",
    "qed-multi-axiom-gate",
    "aurelius-global-minimum-gate",
    "phase1-six-repo-ledger",
    "phase2-aurelius-empirical",
    "phase3-qed-exact-semantics",
    "antigaming-fault-injection",
    "aurelius-global-minimum-final-gate",
}
MODEL = "opencode-go/deepseek-v4.1-flash"


def _review_verdict(report: dict) -> str | None:
    rv = report.get("review")
    if isinstance(rv, dict):
        if "verdict" in rv:
            return str(rv["verdict"])
        if isinstance(rv.get("outcomes"), list) and rv["outcomes"]:
            return str(rv["outcomes"][-1].get("verdict"))
        if isinstance(rv.get("result"), dict):
            return str(rv["result"].get("verdict"))
        # fallback: search nested verdict keys
        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k == "verdict" and isinstance(v, str):
                        return v
                    w = walk(v)
                    if w:
                        return w
            elif isinstance(obj, list):
                for v in obj:
                    w = walk(v)
                    if w:
                        return w
            return None
        return walk(rv)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-prefix", default="20261216-160000",
                    help="Include sessions whose directory name sorts >= this prefix")
    ap.add_argument("--out", type=Path, default=ROOT / "audit" / "tether_evidence.json")
    args = ap.parse_args(argv)
    sessions = []
    skipped_failed = []
    if TETHER_SESSIONS.exists():
        for d in sorted(TETHER_SESSIONS.iterdir()):
            if not d.is_dir() or d.name < args.min_prefix:
                continue
            report_path = d / "report.json"
            if not report_path.exists():
                continue
            report = json.loads(report_path.read_text())
            mission_name = report.get("mission_name")
            if mission_name not in TARGET_MISSIONS:
                continue
            mission_json = d / "mission.json"
            mission = json.loads(mission_json.read_text()) if mission_json.exists() else {}
            resolved = json.loads((d / "resolved-adapter.json").read_text()) if (d / "resolved-adapter.json").exists() else {}
            entry = {
                "session_id": report.get("session_id", d.name.split("-")[-1]),
                "session_dir": d.name,
                "mission_name": mission_name,
                "status": report.get("status"),
                "model": report.get("model") or resolved.get("model"),
                "required_model": mission.get("required_model") or resolved.get("required_model") or report.get("required_model"),
                "adapter": report.get("adapter") or resolved.get("adapter"),
                "review_verdict": _review_verdict(report),
                "verification_count": len(report.get("verification_results", [])),
                "verification_passed": all(r.get("passed", True) for r in report.get("verification_results", []) if isinstance(r, dict)),
                "path": str(d),
            }
            if entry["status"] in ("completed", "success"):
                sessions.append(entry)
            else:
                skipped_failed.append(entry)
    # Require every collected session to be pinned to the required model.
    ok = bool(sessions) and all(
        s["model"] == MODEL and s["required_model"] == MODEL and s["status"] in ("completed", "success")
        for s in sessions
    )
    required_missions = {
        "aurelius-export-gate", "aurelius-runtime-bridge",
        "aurelius-cleanroom", "qed-multi-axiom-gate",
        "phase1-six-repo-ledger", "phase2-aurelius-empirical",
        "phase3-qed-exact-semantics", "antigaming-fault-injection",
        "aurelius-global-minimum-final-gate",
    }
    seen_missions = {s["mission_name"] for s in sessions}
    missing = sorted(required_missions - seen_missions)
    payload = {
        "schema": "aurelius-tether-evidence/v1",
        "model_id_required": MODEL,
        "min_prefix": args.min_prefix,
        "sessions": sessions,
        "skipped_failed_sessions": skipped_failed,
        "all_sessions_pinned_and_successful": ok,
        "missing_required_missions": missing,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"TETHER EVIDENCE sessions={len(sessions)} ok={ok} missing={missing} -> {args.out}")
    return 0 if ok and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
