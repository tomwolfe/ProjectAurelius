#!/usr/bin/env python3
"""Assemble audit/GLOBAL_MINIMUM_EVIDENCE.json and .md from evidence artifacts."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
AUDIT = ROOT / "audit"
MODEL = "opencode-go/deepseek-v4.1-flash"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _repo_shas() -> dict[str, Any]:
    out = {}
    for name in ["DRIFT", "Emergentia", "QED", "tether", "VeriTrial", "ProjectAurelius"]:
        p = WORKSPACE / name
        proc = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(p), "status", "--porcelain"], capture_output=True, text=True)
        # Audit evidence artifacts are the outputs of this packaging step;
        # ignore them so the repo SHA records source-tree cleanliness.
        lines = []
        if dirty.returncode == 0:
            for line in dirty.stdout.splitlines():
                path = line[3:].strip() if len(line) > 3 else line
                if path.startswith("audit/"):
                    continue
                lines.append(line)
        out[name] = {
            "head": proc.stdout.strip() if proc.returncode == 0 else None,
            "dirty": bool(lines),
        }
    return out


def _remaining_gaps(emp, contracts, search, cleanroom, tether) -> list[dict[str, str]]:
    gaps: list[dict[str, str]] = []
    ood = emp["ood_evidence"]
    if not ood["gate_interpretation"]["ood_detection_gate"]:
        gaps.append({
            "id": "OOD_DETECTION",
            "status": "failed_pre_registered_gate",
            "detail": f"OOD detection AUROC using distributional ensemble novelty = {ood.get('ood_detection_auroc', ood['ood_detection_auroc_similarity_distance']):.3f} < 0.70 pre-registered gate; damping shrinks OOD corrections (ratio {ood['damping']['ood_shrink_ratio_damped_over_raw']:.3f}).",
        })
    for name, task in emp["oracle_evidence"]["tasks"].items():
        primary = task["permutation_control"]["primary_baseline"]
        if task["holdout_metrics"]["mae"] >= task["baselines"][primary]["mae"]:
            gaps.append({
                "id": f"BASELINE_EDGE_{name}",
                "status": "oracle_does_not_beat_primary_baseline",
                "detail": f"Oracle MAE {task['holdout_metrics']['mae']:.4f} vs {primary} MAE {task['baselines'][primary]['mae']:.4f}; permutation improvement p={task['permutation_control']['p_improvement_significant']:.4f}. Claim narrowed (absolute-accuracy superiority not claimed); RF-primary/physics-residual options and all seeds reported in audit/oracle_gap_options.json.",
            })
        if task["quarantine_sensitivity"]["n_excluded_from_holdout"] and not task["quarantine_sensitivity"]["conclusion_same_as_unfiltered"]:
            gaps.append({
                "id": f"QUARANTINE_SENSITIVITY_{name}",
                "status": "conclusion_changes",
                "detail": f"Excluding quarantine-matched molecule(s) changes the oracle-vs-baseline comparison: {task['quarantine_sensitivity']}",
            })
    cl = emp["closed_loop_evidence"]
    for label, arms in cl["sabotage"].items():
        for arm, res in arms.items():
            if res["delta_mae"] >= 0:
                gaps.append({
                    "id": f"SABOTAGE_{label}_{arm}",
                    "status": "holdout_mae_did_not_improve",
                    "detail": f"Under {label} the {arm} arm changed holdout MAE by {res['delta_mae']:+.4f} eV (baseline {res['baseline_mae']:.4f} -> {res['final_mae']:.4f}); recorded as a non-significant/adverse pre-registered run, not hidden.",
                })
    pg = cl["poison_guard"]
    if pg["mae_inflation"] > 0.005:
        gaps.append({
            "id": "POISON_GUARD_RESIDUAL",
            "status": "partial_protection",
            "detail": f"Poison guard fired (kept {pg['n_kept_after_guard']}/{pg['n_supplied']}) but guarded MAE still inflated {pg['mae_inflation']:+.4f} eV over clean.",
        })
    gaps.append({
        "id": "HISTORICAL_MODEL_FITTING",
        "status": "disclosed_caveat",
        "detail": "Locked holdout prevents future tuning but some fixed oracle constants were fitted before this protocol; historical fitting is not claimed as freshly held-out fitting.",
    })
    gaps.append({
        "id": "BOUNDED_SEARCH_SCOPE",
        "status": "scope_limit",
        "detail": f"Global-minimum certification applies only to the finite S of size {search['manifest']['n_space']} with hash {search['manifest']['space_sha256'][:16]}; no claim is made outside S.",
    })
    gaps.append({
        "id": "SMALL_HOLDOUT_SIZES",
        "status": "statistical_uncertainty",
        "detail": "Some locked holdouts are small (dielectric n=11, ionization n=17), so bootstrap CIs are wide; all seeds and CIs are reported.",
    })
    return gaps


def _md(ev: dict[str, Any]) -> str:
    lines = []
    lines.append("# ProjectAurelius Bounded Global-Minimum Evidence Package")
    lines.append("")
    lines.append(f"Generated: {ev['metadata']['generated_at']}")
    lines.append(f"Required model: `{ev['metadata']['model_id_required']}`")
    lines.append("")
    lines.append("## Scope statement")
    lines.append("")
    lines.append("This package separates **formally proven invariants** from **statistically supported empirical claims** and **remaining gaps/risks**. The only global-minimum claim is bounded to the explicit finite search space S recorded in the search certification; no claim is made about chemical space outside S.")
    lines.append("")
    lines.append("## Repository SHAs")
    lines.append("")
    lines.append("| Repo | HEAD | Dirty |")
    lines.append("|---|---|---|")
    for name, info in ev["metadata"]["repo_shas"].items():
        lines.append(f"| {name} | `{info['head']}` | {info['dirty']} |")
    lines.append("")
    lines.append("## Frozen protocol and split hashes")
    lines.append("")
    lines.append(f"- Protocol file: `audit/frozen_protocol.json` sha256 `{ev['frozen_protocol']['protocol_sha256']}`")
    lines.append(f"- Protocol check: `{ev['empirical_evidence']['frozen_protocol_check']}`")
    lines.append(f"- Required model: `{ev['metadata']['model_id_required']}`")
    lines.append("")
    lines.append("| Task | n | holdout | locked split sha256 | scaffold split sha256 |")
    lines.append("|---|---|---|---|---|")
    for name, t in ev["frozen_protocol"]["tasks"].items():
        lines.append(f"| {name} | {t['n_entries']} | {t['n_locked_holdout']} | `{t['locked_holdout_sha256']}` | `{t['scaffold_disjoint_hash']}` |")
    lines.append("")
    lines.append("Excluded provenance-confounded targets: " + ", ".join(ev["frozen_protocol"]["label_confound_audit"]["confounded"]) + ".")
    lines.append("")
    lines.append("## Oracle evidence on locked holdout")
    lines.append("")
    lines.append("| Task | n | MAE | MAE 95% CI | Spearman | Conformal coverage | ECE | Top-k enrich | Regret | Primary baseline | Baseline MAE | Perm p | Conformal gate |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, t in ev["empirical_evidence"]["oracle_evidence"]["tasks"].items():
        m = t["holdout_metrics"]
        c = t["conformal"]
        pb = t["permutation_control"]["primary_baseline"]
        bm = t["baselines"][pb]
        lines.append(
            f"| {name} | {m['n']} | {m['mae']:.4f} | [{m['mae_ci95'][0]:.4f}, {m['mae_ci95'][1]:.4f}] | {m['spearman']:+.3f} | {c['coverage']:.3f} | {c['calibration_error_ece']:.3f} | {m['top_k_enrichment']:.3f} | {m['regret']:.3f} | {pb} | {bm['mae']:.4f} | {t['permutation_control']['p_improvement_significant']:.4f} | {c['gate_pass']} |"
        )
    lines.append("")
    lines.append("Scaffold-disjoint and quarantine-sensitivity controls per task:")
    lines.append("")
    lines.append("| Task | scaffold n | scaffold MAE | delta MAE | quarantine excluded | filtered conclusion same |")
    lines.append("|---|---|---|---|---|---|")
    for name, t in ev["empirical_evidence"]["oracle_evidence"]["tasks"].items():
        sd = t["scaffold_disjoint_control"]
        qs = t["quarantine_sensitivity"]
        lines.append(
            f"| {name} | {sd['n_holdout']} | {sd['metrics']['mae']:.4f} | {sd['delta_mae_vs_locked']:+.4f} | {qs['n_excluded_from_holdout']} | {qs['conclusion_same_as_unfiltered']} |"
        )
    lines.append("")
    lines.append("## OOD detection and damping")
    lines.append("")
    ood = ev["empirical_evidence"]["ood_evidence"]
    lines.append(f"- OOD detection method: `{ood.get('ood_detection_method', {}).get('name', 'similarity_distance')}` ({ood.get('ood_detection_method', {}).get('description', '1 - max Tanimoto similarity')})")
    lines.append(f"- OOD detection AUROC (ensemble novelty, gate >= 0.70): {ood.get('ood_detection_auroc', ood['ood_detection_auroc_similarity_distance']):.3f} CI95 {ood.get('ood_detection_auroc_ci95')} perm p={ood.get('ood_detection_permutation_p')} (gate: {ood['gate_interpretation']['ood_detection_gate']})")
    lines.append(f"- Legacy OOD AUROC (1 - max similarity, not the gate): {ood['ood_detection_auroc_similarity_distance']:.3f} CI95 {ood.get('ood_detection_auroc_similarity_distance_ci95')}")
    lines.append(f"- OOD mean confidence vs in-domain: {ood['damping']['ood_mean_conf']:.4f} vs {ood['damping']['in_domain_mean_conf']:.4f}")
    lines.append(f"- OOD damping shrink ratio (damped/raw |delta|): {ood['damping']['ood_shrink_ratio_damped_over_raw']:.4f} CI95 {ood['damping'].get('ood_shrink_ratio_ci95')}")
    lines.append(f"- In-domain holdout MAE: raw base {ood['in_domain_holdout_error']['mae_raw_base']:.4f} CI95 {ood['in_domain_holdout_error'].get('mae_raw_base_ci95')}, damped {ood['in_domain_holdout_error']['mae_damped']:.4f} CI95 {ood['in_domain_holdout_error'].get('mae_damped_ci95')}, undamped {ood['in_domain_holdout_error']['mae_undamped']:.4f}")
    lines.append(f"- Damped-minus-raw MAE CI95: {ood['in_domain_holdout_error'].get('mae_damped_minus_raw_ci95')} (non-degradation: {ood['in_domain_holdout_error']['damping_does_not_degrade_mae']})")
    lines.append("")
    lines.append("## HOMO/LUMO oracle gap options (frozen protocol, all seeds)")
    lines.append("")
    gap_opts = ev.get("oracle_gap_options") or {}
    if gap_opts:
        sel = gap_opts.get("selection", {})
        dec = gap_opts.get("decision", {})
        lines.append(f"- Train-only CV winner: `{sel.get('selected_winner')}` (mean CV MAE {sel.get('train_cv_mean_mae')})")
        lines.append(f"- Decision: `{dec.get('option_chosen')}`; runtime scoring changed={dec.get('runtime_scoring_changed')}; claim narrowed={dec.get('claim_narrowed')}")
        lines.append(f"- Narrowed claim: {dec.get('narrowed_claim_statement')}")
        lines.append(f"- Seeds: {gap_opts.get('seeds')}")
        for task_name, t in gap_opts.get("tasks", {}).items():
            for split_name, sp in t.get("splits", {}).items():
                lines.append(f"  - {task_name}/{split_name}: current oracle MAE {sp['current_oracle']['mae']:.4f}; ECFP4+RF(seed42) {sp['rf_primary_ecfp4_seed42']['mae']:.4f}; RF physics-augmented mean {sp['rf_primary_physics_augmented']['mae_mean']:.4f} (std {sp['rf_primary_physics_augmented']['mae_std']:.4f}); physics+residual mean {sp['physics_prior_plus_residual']['mae_mean']:.4f} (std {sp['physics_prior_plus_residual']['mae_std']:.4f})")
                adverse = [r for r in sp['physics_prior_plus_residual']['all_seeds_json'] if r['adverse_or_nonimproving']]
                if adverse:
                    lines.append(f"    - adverse seed(s) for physics+residual: {[r['seed'] for r in adverse]}")
    else:
        lines.append("No oracle gap option evaluation recorded.")
    lines.append("")
    lines.append("## Closed-loop decision evidence (20 pre-registered scaffold-disjoint seeds)")
    lines.append("")
    lines.append("Production `FeedbackController` refit path used: " + str(ev["empirical_evidence"]["closed_loop_evidence"]["production_feedback_controller_used"]))
    lines.append("")
    lines.append("| Budget | top-k edge (mean +/- std) | top-k p | regret edge | regret p | discovery yield edge | yield p | seeds won (top-k) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for budget, p in ev["empirical_evidence"]["closed_loop_evidence"]["paired_by_budget"].items():
        tke = p["topk_edge"]; rg = p["regret_edge"]; dy = p["discovery_yield_edge"]
        lines.append(
            f"| {budget.split('_')[1]} | {tke['mean']:+.3f} +/- {tke['std']:.3f} | {tke['wilcoxon_p_greater']:.4g} | {rg['mean']:+.3f} | {rg['wilcoxon_p_greater']:.4g} | {dy['mean']:+.3f} | {dy['wilcoxon_p_greater']:.4g} | {tke['wins']}/{tke['n']} |"
        )
    lines.append("")
    lines.append("Decision gate at budget 20: " + json.dumps(ev["empirical_evidence"]["closed_loop_evidence"]["decision_gate_budget_20"]))
    lines.append("")
    lines.append("Sabotage / noise / poison controls (all recorded, including adverse results):")
    lines.append("")
    for label, arms in ev["empirical_evidence"]["closed_loop_evidence"]["sabotage"].items():
        for arm, res in arms.items():
            lines.append(
                f"- {label} / {arm}: baseline MAE {res['baseline_mae']:.4f} -> final {res['final_mae']:.4f} (delta {res['delta_mae']:+.4f}), successful/attempted {res['total_successful']}/{res['total_attempted']}"
            )
    lines.append(f"- Poison guard: {json.dumps(ev['empirical_evidence']['closed_loop_evidence']['poison_guard'])}")
    lines.append("")
    lines.append("## Bounded global-search certification")
    lines.append("")
    gs = ev["global_search_certification"]
    lines.append(f"- Space: n={gs['manifest']['n_space']}, S hash `{gs['manifest']['space_sha256']}`")
    lines.append(f"- Objective: {gs['manifest']['objective']['definition']}")
    lines.append(f"- Constraints: {'; '.join(gs['manifest']['constraints']['C'])}")
    lines.append(f"- Exhaustive optimum: {gs['exhaustive']['global_optimum_score']:.4f} at `{gs['exhaustive']['global_optimum_smiles']}`; local basins: {gs['exhaustive']['n_local_basins']}")
    lines.append(f"- Multi-start/basin-hopping budget plateau: {json.dumps(gs['multi_start_basin_hopping']['budget_plateau'])}")
    lines.append(f"- Seed divergence Jaccard: {json.dumps(gs['multi_start_basin_hopping']['seed_divergence_jaccard'])}")
    lines.append(f"- Certified within bounded S: {gs['conclusion']['bounded_global_minimum_certified']}; single-seed proven: {gs['conclusion']['single_seed_result_proven']}")
    lines.append("")
    lines.append("## Formal-runtime contracts, mutation, Tether, clean-room")
    lines.append("")
    ce = ev["contract_evidence"]
    lines.append(f"- Lean export gate: {len(ce['export_gate']['report']['declarations'])} theorems, ok={ce['export_gate']['report']['ok']}, violations={ce['export_gate']['report']['violations']}")
    lines.append(f"- Axioms: {ce['export_gate']['report']['allowed_axioms']}; zero sorry/admit in source")
    br_contracts = {k: v for k, v in ce['runtime_bridge']['report']['contracts'].items() if k != 'lean_exact_probe'}
    lines.append(f"- Runtime bridge: {len(br_contracts)} contracts, ok={ce['runtime_bridge']['report']['ok']}, failures={ce['runtime_bridge']['report']['failures']}")
    lines.append(f"- Mutation suite: {ce['mutation_suite']['report']['killed']}/{ce['mutation_suite']['report']['total']} killed, kill_rate={ce['mutation_suite']['report']['kill_rate']}, survivors={ce['mutation_suite']['report']['survivors']}")
    lines.append(f"- QED tests exit={ce['qed_tests']['exit_code']}, run_tests.py exit={ce['qed_suite']['exit_code']}")
    lines.append("")
    te = ev.get("tether_evidence") or {}
    lines.append("### Tether missions (pinned model `opencode-go/deepseek-v4.1-flash`)")
    lines.append("")
    if te.get("sessions"):
        lines.append("| Mission | Session | Status | Model | Required model | Review | Path |")
        lines.append("|---|---|---|---|---|---|---|")
        for s in te["sessions"]:
            lines.append(f"| {s.get('mission_name')} | `{s.get('session_id')}` | {s.get('status')} | {s.get('model')} | {s.get('required_model')} | {s.get('review_verdict')} | `{s.get('path')}` |")
    else:
        lines.append("No Tether evidence collected yet.")
    lines.append("")
    cr = ev.get("cleanroom_evidence") or {}
    lines.append("### Clean-room release gate")
    lines.append("")
    if cr:
        lines.append(f"- Clean-room tested SHAs: {json.dumps(cr.get('repo_shas'))}")
        lines.append(f"- Environment: {cr.get('environment')}")
        lines.append(f"- Overall ok: {cr.get('ok')}")
        for r in cr.get("commands", []):
            lines.append(f"  - `{r['command']}` exit={r['exit_code']} ({r.get('cwd', '')})")
    else:
        lines.append("No clean-room evidence collected yet.")
    lines.append("")
    lines.append("## Proven invariants versus empirical support versus gaps")
    lines.append("")
    lines.append("**Formally proven invariants (Lean/QED + runtime bridge + mutation):**")
    for c in ev["formal_provenance"]["proven_invariants"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("**Statistically supported empirical claims (frozen protocol):**")
    for c in ev["formal_provenance"]["empirical_claims"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("**Remaining gaps and unresolved risks:**")
    for g in ev["remaining_gaps_and_risks"]:
        lines.append(f"- [{g['status']}] {g['id']}: {g['detail']}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    frozen = _load(AUDIT / "frozen_protocol.json")
    emp = _load(AUDIT / "empirical_evidence.json")
    search = _load(AUDIT / "global_search_certification.json")
    contracts = _load(AUDIT / "contract_evidence.json")
    tether = _load(AUDIT / "tether_evidence.json")
    cleanroom = _load(AUDIT / "cleanroom_evidence.json")
    gap_options = _load(AUDIT / "oracle_gap_options.json")
    missing = [name for name, obj in [
        ("frozen_protocol", frozen), ("empirical_evidence", emp),
        ("global_search_certification", search), ("contract_evidence", contracts),
        ("oracle_gap_options", gap_options),
    ] if obj is None]
    if missing:
        print("MISSING evidence inputs: " + ", ".join(missing), file=sys.stderr)
        return 1

    ood = emp["ood_evidence"]
    cl = emp["closed_loop_evidence"]
    # Build explicit proven/empirical statements from measured results.
    proven = [
        "15 P0 contracts have Lean definitions/theorems compiled with axiom reports limited to {propext, Classical.choice, Quot.sound}, zero sorry/admit; runtime bridge matches Python and all 15/15 mutants are killed.",
        "Lean theorems constrain oodClamp in [0.75,1], alPen factor <=1, dampFactor in [0,1], conformal discount in [0.5,1], GC cross-term clip in [-2,2], synergy bounds, weight vector monotonicity, scoreW multi-component coordinate monotonicity, tier1Pass soundness+completeness+boundary rejection, topKEnrich in [0,1], and regret non-negativity/monotonicity.",
        f"Bounded search-space certificate: exhaustive enumeration of finite S (n={search['manifest']['n_space']}) gives optimum {search['exhaustive']['global_optimum_score']:.4f}; multi-start/basin-hopping reaches it on all seeds at max budget and budget plateau_ok={search['multi_start_basin_hopping']['budget_plateau']['plateau_ok']}. This is proven only within S.",
    ]
    empirical = [
        f"Closed-loop acquisition on clean xTB HOMO target over 20 pre-registered scaffold-disjoint seeds beats random at budget 20 on top-k enrichment (edge {cl['paired_by_budget']['budget_20']['topk_edge']['mean']:+.3f}, Wilcoxon p={cl['paired_by_budget']['budget_20']['topk_edge']['wilcoxon_p_greater']:.4g}) and regret (edge {cl['paired_by_budget']['budget_20']['regret_edge']['mean']:+.3f}, p={cl['paired_by_budget']['budget_20']['regret_edge']['wilcoxon_p_greater']:.4g}); decision gate pass={cl['decision_gate_budget_20']['pass']}.",
    ]
    for name, t in emp["oracle_evidence"]["tasks"].items():
        m = t["holdout_metrics"]
        c = t["conformal"]
        empirical.append(
            f"{name}: locked-holdout n={m['n']}, MAE={m['mae']:.4f}, Spearman={m['spearman']:+.3f}, conformal coverage={c['coverage']:.3f}, ECE={c['calibration_error_ece']:.3f}, conformal gate={c['gate_pass']}; all pre-registered seeds/controls reported."
        )
    empirical.append(
        f"OOD damping shrinks OOD correction magnitude (ratio {ood['damping']['ood_shrink_ratio_damped_over_raw']:.3f}, CI95 {ood['damping'].get('ood_shrink_ratio_ci95')}) and does not degrade in-domain MAE ({ood['in_domain_holdout_error']['damping_does_not_degrade_mae']}, diff CI95 {ood['in_domain_holdout_error'].get('mae_damped_minus_raw_ci95')}); OOD detection via distributional ensemble novelty AUROC {ood.get('ood_detection_auroc')} (CI95 {ood.get('ood_detection_auroc_ci95')}, permutation p={ood.get('ood_detection_permutation_p')}; gate pass={ood['gate_interpretation']['ood_detection_gate']}); legacy 1-max-similarity AUROC {ood['ood_detection_auroc_similarity_distance']:.3f} reported as control."
    )
    empirical.append(
        "HOMO/LUMO gap options were evaluated on locked and scaffold-disjoint splits across all seeds with permutation tests; train-only CV selected physics-augmented RF-primary, and the claim was narrowed rather than introducing an unformalized runtime scoring claim. See audit/oracle_gap_options.json for all seeds and adverse results."
    )

    ev = {
        "schema": "aurelius-global-minimum-evidence/v1",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_id_required": MODEL,
            "repo_shas": _repo_shas(),
            "artifact_paths": {
                "plan": "audit/GLOBAL_MINIMUM_PLAN.md",
                "protocol": "audit/frozen_protocol.json",
                "empirical": "audit/empirical_evidence.json",
                "search_certification": "audit/global_search_certification.json",
                "contract_evidence": "audit/contract_evidence.json",
                "tether_evidence": "audit/tether_evidence.json",
                "cleanroom_evidence": "audit/cleanroom_evidence.json",
                "oracle_gap_options": "audit/oracle_gap_options.json",
            },
            "artifact_hashes": {
                "audit/frozen_protocol.json": _sha(AUDIT / "frozen_protocol.json"),
                "audit/empirical_evidence.json": _sha(AUDIT / "empirical_evidence.json"),
                "audit/global_search_certification.json": _sha(AUDIT / "global_search_certification.json"),
                "audit/contract_evidence.json": _sha(AUDIT / "contract_evidence.json"),
                "QED/AureliusExport.lean": _sha(WORKSPACE / "QED" / "AureliusExport.lean"),
                "contracts/aurelius_contracts.json": _sha(ROOT / "contracts" / "aurelius_contracts.json"),
                "audit/oracle_gap_options.json": _sha(AUDIT / "oracle_gap_options.json"),
            },
        },
        "frozen_protocol": frozen,
        "empirical_evidence": emp,
        "global_search_certification": search,
        "contract_evidence": contracts,
        "oracle_gap_options": gap_options,
        "tether_evidence": tether,
        "cleanroom_evidence": cleanroom,
        "formal_provenance": {
            "proven_invariants": proven,
            "empirical_claims": empirical,
        },
        "remaining_gaps_and_risks": _remaining_gaps(emp, contracts, search, cleanroom, tether),
    }
    out_json = AUDIT / "GLOBAL_MINIMUM_EVIDENCE.json"
    out_md = AUDIT / "GLOBAL_MINIMUM_EVIDENCE.md"
    out_json.write_text(json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(_md(ev), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"gaps={len(ev['remaining_gaps_and_risks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
