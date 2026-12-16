# ProjectAurelius Global-Minimum Evidence Plan (Phase 0)

Date: 2026-12-16
Model requirement: `opencode-go/deepseek-v4.1-flash` (pinned in Tether mission metadata and verified against the resolved adapter model; any mismatch fails closed).

## 0. Baseline commands and repository state

Repository status at baseline (all worktrees clean except ignored caches; ProjectAurelius/QED/tether are ahead of origin):

| Repository | HEAD | Status |
|---|---|---|
| DRIFT | `f91eee80930cfe7314f4244ce95dc8386f6fdeb3` | clean, read-only |
| Emergentia | `6f7aee45e72a452c049a37c885539e74d8c32fbb` | clean, read-only |
| QED | `1f4f81e03c95eb2920d851acc6c55b4f61c082ce` | clean, +4 local |
| tether | `6d0ae4781d845941ccf2724343671c5c4fa55ef4` | clean, +1 local |
| VeriTrial | `cc5d4efe91fbc84894d19e9498775438637525d8` | clean, read-only |
| ProjectAurelius | `d8dd33c...` | clean, +2 local |

Commands run for this baseline:

| Command | Exit | Result |
|---|---|---|
| `python -m pytest -m "not slow" -q --no-cov` | 0 | 703 passed, 2 skipped, 87 deselected, 15 warnings |
| `python benchmarks/audit_benchmark_integrity.py` | 0 | 104 entries, 102 pass, 2 fail (Malonic acid dimethyl ester; Diethylene glycol) |
| `python benchmarks/audit_label_confound.py` | 0 | 7 provenance-confounded targets; clean single-source controls: `lumo_calibration_xtb` (231), `experimental_ionization` (88), `experimental_electron_affinity` (50) |
| `python scripts/check_aurelius_runtime_equivalence.py` | 0 | 12 P0 contracts matched Lean definitions |
| `cd QED && python3 run_tests.py` | 0 | 22/22 passed, no sorry gate intact |
| `cd QED && python3 scripts/check_aurelius_export.py` | 0 | 17 theorems, axioms within allowlist, zero sorry |

Warnings: `test_selection.py`/`test_mutation_pins.py` emit RuntimeWarning on divide-by-zero/invalid multiply in selection crowding/novelty (existing, non-fatal).

## 1. Current state and primary metrics

Existing evidence is strong on formal-runtime contract closure (12/12 P0 contracts, 12/12 mutants killed, QED no-sorry), but the empirical evidence base is not yet frozen as a single protocol: `external_property_benchmark.json` ranking targets are provenance-confounded, the locked holdout was not pre-registered with hashes, calibration/conformal coverage and OOD damping are not first-class gates, decision metrics (top-k enrichment, regret, discovery yield) are reported mostly in one benchmark, and no bounded global-search certificate exists.

Pre-registered primary metrics (all reported, including non-significant results, with confidence intervals and paired tests):

1. Held-out MAE (eV or property units)
2. Held-out Spearman rho
3. Calibration error: expected calibration error (ECE) of nominal-90% split-conformal intervals over prediction-width bins; point-prediction calibration error reported alongside
4. Split-conformal coverage at nominal 0.90 (global and per-width bin)
5. Top-k enrichment (fraction of true top-k found in predicted/acquired top-k)
6. Regret (true-optimum minus predicted/selected optimum, normalised by label span)
7. Discovery yield (fraction of acquired/selected candidates that are viable and non-trivial under pre-registered constraints)

Secondary diagnostics: RMSE, max error, OOD detection AUROC, OOD damping ratio, calibration-curve bin table, bootstrap 95% CIs (deterministic seed 20261216, 2000 resamples), paired Wilcoxon / paired t / label-permutation p-values, effect sizes.

## 2. Locked holdout plan

- Frozen protocol file: `audit/frozen_protocol.json`, written before executing new evidence runs.
- Golden primary tasks use only clean single-source / audit-clean targets:
  - `ionization_lpm`: `experimental_ionization.json` (n=88, single source, target `ip_eV`, predictor LPM ionization energy; baselines raw TOM and ECFP4+RF)
  - `dielectric_kf`: `benchmarks/data/dielectric_verified.json` (n=55, CRC/Xu verified, target `dielectric_constant`, predictor Kirkwood-Frohlich GC proxy; baseline ECFP4+RF)
  - `lumo_xtb_tom`: `lumo_calibration_xtb.json` (n=231, single xTB method, target `lumo_eV`, predictor TOM LUMO; baseline ECFP4+RF)
  - `homo_xtb_lpm`: `lumo_calibration_xtb.json` (target `homo_eV`, predictor LPM HOMO; baseline raw TOM and ECFP4+RF)
- Provenance-confounded `external_property_benchmark.json` targets (homo, lumo, dielectric, viscosity, donor_number) and `orbital_calibration.json` orbital targets are excluded from ranking claims; only audit-descriptive numbers may be reported and are labelled non-gating.
- Archived structural failures (2 in `external_property_benchmark.json` plus 16 in `benchmarks/data/quarantined_benchmark_entries.json`) are excluded from all primary evaluations. Source labels are not edited.
- Locked holdout: deterministic 20% per task selected by SHA-256 of `aurelius-frozen-protocol-v1::<task>::<canonical_smiles>` (no label peeking, no seed cherry-picking). Split membership and hash are frozen in `audit/frozen_protocol.json`.
- Scaffold-disjoint control: deterministic Murcko-scaffold groups selected by the same hash rule; no scaffold shared between train/calibrate and holdout.
- Calibration split for conformal intervals and any learned baseline is disjoint from the locked holdout. Model constants that predate this protocol are disclosed as historical fitting, not claimed as freshly held-out fitting.
- Closed-loop protocol: pre-registered 20 frozen split seeds `0..19` on the clean xTB HOMO dataset, fixed budgets `(10, 20, 40)`, fixed acquisition/random arms, production `FeedbackController` refit path, and sabotage conditions (noise, drift, failure, mislabel, poison guard). All seeds reported; no cherry-picking.

## 3. Pre-registered gates

- Locked-holdout integrity: file hashes and split hashes match frozen protocol; zero leakage between holdout and train/calibration/acquired pool; no holdout molecule in source fitting files where checked.
- Oracle improvement gate: candidate oracle must not be worse than its fingerprint baseline on held-out MAE or Spearman beyond pre-registered margin; improvement must be associated with a label-permutation p < 0.05 and survive scaffold-disjoint and quarantine-exclusion controls. Failures are reported as failures.
- Calibration/conformal gate: nominal 90% split-conformal coverage >= 0.80 global, ECE <= 0.25 over width bins, intervals contain point estimate, discount in [0.5, 1.0].
- OOD gate: measure OOD detection AUROC (in-domain vs OOD class/novelty) and damping (mean correction shrinkage OOD vs in-domain, error non-degradation); do not rely on OOD rank correlation alone.
- Closed-loop decision gate: acquisition must beat random on decision metrics (top-k enrichment and/or regret) with paired test p < 0.05 over the 20 pre-registered splits; MAE is secondary. Every seed and non-significant result recorded.
- Formal/runtime gate: every contract has non-vacuous Lean theorem (no sorry, allowlisted axioms), runtime bridge test, mutation kill, Tether mission under pinned model, clean-room evidence. Strengthen weak contracts: `tier1Pass` full boundary/iff constraints, `scoreW` multi-component limited monotonicity, and add contracts for new metrics claims.
- Global search certificate: explicit bounded finite search space S, objective J, constraints C; exhaustive evaluation plus multi-start/basin-hopping, seed divergence, basin occupancy, budget sensitivity; best basin must plateau as budget increases. Single-seed results are unproven.
- Clean-room release gate: fresh clone/copy + fresh environment, fast tests, contract/export gates, benchmark integrity audit, QED verification, evidence JSON/MD generation.

## 4. Gap register

| ID | Gap | Severity | Closure action | Dependency |
|---|---|---|---|---|
| G1 | Benchmark integrity audit still flags 2 mislabeled external entries; 16 archived quarantine entries | P0 | Frozen protocol excludes all failing/quarantined entries; add quarantine-control evidence without editing labels | Phase 1 |
| G2 | 7 provenance-confounded targets still used in legacy scripts | P0 | Exclude from primary ranking claims; use clean single-source tasks | G1 |
| G3 | No frozen golden benchmark / locked holdout manifest with hashes | P0 | `benchmarks/frozen_protocol.py`, `audit/frozen_protocol.json` | G1,G2 |
| G4 | Calibration error and conformal coverage not first-class gates | P0 | Add ECE + coverage gates on locked holdout with split-conformal calibration disjoint from holdout | G3 |
| G5 | OOD evaluated mostly by rank correlation; damping/detection unmeasured | P0 | Add OOD detection AUROC and damping shrink/error evidence | G3 |
| G6 | Oracle controls incomplete (permutation, scaffold-disjoint, quarantine) and raw TOM/fingerprint baselines not under one protocol | P0 | Add paired controls and baselines to evidence runner | G3 |
| G7 | Closed-loop decision metrics not primary across 20 frozen splits; FeedbackController path not measured end-to-end in evidence | P0 | Frozen split closed-loop runner with top-k enrichment, regret, discovery yield, production refit, sabotage/noise/poison | G3 |
| G8 | Weak contracts: `tier1Pass` direct unfolding; `scoreW` single-component monotonicity; new claims lack contracts | P1 | Strengthen Lean definitions/theorems, add new metric contracts, bridge + mutation kills | G3,G7 |
| G9 | No bounded global-search certificate (J, C, S; multi-start, basins, budget sensitivity) | P0 | `benchmarks/global_search_certification.py`; exhaustive + multi-start/basin-hop over finite S | G3 |
| G10 | Tether mission metadata lacks per-mission required-model fail-closed check | P1 | Add `required_model` metadata + orchestrator fail-closed check; record mission logs | Phase 4 |
| G11 | No single clean-room release evidence JSON/MD | P0 | Clean-room script + `audit/GLOBAL_MINIMUM_EVIDENCE.json/.md` | G1-G10 |

## 5. Dependency graph

```
Phase 0 baseline (done)
  -> Phase 1 frozen protocol + quarantine/confound exclusions (G1,G2,G3)
      -> Phase 2 oracle evidence: calibration/conformal/OOD/baselines/controls (G4,G5,G6)
      -> Phase 3 closed-loop decision evidence on frozen splits (G7)
      -> Phase 5 bounded global-search certificate (G9)
Phase 4 formal-runtime closure (G8,G10) depends on Phase 2-3 new claims
  -> Phase 6 clean-room release gate + evidence package (G11)
```

## 6. Non-negotiable compliance log

- No benchmark label or quarantine status is edited to improve results.
- No tuning on the locked holdout; protocol and thresholds are frozen before runs.
- Global-minimum claims are restricted to the explicit bounded S; single-seed results are labelled unproven.
- New scoring/metric claims require contract, runtime bridge, and mutation-kill test.
- QED export must remain sorry-free with only `propext`, `Classical.choice`, `Quot.sound`.
- All pre-registered runs, seeds, configs, commands, model IDs, and artifact paths are recorded in the evidence package.
- Unrelated repositories (DRIFT, Emergentia, VeriTrial) are not modified.
