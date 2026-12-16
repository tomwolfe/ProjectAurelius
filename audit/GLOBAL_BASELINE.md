# ProjectAurelius Global Baseline (Phase 0)

Date: 2026-12-16. No behavior-changing edits were made while recording this
baseline. The only dirty artifact at baseline was an untracked `.DS_Store` in
ProjectAurelius (macOS metadata, not source).

## Repository SHAs (baseline)

| Repository | HEAD |
|---|---|
| DRIFT | `f91eee80930cfe7314f4244ce95dc8386f6fdeb3` |
| Emergentia | `6f7aee45e72a452c049a37c885539e74d8c32fbb` |
| QED | `486bcd9cc15b07ea1d3f62ee547ef6b8d20d26e5` |
| tether | `a2bc6baaf3677d4e83bc10d5c9e4365fecf363be` |
| VeriTrial | `cc5d4efe91fbc84894d19e9498775438637525d8` |
| ProjectAurelius | `c714724a14acdb83fb0b3161aa3109d79060f724` |

## Baseline commands and results

| Command | Exit | Result |
|---|---|---|
| `cd QED && lake build` | 0 | Build completed successfully (3007 jobs), pinned Lean 4.33.0 |
| `cd QED && python3 run_tests.py` | 0 | 22/22 tests passed, no-sorry gate intact |
| `cd ProjectAurelius && python3 -m pytest` | 1 | 341 passed, 1 skipped, 1 failed: `tests/test_mutation.py::TestMixtureFractionCmaEs::test_brics_pair_order_legacy_path_on_default_seed` (asserted 10 pairs, runtime dedupe returns 5; stale test vs committed dedupe in `engine._brics_pair_order`) |
| `cd QED && python3 scripts/check_aurelius_export.py` (post-hardening check) | 0 | 17 declared theorems, every `#print axioms` report present, axioms exactly `{propext, Classical.choice, Quot.sound}` |
| `cd ProjectAurelius && python3 scripts/check_aurelius_runtime_equivalence.py` (post-hardening check) | 0 | 12 P0 contracts matched; Lean exact probe compiled 8 rational examples |
| `cd ProjectAurelius && python3 scripts/check_aurelius_runtime_equivalence.py --mutation-suite` | 0 | 12/12 mutants killed, kill_rate 1.0 |

Prior Tether evidence available in `.tether/sessions` predates this run and
was not treated as proof for the new contracts. Tether config verification and
the new missions are recorded in `audit/GLOBAL_MINIMUM.*`.

## Decision-critical claims and baseline evidence

Evidence scale: L0 prose, L1 unit test, L2 differential/runtime pin,
L3 Lean theorem without sorry, L4 L3 + runtime bridge + clean-room + mutation.

| # | Claim | Baseline evidence | Level |
|---|---|---|---|
| 1 | EA calibration | Lean `ea_calibration_affine`, `ea_bounds`, `eaCal_mono`; exporter pins in `export_aurelius_to_qed.py` | L3 |
| 2 | Born solvation | Lean `born_solvation_pos`, `born_mono_eps`; exporter pins | L3 |
| 3 | Scoring components | Lean `scoring_mono` (generic weighted product); tests for weights | L3 (partial) |
| 4 | Tier-1 gate | Lean `tier1_sound` (direct unfolding/restatement); unit tests | L3 (weak theorem) |
| 5 | Novelty penalty | Lean `novelty_gate_sound`; constant pins | L3 (partial) |
| 6 | Mixture/synergy | Lean `synergy_bounds`; unit/bounds pins | L3 |
| 7 | Damping | Lean `delta_damp_factor_bounds`, `delta_damp_applied_bound`; exporter pins | L3 |
| 8 | Conformal discount | Lean `conformal_coverage`; runtime pin | L3 |
| 9 | OOD clamp | Lean `ood_penalty_bounds`; runtime molecule checks only | L3 |
| 10 | Al-corrosion penalty | Lean `alPenalty_mono`; runtime pins | L3 |
| 11 | Ranking/weighting | Lean `weightvec_mono`; weight sum pins | L3 (partial) |

No claim was at L4 at baseline: there was no generic all-theorem axiom
report gate, no single runtime bridge covering exact rational boundaries plus
randomized float bounds, no per-gate mutation harness for the runtime bridge,
and no dedicated clean-room mission for the export/bridge pair.

## Unresolved gaps at baseline

1. No generic multi-theorem `#print axioms` audit in QED; export checking was
   name-list based rather than declaration-discovery based.
2. No P0 contract map tying runtime functions, Lean definitions, theorems,
   axioms, bridge tests, and missions together.
3. Runtime bridge missing exact rational checks, randomized float-bound checks,
   Lean exact-instantiation probe, and mutation tests per P0 gate.
4. No standalone `AureliusExport.lean` export gate mission.
5. No dedicated runtime bridge or clean-room mission for Aurelius.
6. Tether config used `opencode-go/muse-spark-1.3-contributor`; required model
   is `opencode-go/deepseek-v4.1-flash`, and resolved adapter/model was not
   explicitly recorded in mission logs.
7. One pre-existing ProjectAurelius test failure (`test_brics_pair_order...`)
   made the full pytest gate red.
8. `xtermClip` default cross terms never exceed +/-2, so only targeted subset
   checks can distinguish the clip; bridge now covers those subsets.

## Proposed priority order

1. Vertical slice: make `oodClamp` L4 end to end (Lean theorem + axiom report +
   exact/rational/randomized/Lean-evaluated bridge + mutation + Tether mission).
2. QED generic multi-theorem axiom audit + standalone export checker + tests
   and artifact guarding.
3. Tether missions (`aurelius-export-gate`, `aurelius-runtime-bridge`,
   `aurelius-cleanroom`, `qed-multi-axiom-gate`) on the required adapter/model.
4. Replicate runtime bridge + mutation coverage across all P0 contracts.
5. Fix the stale dedupe test without weakening the legacy-seed mutant pin.
6. Publish global certificate with before/after objective and remaining gaps.
