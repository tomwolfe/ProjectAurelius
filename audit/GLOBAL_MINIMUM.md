# ProjectAurelius Global Minimum Certificate

Date: 2026-12-16. Control plane: Tether (`opencode` adapter).
Model: `opencode-go/deepseek-v4.1-flash` (also `OPENCODE_MODEL`); verified in every mission
`events.jsonl`, `resolved-adapter.json`, and `report.json`.

## Repository SHAs

| Repository | Baseline | Final component SHA |
|---|---|---|
| DRIFT | `f91eee80930cfe7314f4244ce95dc8386f6fdeb3` | `f91eee80930cfe7314f4244ce95dc8386f6fdeb3` (read-only) |
| Emergentia | `6f7aee45e72a452c049a37c885539e74d8c32fbb` | `6f7aee45e72a452c049a37c885539e74d8c32fbb` (read-only) |
| QED | `486bcd9cc15b07ea1d3f62ee547ef6b8d20d26e5` | `1f4f81e03c95eb2920d851acc6c55b4f61c082ce` |
| tether | `a2bc6baaf3677d4e83bc10d5c9e4365fecf363be` | `6d0ae4781d845941ccf2724343671c5c4fa55ef4` |
| VeriTrial | `cc5d4efe91fbc84894d19e9498775438637525d8` | `cc5d4efe91fbc84894d19e9498775438637525d8` (read-only) |
| ProjectAurelius | `c714724a14acdb83fb0b3161aa3109d79060f724` | `fc2f8092250c9d0593742b5caeb52164d5d2f623` (+ certificate commit) |

## Global objective before / after

`minimize U + lambda*C + mu*R + nu*D`, with `lambda=10, mu=5, nu=2`.

| Term | Before | After |
|---|---|---|
| U (weighted unverified decision-critical claims) | 12.5 | 5.75 |
| C (cross-repo contract violations) | 0 | 0 |
| R (reproducibility failures) | 1 (full pytest red) | 0 |
| D (generated artifact drift) | 0 | 0 |
| **Score** | **17.5** | **5.75** |

## What is at L4

L4 = Lean theorem without sorry + axiom report within allowlist + runtime bridge
(exact rational boundaries, randomized inputs, float error bounds, Lean exact
probe) + clean-room run + mutation test + review.

- `oodClamp` (vertical slice): `ood_penalty_bounds`, exact rational/bounds bridge,
  Lean exact examples, mutation `oodClamp` killed, export gate, clean-room.
- `dampFactor`: `delta_damp_factor_bounds` + `delta_damp_applied_bound`, exact
  rational bridge, Lean exact 1/2 -> 1/5, mutation killed.
- `confDiscount`: `conformal_coverage`, rational/rounding bridge, Lean exact
  discount 1 -> 1/2, mutation killed.
- `xtermClip`: `gc_xterm_bounds`, exact rational subset bridge including the
  positive-sum 1.4 subset that distinguishes the real [-2,2] clip, mutation killed.
- `eaCal`: affine calibration + bounds + monotonicity, exact rational bridge,
  mutation killed.
- `bornCorr`: positivity + dielectric monotonicity, exact rational bridge,
  mutation killed.
- `alPen`: `alPenalty_mono`, runtime trigger/non-trigger and 0.7 factor bridge,
  mutation killed.

Axiom audit: all 17 theorems in `AureliusExport.lean` have a parsed `#print axioms`
report and depend exactly on `[Classical.choice, Quot.sound, propext]`; zero
sorry/sorryAx/admit. Export sha256 `ece11e3e67543048a799ba16c1f4c7542abfac669ff6b81723cebfa904d47f5a`.

Mutation: 12/12 P0-gate mutants killed (kill rate 1.0). Clean-room mission
`135bdb8257c2` succeeded on pinned QED `50c4579`, ProjectAurelius `fc2f809`,
tether `6d0ae47`, with review APPROVE and Lean 4.33.0 pinned by `lean-toolchain`.
All four Tether missions passed with review APPROVE and recorded adapter/model.

## What is below L4 and why

- `scoreW` (scoring components, L3): Lean formalizes generic non-negative
  weighted monotonicity; Gaussian/sigmoid objective transforms are runtime-only.
- `tier1Pass` (tier-1 gate, L3): `tier1_sound` directly unfolds the predicate;
  not independent mathematical evidence (bridge and mutation still fail closed).
- `novelScore` (novelty penalty, L3): constant 0.2 and known<=novel bound are
  pinned, but the full selection path is not bridged to Lean.
- `mixScore` (mixture/synergy, L3): Lean proves bounds (synergy 0..6, cap 100),
  not the exact exp/Margules formula; runtime bridge checks the same bounds.
- `eaSol` (solution calibration identity, L3): Lean `eaSol` models gas+solv sum;
  runtime identity calibration (1.0, 0.0) is pinned at runtime only.
- `wTotal` (ranking/weighting, L3): `weightvec_mono` covers one component;
  seven-weight normalisation is runtime-pinned to sum 1.0 only.

No unresolved gap is a sorry, unapproved axiom, cross-repo violation, dirty-tree
release, or failing gate. Severity list is in `GLOBAL_MINIMUM.json`.

## Next highest-impact action

Formalize the per-objective scoring transforms (Gaussian stability/solvation
shapes and sigmoid transport shapes) in `AureliusExport.lean` and extend the
runtime bridge to evaluate them with exact rational parameters; this closes the
largest remaining U weight (`scoreW`, impact 5) before hardening `tier1Pass`
and `wTotal`.
