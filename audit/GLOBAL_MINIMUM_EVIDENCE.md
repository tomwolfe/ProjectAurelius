# ProjectAurelius Bounded Global-Minimum Evidence Package

Generated: 2026-12-18T20:22:48.081938+00:00
Required model: `opencode-go/deepseek-v4.1-flash`

## Scope statement

This package separates **formally proven invariants** from **statistically supported empirical claims** and **remaining gaps/risks**. The only global-minimum claim is bounded to the explicit finite search space S recorded in the search certification; no claim is made about chemical space outside S.

## Repository SHAs

| Repo | HEAD | Dirty |
|---|---|---|
| DRIFT | `5e93bb56bb7f2ac16e944fb3650122ba03bba6e9` | False |
| Emergentia | `d89e8022798511ebaf64b082dd38e94d340417fd` | False |
| QED | `96c7cccae7fa884f25ebd5cb5d7fac3093820c71` | False |
| tether | `364a0ba93a6bd6928855ef7f1bfa6187f1c41ffa` | False |
| VeriTrial | `3cf68e62715ebe849eac462a3d2b87fef9ce17a7` | False |
| ProjectAurelius | `797163ddba6a59974ca9972ff4d31c631ba5bb7f` | False |

## Frozen protocol and split hashes

- Protocol file: `audit/frozen_protocol.json` sha256 `4b9bafdff7da6eb96109866e29badf95ca5b8f895ffe95964cf55b01fa1a9217`
- Protocol check: `FROZEN PROTOCOL OK protocol_sha256=4b9bafdff7da6eb96109866e29badf95ca5b8f895ffe95964cf55b01fa1a9217`
- Required model: `opencode-go/deepseek-v4.1-flash`

| Task | n | holdout | locked split sha256 | scaffold split sha256 |
|---|---|---|---|---|
| dielectric_kf | 55 | 11 | `2b365d9f4c0367cba3575f5afc234d8cb3a3c590e2fc9ada554d727c7c4b4a3f` | `710c29630c6631ed47b9767701e022e90c83758e836c60177849129b306e6194` |
| homo_xtb_lpm | 231 | 46 | `c679f585717aff4234a789dd2e2216a267d97275b476d4bb925bd4d6289d5a37` | `ae9d3dde63e27ad287a5a5bd4db8238b2ddab5c6c47a0acd2449944760c2d7a8` |
| ionization_lpm | 88 | 17 | `a50e1c94707c556c63885002e5a1c45eac573ffb58e7b2456441b425007e71ae` | `3b4c627b563c0c9d804ee6ef5244563fb56463a4016049a167f2d1e0693c5e48` |
| lumo_xtb_tom | 231 | 46 | `2a9156466c5db538067141604995ff39edeed6f925cfbf700df9472654667f6b` | `f19a963facd98a28eef4e9b89fb22b4d3880205701a725ad7cf85284a58f3bdc` |

Excluded provenance-confounded targets: external_property_benchmark.json::homo_eV, external_property_benchmark.json::lumo_eV, external_property_benchmark.json::dielectric_constant, external_property_benchmark.json::viscosity_cP, external_property_benchmark.json::donor_number, orbital_calibration.json::homo_eV, orbital_calibration.json::lumo_eV.

## Oracle evidence on locked holdout

| Task | n | MAE | MAE 95% CI | Spearman | Conformal coverage | ECE | Top-k enrich | Regret | Primary baseline | Baseline MAE | Perm p | Conformal gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dielectric_kf | 11 | 4.6287 | [1.9539, 7.9652] | +0.909 | 0.818 | 0.227 | 0.667 | 0.055 | ecfp4_rf | 15.8851 | 0.0025 | True |
| homo_xtb_lpm | 46 | 0.2110 | [0.1625, 0.2652] | +0.744 | 0.935 | 0.035 | 0.583 | 0.027 | ecfp4_rf | 0.1695 | 0.3766 | True |
| ionization_lpm | 17 | 0.3869 | [0.2434, 0.5550] | +0.888 | 0.882 | 0.088 | 0.800 | 0.033 | ecfp4_rf | 0.8453 | 0.0025 | True |
| lumo_xtb_tom | 46 | 0.7318 | [0.5579, 0.9122] | +0.434 | 1.000 | 0.100 | 0.500 | 0.141 | ecfp4_rf | 0.1019 | 1.0000 | True |

Scaffold-disjoint and quarantine-sensitivity controls per task:

| Task | scaffold n | scaffold MAE | delta MAE | quarantine excluded | filtered conclusion same |
|---|---|---|---|---|---|
| dielectric_kf | 11 | 2.7328 | -1.8959 | 0 | True |
| homo_xtb_lpm | 46 | 0.1760 | -0.0350 | 1 | True |
| ionization_lpm | 17 | 0.2786 | -0.1082 | 0 | True |
| lumo_xtb_tom | 46 | 0.7168 | -0.0150 | 0 | True |

## OOD detection and damping

- OOD detection method: `distributional_ensemble_z_novelty` (Mean of three train-fitted standardized novelty components: descriptor radial distance, delta-corrected HOMO prediction, and TOM HOMO prediction. Fit on calibration/train only; no labels or locked-holdout fitting.)
- OOD detection AUROC (ensemble novelty, gate >= 0.70): 0.734 CI95 [0.606618285901842, 0.8524140211640212] perm p=0.000999000999000999 (gate: True)
- Legacy OOD AUROC (1 - max similarity, not the gate): 0.411 CI95 [0.2567233084271444, 0.5667171717171716]
- OOD mean confidence vs in-domain: 0.7362 vs 0.6563
- OOD damping shrink ratio (damped/raw |delta|): 0.7703 CI95 [0.7018840169821217, 0.8339008118156164]
- In-domain holdout MAE: raw base 0.2110 CI95 [0.1598181163851174, 0.265370297443983], damped 0.1703 CI95 [0.12043580598931566, 0.22548970503925514], undamped 0.1549
- Damped-minus-raw MAE CI95: [-0.05423058201654984, -0.02663074131290994] (non-degradation: True)

## HOMO/LUMO oracle gap options (frozen protocol, all seeds)

- Train-only CV winner: `rf_primary_physics_augmented` (mean CV MAE {'current_oracle': 0.5081805432347493, 'physics_prior_plus_residual': 0.15404430883193415, 'rf_primary_ecfp4': 0.15985927222972957, 'rf_primary_physics_augmented': 0.12119606486486498})
- Decision: `narrowed_claim`; runtime scoring changed=False; claim narrowed=True
- Narrowed claim: HOMO/LUMO oracle absolute-accuracy superiority over ECFP4+RF is NOT claimed. The frozen-protocol residual baseline-edge gaps remain reported with severity.
- Seeds: [42, 7, 123, 2024, 99]
  - homo_xtb_lpm/locked: current oracle MAE 0.2110; ECFP4+RF(seed42) 0.1695; RF physics-augmented mean 0.1196 (std 0.0016); physics+residual mean 0.1269 (std 0.0000)
  - homo_xtb_lpm/scaffold_disjoint: current oracle MAE 0.1760; ECFP4+RF(seed42) 0.1622; RF physics-augmented mean 0.0954 (std 0.0007); physics+residual mean 0.1100 (std 0.0000)
  - lumo_xtb_tom/locked: current oracle MAE 0.7318; ECFP4+RF(seed42) 0.1019; RF physics-augmented mean 0.0914 (std 0.0014); physics+residual mean 0.1502 (std 0.0000)
    - adverse seed(s) for physics+residual: [42, 7, 123, 2024, 99]
  - lumo_xtb_tom/scaffold_disjoint: current oracle MAE 0.7168; ECFP4+RF(seed42) 0.1399; RF physics-augmented mean 0.1039 (std 0.0033); physics+residual mean 0.1873 (std 0.0000)
    - adverse seed(s) for physics+residual: [42, 7, 123, 2024, 99]

## Closed-loop decision evidence (20 pre-registered scaffold-disjoint seeds)

Production `FeedbackController` refit path used: True

| Budget | top-k edge (mean +/- std) | top-k p | regret edge | regret p | discovery yield edge | yield p | seeds won (top-k) |
|---|---|---|---|---|---|---|---|
| 10 | +0.405 +/- 0.112 | 3.834e-05 | +0.155 | 9.537e-07 | +0.405 | 3.834e-05 | 20/20 |
| 20 | +0.370 +/- 0.127 | 4.993e-05 | +0.156 | 9.537e-07 | +0.365 | 5.373e-05 | 19/20 |
| 40 | +0.235 +/- 0.121 | 6.438e-05 | +0.112 | 9.537e-07 | +0.233 | 6.407e-05 | 19/20 |

Decision gate at budget 20: {"criterion": "Wilcoxon paired p<0.05 on top-k enrichment or regret edge (suggester > random) at budget 20", "pass": true}

Sabotage / noise / poison controls (all recorded, including adverse results):

- combined_sabotage / random: baseline MAE 0.1890 -> final 0.3189 (delta +0.1300), successful/attempted 33/60
- combined_sabotage / suggester: baseline MAE 0.1890 -> final 0.2223 (delta +0.0333), successful/attempted 33/60
- noise_0.1 / random: baseline MAE 0.1890 -> final 0.2123 (delta +0.0234), successful/attempted 40/60
- noise_0.1 / suggester: baseline MAE 0.1890 -> final 0.1984 (delta +0.0094), successful/attempted 40/60
- noise_0.3 / random: baseline MAE 0.1890 -> final 0.2172 (delta +0.0282), successful/attempted 40/60
- noise_0.3 / suggester: baseline MAE 0.1890 -> final 0.2056 (delta +0.0167), successful/attempted 40/60
- Poison guard: {"clean_mae": 0.20462469065831665, "guard_fired": true, "guarded_mae": 0.2253842091739115, "mae_inflation": 0.02075951851559485, "n_kept_after_guard": 24, "n_supplied": 40}

## Bounded global-search certification

- Space: n=169, S hash `c6562756a47e03ea348fd854a28e2c64b8e458cf5d13a4e926d8661d3ae09539`
- Objective: benchmark_ea_vs_random._screen_molecule_score (raw-proxy composite, mixture-aware); frozen proxy objective, not a claim about global chemical space
- Constraints: valid RDKit SMILES or valid a|b|fraction mixture with fraction in [0,1]; canonical SMILES unique within S; not in trivial set {'O','C#N'}; >= 2 heavy atoms; objective J finite and > 0
- Exhaustive optimum: 25.4983 at `COC(=O)OC|O=C1OCCO1|0.25`; local basins: 22
- Multi-start/basin-hopping budget plateau: {"from_budget": 100, "material_improvement": false, "plateau_ok": true, "relative_improvement": 0.0008141719251872782, "to_budget": 200}
- Seed divergence Jaccard: {"max": 1.0, "mean": 1.0, "min": 1.0}
- Certified within bounded S: True; single-seed proven: False

## Formal-runtime contracts, mutation, Tether, clean-room

- Lean export gate: 38 theorems, ok=True, violations=[]
- Axioms: ['Classical.choice', 'Quot.sound', 'propext']; zero sorry/admit in source
- Runtime bridge: 15 contracts, ok=True, failures=[]
- Mutation suite: 15/15 killed, kill_rate=1.0, survivors=[]
- QED tests exit=0, run_tests.py exit=0

### Tether missions (pinned model `opencode-go/deepseek-v4.1-flash`)

| Mission | Session | Status | Model | Required model | Review | Path |
|---|---|---|---|---|---|---|
| aurelius-export-gate | `d207eb347b65` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261216-163955-aurelius-export-gate-d207eb34` |
| aurelius-runtime-bridge | `19064aec70d7` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261216-164134-aurelius-runtime-bridge-19064aec` |
| aurelius-cleanroom | `4b494344c342` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261216-164517-aurelius-cleanroom-4b494344` |
| qed-multi-axiom-gate | `0fd2bceac7b2` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261216-172206-qed-multi-axiom-gate-0fd2bcea` |
| aurelius-global-minimum-final-gate | `ec4030834848` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261217-172834-aurelius-global-minimum-final-gate-ec403083` |
| phase1-six-repo-ledger | `c5bfe4e5c5e9` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261218-115232-phase1-six-repo-ledger-c5bfe4e5` |
| phase2-aurelius-empirical | `1118070952c0` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261218-121142-phase2-aurelius-empirical-11180709` |
| phase3-qed-exact-semantics | `b9c686763d65` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261218-121404-phase3-qed-exact-semantics-b9c68676` |
| antigaming-fault-injection | `495c520f15f1` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261218-123124-antigaming-fault-injection-495c520f` |
| aurelius-global-minimum-final-gate | `8ef1930d1a9d` | success | opencode-go/deepseek-v4.1-flash | opencode-go/deepseek-v4.1-flash | approve | `/Users/tom/Documents/apps/tether/.tether/sessions/20261218-125444-aurelius-global-minimum-final-gate-8ef1930d` |

### Clean-room release gate

- Clean-room tested SHAs: {"ProjectAurelius": "7ac472487611634b8d6681c59899e13dd49fd058", "QED": "7d3594cbc035c993a14fb3c6fad6f8a84f3f6595", "tether": "07a49ed566eec57363b5f5af0cd685923a5ca9cb"}
- Environment: {'base_dir': '/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy', 'fresh_venv': '/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv', 'install': 'pip install --no-build-isolation --no-deps -q -e <project> (offline; deps from system site-packages)', 'python': 'Python 3.14.4', 'qed_lake_env': 'copied from parent QED/.lake into fresh clone (pinned Lean 4.33.0 Mathlib build cache; .lean sources from fresh git clone)', 'system_site_packages': True}
- Overall ok: True
  - `/Users/tom/Documents/apps/ProjectAurelius/venv/bin/python -m venv --system-site-packages /var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python -m pip install --no-build-isolation --no-deps -q -e /var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python -m pip install --no-build-isolation --no-deps -q -e /var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/tether` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python benchmarks/frozen_protocol.py --check` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python benchmarks/audit_benchmark_integrity.py` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python benchmarks/audit_label_confound.py` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python scripts/check_aurelius_runtime_equivalence.py` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python scripts/check_aurelius_runtime_equivalence.py --mutation-suite` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python -m pytest -m not slow -q --no-cov` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/ProjectAurelius)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python scripts/check_aurelius_export.py` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/QED)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python -m pytest test_axiom_audit.py -q --no-cov` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/QED)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python run_tests.py` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/QED)
  - `/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/venv/bin/python -m pytest tests/test_model_pin.py tests/test_core.py -q --no-cov` exit=0 (/var/folders/02/4rz8kd3n3m76nh_6gnwyhq340000gn/T/aurelius_cleanroom_qbr2isqy/tether)

## Proven invariants versus empirical support versus gaps

**Formally proven invariants (Lean/QED + runtime bridge + mutation):**
- 15 P0 contracts have Lean definitions/theorems compiled with axiom reports limited to {propext, Classical.choice, Quot.sound}, zero sorry/admit; runtime bridge matches Python and all 15/15 mutants are killed.
- Lean theorems constrain oodClamp in [0.75,1], alPen factor <=1, dampFactor in [0,1], conformal discount in [0.5,1], GC cross-term clip in [-2,2], synergy bounds, weight vector monotonicity, scoreW multi-component coordinate monotonicity, tier1Pass soundness+completeness+boundary rejection, topKEnrich in [0,1], and regret non-negativity/monotonicity.
- Bounded search-space certificate: exhaustive enumeration of finite S (n=169) gives optimum 25.4983; multi-start/basin-hopping reaches it on all seeds at max budget and budget plateau_ok=True. This is proven only within S.

**Statistically supported empirical claims (frozen protocol):**
- Closed-loop acquisition on clean xTB HOMO target over 20 pre-registered scaffold-disjoint seeds beats random at budget 20 on top-k enrichment (edge +0.370, Wilcoxon p=4.993e-05) and regret (edge +0.156, p=9.537e-07); decision gate pass=True.
- dielectric_kf: locked-holdout n=11, MAE=4.6287, Spearman=+0.909, conformal coverage=0.818, ECE=0.227, conformal gate=True; all pre-registered seeds/controls reported.
- homo_xtb_lpm: locked-holdout n=46, MAE=0.2110, Spearman=+0.744, conformal coverage=0.935, ECE=0.035, conformal gate=True; all pre-registered seeds/controls reported.
- ionization_lpm: locked-holdout n=17, MAE=0.3869, Spearman=+0.888, conformal coverage=0.882, ECE=0.088, conformal gate=True; all pre-registered seeds/controls reported.
- lumo_xtb_tom: locked-holdout n=46, MAE=0.7318, Spearman=+0.434, conformal coverage=1.000, ECE=0.100, conformal gate=True; all pre-registered seeds/controls reported.
- OOD damping shrinks OOD correction magnitude (ratio 0.770, CI95 [0.7018840169821217, 0.8339008118156164]) and does not degrade in-domain MAE (True, diff CI95 [-0.05423058201654984, -0.02663074131290994]); OOD detection via distributional ensemble novelty AUROC 0.734472049689441 (CI95 [0.606618285901842, 0.8524140211640212], permutation p=0.000999000999000999; gate pass=True); legacy 1-max-similarity AUROC 0.411 reported as control.
- HOMO/LUMO gap options were evaluated on locked and scaffold-disjoint splits across all seeds with permutation tests; train-only CV selected physics-augmented RF-primary, and the claim was narrowed rather than introducing an unformalized runtime scoring claim. See audit/oracle_gap_options.json for all seeds and adverse results.

**Remaining gaps and unresolved risks:**
- [oracle_does_not_beat_primary_baseline] BASELINE_EDGE_homo_xtb_lpm: Oracle MAE 0.2110 vs ecfp4_rf MAE 0.1695; permutation improvement p=0.3766. Claim narrowed (absolute-accuracy superiority not claimed); RF-primary/physics-residual options and all seeds reported in audit/oracle_gap_options.json.
- [oracle_does_not_beat_primary_baseline] BASELINE_EDGE_lumo_xtb_tom: Oracle MAE 0.7318 vs ecfp4_rf MAE 0.1019; permutation improvement p=1.0000. Claim narrowed (absolute-accuracy superiority not claimed); RF-primary/physics-residual options and all seeds reported in audit/oracle_gap_options.json.
- [holdout_mae_did_not_improve] SABOTAGE_combined_sabotage_random: Under combined_sabotage the random arm changed holdout MAE by +0.1300 eV (baseline 0.1890 -> 0.3189); recorded as a non-significant/adverse pre-registered run, not hidden.
- [holdout_mae_did_not_improve] SABOTAGE_combined_sabotage_suggester: Under combined_sabotage the suggester arm changed holdout MAE by +0.0333 eV (baseline 0.1890 -> 0.2223); recorded as a non-significant/adverse pre-registered run, not hidden.
- [holdout_mae_did_not_improve] SABOTAGE_noise_0.1_random: Under noise_0.1 the random arm changed holdout MAE by +0.0234 eV (baseline 0.1890 -> 0.2123); recorded as a non-significant/adverse pre-registered run, not hidden.
- [holdout_mae_did_not_improve] SABOTAGE_noise_0.1_suggester: Under noise_0.1 the suggester arm changed holdout MAE by +0.0094 eV (baseline 0.1890 -> 0.1984); recorded as a non-significant/adverse pre-registered run, not hidden.
- [holdout_mae_did_not_improve] SABOTAGE_noise_0.3_random: Under noise_0.3 the random arm changed holdout MAE by +0.0282 eV (baseline 0.1890 -> 0.2172); recorded as a non-significant/adverse pre-registered run, not hidden.
- [holdout_mae_did_not_improve] SABOTAGE_noise_0.3_suggester: Under noise_0.3 the suggester arm changed holdout MAE by +0.0167 eV (baseline 0.1890 -> 0.2056); recorded as a non-significant/adverse pre-registered run, not hidden.
- [partial_protection] POISON_GUARD_RESIDUAL: Poison guard fired (kept 24/40) but guarded MAE still inflated +0.0208 eV over clean.
- [disclosed_caveat] HISTORICAL_MODEL_FITTING: Locked holdout prevents future tuning but some fixed oracle constants were fitted before this protocol; historical fitting is not claimed as freshly held-out fitting.
- [scope_limit] BOUNDED_SEARCH_SCOPE: Global-minimum certification applies only to the finite S of size 169 with hash c6562756a47e03ea; no claim is made outside S.
- [statistical_uncertainty] SMALL_HOLDOUT_SIZES: Some locked holdouts are small (dielectric n=11, ionization n=17), so bootstrap CIs are wide; all seeds and CIs are reported.

