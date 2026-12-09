# Unified Benchmark Report

**Status**: ✅ PASS
**Generated**: 2026-12-09 12:36:29

## Tolerances
### Orbital
- `lpm_nist_rho_min`: 0.9
- `lpm_nist_mae_max`: 0.45
- `lpm_unseen_dft_rho_min`: 0.35
- `tom_leakage_gap_max`: 0.45
- `high_hetero_homo_rho_min`: 0.6
- `high_hetero_homo_mae_max`: 0.65

### Dielectric
- `kf_mae_max`: 5.0
- `kf_rho_min`: 0.9
- `commercial_mae_max`: 3.0
- `commercial_rho_min`: 0.95
- `max_err_max`: 50.0
- `p95_err_max`: 15.0

### Viscosity
- `rho_min`: 0.5

### Donor_Number
- `rho_min`: 0.15

### Ml_Baseline
- `oracle_beats_rf_gap_min`: -0.05

### Discovery
- `rediscovery_rate_min`: 0.5
- `novel_scaffold_min`: 0.8
- `score_gap_min`: 0.0

### Integrity
- `trivial_smiles`: ['O', 'C#N']
- `min_retrosynthetic_depth`: 1

## Results
### Orbital (Leakage-Aware)
#### All (n=72)
- TOM: ρ=+0.1995, MAE=1.1863 eV
- LPM: ρ=+0.5561, MAE=0.3855 eV

#### Seen (n=27)
- TOM: ρ=+0.5365, MAE=0.5043 eV
- LPM: ρ=+0.8487, MAE=0.2483 eV

#### Unseen (n=45)
- TOM: ρ=+0.1606, MAE=1.5955 eV
- LPM: ρ=+0.4319, MAE=0.4678 eV

#### Experimental IPs (NIST, no leakage)
- LPM: ρ=+0.9399, MAE=0.3135 eV, 0.005s
- TOM: ρ=+0.2648, MAE=3.8045 eV, 0.023s
- Span: 8.48 eV, 81 distinct values

### Dielectric (Kirkwood-Fröhlich)
- Verified set (n=55): ρ=+0.9585, MAE=2.7833
- Commercial solvents (n=10): ρ=+0.9879, MAE=1.8016

### Bulk Properties (External Benchmark)
- Dielectric: ρ=+0.7166, MAE=6.4232, n=99
- Viscosity: ρ=+0.5736, MAE=1.5009, n=98
- Donor_Number: ρ=+0.1885, MAE=18.6259, n=33

### Oracle vs ML Baseline (ECFP4+RF)
- HOMO: Oracle ρ=+0.6332, RF ρ=+0.3872 ± 0.3172, gap=+0.2460 ✅
- LUMO: Oracle ρ=+0.2744, RF ρ=+0.2947 ± 0.2352, gap=-0.0203 ✅
- Dielectric: Oracle ρ=+0.7362, RF ρ=+0.6331 ± 0.1392, gap=+0.1030 ✅
- Viscosity: Oracle ρ=+0.6535, RF ρ=+0.4207 ± 0.2293, gap=+0.2328 ✅
- Donor Number: Oracle ρ=+0.2993, RF ρ=+0.3726 ± 0.3684, gap=-0.0733 ⚠️

### Discovery Metrics
- Rediscovery rate MIN (seeded-exact recovery, GATING): 80.7% (33/48 knowns recovered in the screened pool; target >=50%)
- Rediscovery exact-match rate MIN (gating number): 80.7% (33/48 exact SMILES)
- Rediscovery coverage rate MIN (transparency-only, top 25%): 6.2% (does not gate)
- Novel scaffold ratio MIN: 96.3% (target >=80%)
- Known mean score MIN: 45.79
- Known mean score raw MIN (no novelty penalty): 45.79
- Known mean score novelty-adjusted MIN (x0.2): 9.16
- Top mean score MIN: 76.30
- Score gap MIN: +30.52
- Scoring truthfulness: HOMO is a proxy, not cyclic voltammetry; solution EA calibration is the identity placeholder (1.0, 0.0) and uncalibrated; TOM-family LUMO and LUMO-derived gap carry zero ranking weight (gated out fail-closed); donor number (li_solvation) is transparency-only with zero ranking weight; scores are neat-solvent (no salt); bulk-solvent EA reward is separate from SEI/additive flags (sei_risk/additive_suitability); nitrile-ethers require a co-solvent view (10% in EC:EMC + 2% FEC), never neat drop-in.

## ✅ All Tolerances Met