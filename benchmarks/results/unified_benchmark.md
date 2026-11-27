# Unified Benchmark Report

**Status**: ❌ FAIL
**Generated**: 2026-11-26 21:33:37

## Tolerances
### Orbital
- `lpm_nist_rho_min`: 0.9
- `lpm_nist_mae_max`: 0.45
- `lpm_unseen_dft_rho_min`: 0.35
- `tom_leakage_gap_max`: 0.45
- `tom_lumo_unseen_rho_min`: 0.05
- `tom_lumo_unseen_mae_max`: 1.2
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
- TOM: ρ=+0.2648, MAE=3.8045 eV, 0.024s
- Span: 8.48 eV, 81 distinct values

### Dielectric (Kirkwood-Fröhlich)
- Verified set (n=55): ρ=+0.9340, MAE=3.2584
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
- Rediscovery coverage rate MIN (transparency-only, top 25%): 2.1% (does not gate)
- Novel scaffold ratio MIN: 96.3% (target >=80%)
- Known mean score MIN: 48.39
- Top mean score MIN: 83.14
- Score gap MIN: +34.75

## ❌ CI Failures
- mixture-math pin failures: ["synergy_defined requires binary blend, got 3 for ['C1COC(=O)O1', 'O=C1OCCO1', 'CC#N']"]