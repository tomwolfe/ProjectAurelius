"""Timing harness: one full DiscoveryLoop benchmark at fixed seeds/budgets.

Phase 0/2 evidence. Measures per-seed wall-clock for discovery_benchmark
(seed fixed, n_generations=5, batch_size=50) and prints a per-stage table.
Scores are printed alongside so bit-identity across runs can be checked.
"""
import json
import sys
import time

sys.path.insert(0, ".")

from benchmarks.benchmark_unified import discovery_benchmark

SEEDS = [42, 123, 7, 2024, 99]

rows = []
for seed in SEEDS:
    t0 = time.perf_counter()
    r = discovery_benchmark(seed=seed, n_generations=5, batch_size=50)
    dt = time.perf_counter() - t0
    rows.append(
        {
            "seed": seed,
            "wall_s": round(dt, 3),
            "novel": r["novel_scaffold_ratio"],
            "redisc_exact": r["rediscovery_exact_rate"],
            "gap": r["score_gap"],
            "screened": r["screened_count"],
            "top1": r["top50_canonical_smiles"][0] if r["top50_canonical_smiles"] else None,
        }
    )
    print(
        f"seed={seed} wall_s={dt:.3f} novel={r['novel_scaffold_ratio']:.4f} "
        f"redisc={r['rediscovery_exact_rate']:.4f} gap={r['score_gap']:.2f} "
        f"screened={r['screened_count']}",
        flush=True,
    )

total = sum(r["wall_s"] for r in rows)
print(f"TOTAL wall_s={total:.3f} mean_per_seed={total / len(rows):.3f}")
print(json.dumps(rows))
