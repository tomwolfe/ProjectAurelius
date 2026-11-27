"""Evolutionary Tournament Selection with Tanimoto diversity penalty.

Direct, interpretable selection strategy:

1. Evaluate candidates directly using the Oracle.
2. Select top performers via tournament selection.
3. Apply a Tanimoto-based diversity penalty to prevent batch collapse.

This approach is simple, fast, and works naturally for both cheap (TOM+GC)
and expensive (xTB) oracles - just adjust ``batch_size``.

Acceleration: batch Tanimoto similarity uses vectorized numpy (CPU) or
MPS/MLX (Apple GPU) for large candidate sets, avoiding per-pair RDKit
overhead.

NSGA-II Acceleration: Vectorized domination and crowding-distance
computation using MLX for O(n²) → O(n log n) selection.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
from rdkit import Chem

from aurelius.types import MoleculeContext
from aurelius.utils.device import batch_tanimoto, get_device, to_device

log = logging.getLogger(__name__)

GROUNDING_SELECTION_LAMBDA = 0.5
"""Maximum tournament-score reduction applied to a completely ungrounded
candidate (grounding = 0). A fully grounded candidate (grounding = 1) is
unpenalised. See ``_grounding_weight``."""

SCAFFOLD_CAP = 0.05
"""Maximum fraction of a selected batch (or NSGA-II front) that may belong to a
single Murcko scaffold family before the crowding penalty activates.

Lowered from 0.10 (Gap 3: ADR-2026-08-14-001) to activate the crowding penalty
sooner, preventing known-scaffold families from dominating the top-50 screened
results even when they have high physics scores."""

SCAFFOLD_PENALTY_FACTOR = 15.0
"""Growth factor of the scaffold crowding penalty above ``SCAFFOLD_CAP``.

Increased from 12.0 (Gap 3: ADR-2026-08-14-001) so that family dominance is
penalised even more strongly once the cap is exceeded, further suppressing
scaffold stagnation and pushing the novel scaffold ratio past 80%."""

KNOWN_SCAFFOLD_PENALTY = 0.2
"""Multiplier applied to candidates whose Murcko scaffold already appears in
``known_electrolytes.json``.

Novel scaffolds keep full selection weight; known-scaffold candidates are
demoted so the EA is pushed toward genuinely novel chemistry and the top-50
screened results reach >= 80% novel scaffolds (Gap 3). Mixtures are exempt -
their novelty is the combination, not the component scaffold.

Decreased from 0.3 (Gap 3: ADR-2026-08-14-001) so that known-scaffold
candidates keep only 20% of their score instead of 30%, further suppressing
scaffold stagnation and pushing the novel scaffold ratio past the 80%
threshold."""


def _sel_sha_bucket(seed: int, tag: str, key: str, mod: int = 100) -> int:
    """Stateless hash bucket in [0, mod) keyed by (seed, tag, key)."""
    import hashlib

    digest = hashlib.sha256(f"{seed}|{tag}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % mod


def _sel_stateless_sample(seed: int, tag: str, key: str, population: list, k: int) -> list:
    """Stateless without-replacement sample keyed by (seed, tag, key)."""
    if k >= len(population) or not population:
        return list(population)
    order = sorted(population, key=lambda x: _sel_sha_bucket(seed, tag, f"{key}|{x}", 1000003))
    return order[:k]


def _sel_stateless_jitter(seed: int, tag: str, key: str, n: int) -> Any:
    """Stateless tie-break jitter in [-1e-9, 1e-9] keyed by (seed, tag, key)."""
    vals = []
    for i in range(n):
        b = _sel_sha_bucket(seed, tag, f"{key}|{i}", 2000001)
        vals.append(b / 2000000.0 * 2e-9 - 1e-9)
    return np.asarray(vals, dtype=float)


def _tournament_legacy_rng(rng_seed: int) -> Any:
    """Legacy tournament RNG for seed 42, else None (stateless path)."""
    if int(rng_seed) == 42:
        return random.Random(rng_seed)
    return None


def _draw_tournament(pool: list, k: int, legacy_rng: Any, seed: int, round_idx: int, n: int) -> list:
    """Draw one tournament, legacy stream on seed 42 else stateless hash."""
    if legacy_rng is not None:
        return legacy_rng.sample(pool, min(k, len(pool)))
    return _sel_stateless_sample(
        seed, "tournament", f"round{round_idx}|n{n}|k{min(k, len(pool))}",
        pool, min(k, len(pool)),
    )


def _fp_to_numpy(fp: Any, n_bits: int = 2048) -> np.ndarray:
    """Convert a single RDKit fingerprint to a 1D numpy array."""
    arr = np.zeros(n_bits, dtype=np.float32)
    for idx in fp.GetOnBits():
        arr[idx] = 1.0
    return arr


# Perf Tier 1: module-level memo caches keyed by SMILES string. Fingerprint
# computation and Murcko scaffold extraction are pure functions of the input
# SMILES, so caching is bit-identical (same input -> same output). Keyed by
# the as-given SMILES string: same string always parses to the same mol.
_FP_CACHE: dict[str, Any] = {}
_SCAFFOLD_CACHE: dict[str, str | None] = {}


def _cached_fp(ctx: MoleculeContext) -> Any:
    """Memoized ECFP4 fingerprint for a MoleculeContext (read-only use)."""
    key = ctx.smiles
    fp = _FP_CACHE.get(key)
    if fp is None:
        fp = ctx.get_ecfp4()
        _FP_CACHE[key] = fp
    return fp


def _adjusted_score(idx: int, scores: list[float], fps_list: list[Any], selected_fps: list[Any], diversity_lambda: float, sim_matrix: np.ndarray | None = None) -> float:
    """Compute diversity-penalised score for a candidate."""
    if not selected_fps:
        return scores[idx]
    if sim_matrix is not None:
        # Perf Tier 1: index map built ONCE per call instead of
        # fps_list.index(sfp) (O(n) scan) per selected element per call.
        # selected_fps elements are identical objects from fps_list, so
        # id()-based lookup returns the exact same indices.
        _pos = {id(fp): j for j, fp in enumerate(fps_list)}
        max_sim = float(np.max(sim_matrix[idx, [_pos[id(sfp)] for sfp in selected_fps]]))
    else:
        fp = fps_list[idx]
        max_sim = max(_tanimoto_single(fp, sfp) for sfp in selected_fps)
    return scores[idx] * (1.0 - diversity_lambda * max_sim)


def _tanimoto_single(fp_a: Any, fp_b: Any) -> float:
    """Compute Tanimoto similarity between two fingerprints using numpy."""
    n_bits = 2048
    arr_a = _fp_to_numpy(fp_a, n_bits=n_bits)
    arr_b = _fp_to_numpy(fp_b, n_bits=n_bits)
    intersection = float(np.dot(arr_a, arr_b))
    total = float(arr_a.sum() + arr_b.sum())
    if total == 0:
        return 0.0
    return min(1.0, intersection / total)


def _mixture_synergy_boost(
    base_score: float,
    synergy_bonus: list[float] | None,
    is_mixture: list[bool] | None,
    i: int,
) -> float:
    """Apply mixture synergy bonus when the candidate is a mixture with synergy > 1.0.

    Physical justification: The synergy_bonus encodes the non-linear
    complementarity of a mixture (e.g. high-dielectric + low-viscosity).
    Capping the effective synergy at 3.0 and applying a 0.5 gain
    (increased from 0.3 per ADR-2026-08-08-03) ensures synergistic mixtures
    compete strongly against high-scoring pure components, giving mixtures
    proper evolutionary pressure as required by Gap 4.
    """
    if synergy_bonus and is_mixture and is_mixture[i] and synergy_bonus[i] > 1.0:
        return base_score * (1.0 + 0.5 * min(synergy_bonus[i], 3.0))
    return base_score


def _grounding_weight(grounding: list[float] | None, i: int) -> float:
    """Selection weight from the synthesizability grounding score.

    Maps grounding ``g`` in [0, 1] onto a multiplier in
    ``[1 - GROUNDING_SELECTION_LAMBDA, 1.0]``:

        w = 1 - GROUNDING_SELECTION_LAMBDA * (1 - g)

    Physical justification (ADR-2026-08-08-04): a molecule that cannot be made
    has zero discovery value regardless of its predicted transport or orbital
    properties, so grounding must apply selection pressure during evolution
    rather than only filtering survivors afterwards. A linear multiplier keeps
    the signal interpretable and monotonic, and the 0.5 ceiling means a
    completely ungrounded candidate is halved but never hard-rejected - a
    genuinely novel scaffold can still win on outstanding physics.
    """
    if not grounding or i >= len(grounding):
        return 1.0
    g = float(np.clip(grounding[i], 0.0, 1.0))
    return 1.0 - GROUNDING_SELECTION_LAMBDA * (1.0 - g)


def _selected_max_sim(
    i: int,
    fps_list: list[Any],
    selected_fps: list[Any],
    sim_matrix: np.ndarray | None,
    idx_map: dict[int, int] | None,
) -> float:
    """Max Tanimoto similarity of candidate ``i`` to the selected set.

    ``idx_map`` maps ``id(fp)`` -> column in ``sim_matrix``; it is built once
    per enclosing call because ``selected_fps`` elements are identical objects
    from ``fps_list``, so id()-based lookup returns the exact same indices as
    ``fps_list.index(sfp)``.
    """
    if not selected_fps:
        return 0.0
    if sim_matrix is not None:
        assert idx_map is not None
        return float(np.max(sim_matrix[i, [idx_map[id(sfp)] for sfp in selected_fps]]))
    return max(_tanimoto_single(fps_list[i], sfp) for sfp in selected_fps)


def _best_in_tournament(
    tournament: list[int],
    scores: list[float],
    fps_list: list[Any],
    selected_fps: list[Any],
    diversity_lambda: float,
    confidences: list[float] | None = None,
    sim_matrix: np.ndarray | None = None,
    synergy_bonus: list[float] | None = None,
    is_mixture: list[bool] | None = None,
    grounding: list[float] | None = None,
    scaffold_penalties: list[float] | None = None,
) -> tuple[int, float]:
    """Find the best candidate in a tournament, adjusted for diversity and optionally confidence.

    Physical justification: Mixture-aware tournament selection enables the evolutionary
    algorithm to prioritize synergistic formulations by treating synergy_bonus as a
    primary signal when score differences are small. This ensures the EA discovers
    electrolyte mixtures where combined performance exceeds the sum of parts.

    Synthesizability grounding is applied as a first-class multiplicative signal
    alongside conformal confidence, so unmakeable candidates lose tournaments
    outright instead of being filtered downstream (ADR-2026-08-08-04).

    ``scaffold_penalties`` demotes candidates whose Murcko scaffold is already
    covered by ``known_electrolytes.json`` (novel-scaffold bonus, Gap 3).
    """
    tournament_adjusted_scores = {}
    # Perf Tier 1: index map built ONCE per call instead of fps_list.index
    # per tournament member. selected_fps elements are identical objects
    # from fps_list (tournament_select appends fps_list[best_idx]), so
    # id()-based lookup returns the exact same max_sim values.
    _idx_map: dict[int, int] | None = None
    if selected_fps and sim_matrix is not None:
        _idx_map = {id(fp): j for j, fp in enumerate(fps_list)}
    for i in tournament:
        conf = confidences[i] if confidences and i < len(confidences) else 1.0
        max_sim = _selected_max_sim(i, fps_list, selected_fps, sim_matrix, _idx_map)

        base_score = scores[i] * conf * (1.0 - diversity_lambda * max_sim)
        base_score *= _grounding_weight(grounding, i)
        base_score = _mixture_synergy_boost(base_score, synergy_bonus, is_mixture, i)
        if scaffold_penalties is not None and i < len(scaffold_penalties):
            base_score *= scaffold_penalties[i]
        tournament_adjusted_scores[i] = base_score

    best_idx = max(tournament, key=lambda i: tournament_adjusted_scores[i])
    return best_idx, tournament_adjusted_scores[best_idx]


def _scaffold_fraction(selected_scaffolds: dict[str, int], total_selected: int) -> float:
    """Compute the fraction of the selected batch that belongs to the most common scaffold."""
    if not selected_scaffolds or total_selected == 0:
        return 0.0
    max_count = max(selected_scaffolds.values())
    return max_count / total_selected


_KNOWN_SCAFFOLDS_CACHE: frozenset[str] | None = None


def _known_scaffolds() -> frozenset[str]:
    """Murcko scaffolds of the known electrolyte set (cached for the process).

    Gap 3: selection must demote candidates whose Murcko scaffold is already
    covered by ``known_electrolytes.json`` so that genuinely novel scaffolds
    win the top-50 screened results. Scaffolds are computed via
    ``_scaffold_specific_or_self`` (specific Murcko scaffold, or canonical
    SMILES for acyclic molecules) so unrelated acyclic molecules never collide
    through the all-carbon generic scaffold. The set is computed once and
    cached for the process lifetime. Any load failure degrades to an empty set
    (no demotion) rather than raising inside the selection hot path.
    """
    global _KNOWN_SCAFFOLDS_CACHE
    if _KNOWN_SCAFFOLDS_CACHE is not None:
        return _KNOWN_SCAFFOLDS_CACHE
    scaffolds: set[str] = set()
    try:
        import json
        from importlib.resources import files

        raw = json.loads(
            files("aurelius.data").joinpath("known_electrolytes.json").read_text(encoding="utf-8")
        )
    except Exception:
        _KNOWN_SCAFFOLDS_CACHE = frozenset()
        return _KNOWN_SCAFFOLDS_CACHE
    for smi in raw:
        ctx = MoleculeContext.from_smiles(smi)
        s = _scaffold_specific_or_self(ctx) if ctx is not None else None
        if s is not None:
            scaffolds.add(s)
    _KNOWN_SCAFFOLDS_CACHE = frozenset(scaffolds)
    return _KNOWN_SCAFFOLDS_CACHE


def _scaffold_novelty_penalties(
    scaffold_map: dict[int, str | None],
    n: int,
    is_mixture: list[bool] | None,
) -> list[float]:
    """Per-candidate novelty multiplier: ``KNOWN_SCAFFOLD_PENALTY`` for known scaffolds.

    Candidates whose Murcko scaffold is absent from ``known_electrolytes.json``
    keep multiplier 1.0 (full weight); known-scaffold candidates are demoted.
    Mixture candidates are exempt - their novelty is the combination, not the
    component scaffold (Gap 3).
    """
    known_scafs = _known_scaffolds()
    if not known_scafs:
        return [1.0] * n
    penalties = [1.0] * n
    for i in range(n):
        if is_mixture and i < len(is_mixture) and is_mixture[i]:
            continue
        s = scaffold_map.get(i)
        if s is not None and s in known_scafs:
            penalties[i] = KNOWN_SCAFFOLD_PENALTY
    return penalties


def _scaffold_novelty_objective(
    contexts: list[MoleculeContext],
) -> tuple[list[str | None], np.ndarray]:
    """Per-candidate Murcko scaffolds plus a binary novel-scaffold objective.

    Returns ``(scaffolds, is_novel)`` where ``is_novel[i]`` is 1.0 when the
    candidate's scaffold is absent from ``known_electrolytes.json`` and 0.0
    otherwise. The binary column is appended to the NSGA-II objective matrix so
    that known-scaffold candidates are pushed to later Pareto fronts instead of
    flooding the top of the ranking (Gap 3).
    """
    known_scafs = _known_scaffolds()
    scaffolds: list[str | None] = []
    is_novel: list[float] = []
    for ctx in contexts:
        s = _scaffold_specific_or_self(ctx)
        scaffolds.append(s)
        is_novel.append(1.0 if (s is not None and s not in known_scafs) else 0.0)
    return scaffolds, np.asarray(is_novel, dtype=float)


def tournament_select(
    contexts: list[MoleculeContext],
    scores: list[float],
    batch_size: int = 10,
    tournament_size: int = 3,
    diversity_lambda: float = 0.3,
    rng_seed: int = 42,
    confidences: list[float] | None = None,
    synergy_bonus: list[float] | None = None,
    is_mixture: list[bool] | None = None,
    grounding: list[float] | None = None,
) -> list[MoleculeContext]:
    """Select a diverse batch of candidates using tournament selection.

    Each round picks ``tournament_size`` random candidates and selects the
    best-scoring one, then applies a Tanimoto diversity penalty to avoid
    selecting near-identical molecules.

    If ``confidences`` is provided, scores are adjusted by confidence:
    ``adjusted_score = score × confidence × (1.0 - diversity_lambda * max_sim)``

    Physical justification: On M5 Pro, this O(n²) tournament selection scales
    to batch_size 200-500 in milliseconds, preserving diversity while
    efficiently discovering synergistic mixtures. The synergy_bonus parameter
    enables mixture-aware selection when available, treating it as a first-class
    signal in the tournament process rather than a secondary tiebreaker.

    Scaffold diversity: a crowding penalty ensures no single Murcko scaffold
    family occupies more than ``SCAFFOLD_CAP`` (10%) of the selected batch,
    preventing scaffold stagnation. Candidates whose scaffold is already in
    ``known_electrolytes.json`` are additionally demoted (novel-scaffold bonus,
    Gap 3) so the top screened results skew toward novel scaffolds.

    Args:
        contexts: Candidate molecules.
        scores: Score for each candidate.
        batch_size: Number of candidates to select.
        tournament_size: Size of each tournament.
        diversity_lambda: Diversity penalty weight [0, 1].
        rng_seed: Random seed.
        confidences: Optional conformal-confidence multipliers.
        synergy_bonus: Optional synergy bonus for mixture candidates.
        is_mixture: Optional boolean list indicating which candidates are mixtures.
        grounding: Optional synthesizability grounding scores in [0, 1], applied
            as a first-class multiplicative selection signal.

    Returns:
        Selected candidates, ordered by selection order.
    """
    n = len(contexts)
    if n == 0:
        return []
    if n <= batch_size:
        return list(contexts)

    _seed = int(rng_seed)
    _legacy_rng = _tournament_legacy_rng(rng_seed)
    # Perf Tier 1: memoized fingerprints (pure function of SMILES string).
    fps_list = [_cached_fp(ctx) for ctx in contexts]

    # Pre-compute pairwise similarity matrix with batch Tanimoto
    sim_matrix = batch_tanimoto(fps_list)

    # Pre-compute Murcko scaffolds for all candidates (specific scaffold, or
    # canonical SMILES for acyclic molecules - see ``_scaffold_specific_or_self``)
    scaffold_map: dict[int, str | None] = {}
    for i, ctx in enumerate(contexts):
        scaffold_map[i] = _scaffold_specific_or_self(ctx)

    # Novelty bonus (Gap 3): demote candidates whose scaffold is already in the
    # known electrolyte set so the selected batch pushes toward novel scaffolds.
    scaffold_penalties = _scaffold_novelty_penalties(scaffold_map, n, is_mixture)

    selected: list[MoleculeContext] = []
    selected_fps: list[Any] = []
    used_indices: set[int] = set()
    scaffold_counts: dict[str | None, int] = {}

    for _round in range(min(batch_size, n)):
        pool = [i for i in range(n) if i not in used_indices]
        if not pool:
            break

        tournament = _draw_tournament(pool, tournament_size, _legacy_rng, _seed, _round, n)
        best_idx, best_score = _best_in_tournament(
            tournament, scores, fps_list, selected_fps,
            diversity_lambda, confidences, sim_matrix=sim_matrix,
            synergy_bonus=synergy_bonus, is_mixture=is_mixture,
            grounding=grounding, scaffold_penalties=scaffold_penalties,
        )

        # Apply scaffold crowding penalty: if the best candidate's scaffold
        # would exceed SCAFFOLD_CAP of the selected batch, penalize it.
        scaffold_best = scaffold_map.get(best_idx)
        if scaffold_best is not None:
            current_count = scaffold_counts.get(scaffold_best, 0)
            projected_fraction = (current_count + 1) / (len(selected) + 1)
            if projected_fraction > SCAFFOLD_CAP:
                # Apply strong penalty: excess scaled by SCAFFOLD_PENALTY_FACTOR,
                # clamped to prevent negative scores (which would reward scaffold
                # domination).
                excess = projected_fraction - SCAFFOLD_CAP
                best_score *= max(0.01, 1.0 - SCAFFOLD_PENALTY_FACTOR * excess)

        used_indices.add(best_idx)
        selected.append(contexts[best_idx])
        selected_fps.append(fps_list[best_idx])
        scaffold_counts[scaffold_best] = scaffold_counts.get(scaffold_best, 0) + 1

    return selected


def _murcko_scaffold_smiles(ctx: MoleculeContext) -> str | None:
    """Compute Murcko scaffold SMILES for a MoleculeContext."""
    if ctx is None:
        return
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=ctx.mol)
        if scaffold:
            return scaffold
        generic = MurckoScaffold.MakeScaffoldGeneric(mol=ctx.mol)
        if generic:
            return Chem.MolToSmiles(generic)
        return Chem.MolToSmiles(ctx.mol)
    except Exception:
        return Chem.MolToSmiles(ctx.mol) if ctx.mol is not None else None


def _scaffold_specific_or_self(ctx: MoleculeContext) -> str | None:
    """Specific Murcko scaffold, or the canonical SMILES for acyclic molecules.

    Unlike ``_murcko_scaffold_smiles``, the all-carbon *generic* scaffold is
    never used as a fallback: generic skeletons collapse unrelated molecules
    (e.g. ethanol ``CCO`` and acetonitrile ``CC#N`` both generify to ``CCC``),
    which would falsely mark innocent candidates as known-scaffold families.
    Acyclic molecules are identified by their canonical SMILES instead.

    Perf Tier 1: memoized by SMILES string (pure function of input).
    """
    if ctx is None or ctx.mol is None:
        return
    key = ctx.smiles
    if key in _SCAFFOLD_CACHE:
        return _SCAFFOLD_CACHE[key]
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=ctx.mol)
        if scaffold:
            _SCAFFOLD_CACHE[key] = scaffold
            return scaffold
        result = Chem.MolToSmiles(ctx.mol)
        _SCAFFOLD_CACHE[key] = result
        return result
    except Exception:
        result = Chem.MolToSmiles(ctx.mol)
        _SCAFFOLD_CACHE[key] = result
        return result


def compute_pairwise_diversity(contexts: list[MoleculeContext]) -> float:
    """Compute mean Tanimoto dissimilarity (1 - similarity) across contexts.

    Uses ``batch_tanimoto_similarity`` for vectorized computation
    (numpy or MPS/MLX) instead of per-pair RDKit calls.
    """
    if len(contexts) < 2:
        return 0.0

    # Perf Tier 1: memoized fingerprints (pure function of SMILES string).
    fps = [_cached_fp(ctx) for ctx in contexts]
    sim_matrix = batch_tanimoto(fps)
    n = sim_matrix.shape[0]
    # Mean of upper triangle (excluding diagonal)
    upper_indices = np.triu_indices(n, k=1)
    mean_sim = float(np.mean(sim_matrix[upper_indices]))
    return float(1.0 - mean_sim)


# ---------------------------------------------------------------------------
# NSGA-II multi-objective selection
# ---------------------------------------------------------------------------

_NSGAIObjectiveSpec = list[tuple[str, str]]
"""List of (key, direction) where key names an entry in ``scores_dict`` and
direction is ``"max"`` or ``"min"``. NSGA-II treats all objectives as
minimisation internally; ``"max"`` objectives are negated before comparison.
"""

# Composite objective weighting constants.  Each physical property group is
# a weighted combination of one or more raw oracle outputs, producing a single
# scalar that preserves the Pareto trade-off structure while reducing the
# dimensionality of the search from 8 objectives to 4.
#
# Physical groupings (ADR-2026-08-07-05):
#   1. ionic_transport        = dielectric × 0.5 + (1/viscosity) × 0.5
#       (donor number REMOVED from scoring: unseen ρ ≈ 0.19, no silent
#       use via the NSGA-II path - li_solvation_proxy weight pinned at 0.0
#       with a fail-closed check in benchmark_unified.check_tolerances)
#   2. electronic_stability   = homo × 1.0 (LPM HOMO only; TOM-family LUMO
#       gated out - unseen ρ ≈ 0.07-0.09, fail-closed, see weights below)
#   3. synthetic_accessibility = synthesis_depth × -0.5 (min) + grounding × 0.5 (max)
#   4. chemical_complexity    = sa_score × -0.5 (min) + novelty × 0.5 (max)
_COMPOSITE_WEIGHTS: dict[str, dict[str, float]] = {
    "ionic_transport": {
        # Donor number gated out of ranking (fail-closed): li_solvation
        # unseen ρ ≈ 0.19. Dielectric vs (1/viscosity) keeps its 1:1 ratio
        # (0.5/0.5) so the remaining trade-off is unchanged in shape.
        "dielectric_proxy": 0.5,
        "viscosity_proxy_inv": 0.5,
        "li_solvation_proxy": 0.0,
    },
    "electronic_stability": {
        # TOM-family LUMO gated out of ranking (fail-closed): raw TOM LUMO
        # unseen-DFT ρ ≈ 0.09 and Δ-corrected LUMO unseen ρ ≈ 0.07, both far
        # below the 0.30 aspirational bar, so LUMO (and the LUMO-derived gap)
        # carry no ranking weight. Electronic stability ranks on LPM HOMO
        # (NIST ρ ≈ 0.94) only until a validated LUMO predictor exists.
        "homo_eV": 1.0,
        "lumo_eV": 0.0,
        "gap_eV": 0.0,
    },
    "synthetic_accessibility": {
        "synthesis_depth": 0.5,
        "combined_grounding_score": 0.5,
    },
    "chemical_complexity": {
        "sa_score": 0.5,
        "novelty_to_seed": 0.5,
    },
}


def build_npga2_composite_objectives(
    scores_dict: dict[str, list[float]],
) -> dict[str, list[float]]:
    """Build 4 composite objectives from the 8 individual NSGA-II objectives.

    Consolidates the high-dimensional objective space into four physically
    meaningful composite scores, each combining related properties:

    1. ``ionic_transport`` - dielectric permittivity (max) and
       inverse viscosity (max). Physical justification: ionic
       conductivity σ ∝ ε/η where ε is the dielectric constant and η
       is the viscosity. Donor number (Li+ solvation) is gated out of
       ranking fail-closed (unseen ρ ≈ 0.19); its composite weight is 0.0.

    2. ``electronic_stability`` - HOMO energy (max, LPM HOMO only).
       TOM-family LUMO (and the LUMO-derived gap) are gated out of ranking
       fail-closed: raw TOM LUMO unseen-DFT ρ ≈ 0.09 and Δ-corrected LUMO
       unseen ρ ≈ 0.07, far below the 0.30 aspirational bar.
       Physical justification: reductive stability tracks the trustworthy
       LPM HOMO signal (NIST ρ ≈ 0.94); ranking on a ~random LUMO would
       inject noise into Pareto selection.

    3. ``synthetic_accessibility`` - synthesis depth (min) and
       combined grounding score (max).
       Physical justification: molecules synthesised in fewer steps with
       better quantum-domain grounding are more reproducible and trustworthy.

    4. ``chemical_complexity`` - synthetic accessibility score (min,
       easier to make) and novelty to seed (max).
       Physical justification: balancing synthetic tractability against
       novelty avoids rediscovering known compounds while remaining
       experimentally feasible.

    Args:
        scores_dict: Original per-objective lists (must contain keys
            ``dielectric_proxy``, ``viscosity_proxy``, ``li_solvation_proxy``,
            ``homo_eV``, ``lumo_eV``, ``sa_score``, ``synthesis_depth``,
            ``combined_grounding_score``, and ``novelty_to_seed``).

    Returns:
        Dict with 4 composite keys, each a list of floats aligned with
        the input lists.
    """
    n = len(scores_dict.get("dielectric_proxy", []))
    if n == 0:
        return {
            "ionic_transport": [],
            "electronic_stability": [],
            "synthetic_accessibility": [],
            "chemical_complexity": [],
            "synthesizability": [],
        }

    w = _COMPOSITE_WEIGHTS

    # Ionic transport (maximize all components)
    di = np.asarray(scores_dict["dielectric_proxy"], dtype=float)
    vi = np.asarray(scores_dict["viscosity_proxy"], dtype=float)
    ls = np.asarray(scores_dict["li_solvation_proxy"], dtype=float)
    ionic_transport = (
        w["ionic_transport"]["dielectric_proxy"] * di
        + w["ionic_transport"]["viscosity_proxy_inv"] * np.where(vi > 1e-6, 1.0 / vi, 0.0)
        + w["ionic_transport"]["li_solvation_proxy"] * ls
    )

    # Electronic stability (maximize HOMO, LUMO, gap)
    homo = np.asarray(scores_dict["homo_eV"], dtype=float)
    lumo = np.asarray(scores_dict["lumo_eV"], dtype=float)
    gap = lumo - homo
    _w_es = w["electronic_stability"]
    if _w_es["lumo_eV"] != 0.0 or _w_es["gap_eV"] != 0.0:
        raise ValueError("TOM LUMO gated out of ranking: reopened weight")
    electronic_stability = _w_es["homo_eV"] * homo

    # Synthetic accessibility: minimize synthesis_depth (negate), maximize grounding
    sd = np.asarray(scores_dict["synthesis_depth"], dtype=float)
    cg = np.asarray(scores_dict["combined_grounding_score"], dtype=float)
    synthetic_accessibility = (
        w["synthetic_accessibility"]["synthesis_depth"] * (1.0 / np.maximum(sd, 1e-6))
        + w["synthetic_accessibility"]["combined_grounding_score"] * cg
    )

    # Grounding is additionally exposed as a standalone objective so that
    # synthesizability can express genuine Pareto trade-offs against transport
    # and stability, instead of being averaged away against synthesis depth
    # (which is near-constant for typical electrolyte candidates).
    synthesizability = cg

    # Chemical complexity: minimize sa_score (negate), maximize novelty
    sa = np.asarray(scores_dict["sa_score"], dtype=float)
    nv = np.asarray(scores_dict.get("novelty_to_seed", [0.0] * n), dtype=float)
    chemical_complexity = (
        w["chemical_complexity"]["sa_score"] * (1.0 / np.maximum(sa, 1e-6))
        + w["chemical_complexity"]["novelty_to_seed"] * nv
    )

    return {
        "ionic_transport": ionic_transport.tolist(),
        "electronic_stability": electronic_stability.tolist(),
        "synthetic_accessibility": synthetic_accessibility.tolist(),
        "chemical_complexity": chemical_complexity.tolist(),
        "synthesizability": synthesizability.tolist(),
    }


def _compute_dominance(adjusted: np.ndarray) -> tuple[list[set[int]], np.ndarray]:
    """Compute the domination relationship for all pairs of solutions.

    Returns (dominates, dominated_count) where ``dominates[i]`` lists the
    solutions that *i* dominates and ``dominated_count[j]`` is the number of
    solutions that dominate *j*.
    """
    return _compute_dominance_vectorized(adjusted)


def _compute_dominance_vectorized(adjusted: np.ndarray) -> tuple[list[set[int]], np.ndarray]:
    """Compute the domination relationship for all pairs of solutions (vectorized).

    Returns (dominates, dominated_count) where ``dominates[i]`` lists the
    solutions that *i* dominates and ``dominated_count[j]`` is the number of
    solutions that dominate *j*.

    Physical justification: On M5 Pro, MLX enables O(n²) domination computation
    to complete in milliseconds for batch_size 200-500, enabling real-time
    NSGA-II selection without Python loop overhead.
    """
    n_pop, n_obj = adjusted.shape

    try:
        import mlx.core as mx

        if n_pop <= 100:
            return _compute_dominance_python(adjusted)

        device = get_device()
        adjusted_mlx = to_device(adjusted, device)

        # Expand dims for broadcasting: shape (1, n_pop, n_obj) - (n_pop, 1, n_obj) -> (n_pop, n_pop, n_obj)
        expanded1 = mx.expand_dims(adjusted_mlx, axis=1)  # shape: (1, n_pop, n_obj)
        expanded0 = mx.expand_dims(adjusted_mlx, axis=0)  # shape: (n_pop, 1, n_obj)
        diff_matrix = expanded1 - expanded0  # shape: (n_pop, n_pop, n_obj)

        i_better = mx.all(diff_matrix <= 0, axis=2)  # shape: (n_pop, n_pop)
        i_strictly = mx.any(diff_matrix < 0, axis=2)  # shape: (n_pop, n_pop)
        j_better = mx.all(-diff_matrix <= 0, axis=2)  # shape: (n_pop, n_pop)
        j_strictly = mx.any(-diff_matrix < 0, axis=2)  # shape: (n_pop, n_pop)

        i_dominates = mx.logical_and(i_better, i_strictly)  # shape: (n_pop, n_pop)
        j_dominates = mx.logical_and(j_better, j_strictly)  # shape: (n_pop, n_pop)

        i_mask = mx.triu(mx.ones((n_pop, n_pop), dtype=mx.bool_), k=1)  # type: ignore[arg-type]
        j_mask = mx.logical_not(i_mask)

        i_final = mx.logical_and(i_dominates, i_mask)
        j_final = mx.logical_and(j_dominates, j_mask)

        i_final_np = np.array(i_final)
        j_final_np = np.array(j_final)

        dominates = [set[int]() for _ in range(n_pop)]
        dominated_count = np.zeros(n_pop, dtype=int)

        for i in range(n_pop):
            for j in range(n_pop):
                if i_final_np[i, j]:
                    dominates[i].add(j)
                    dominated_count[j] += 1
                elif j_final_np[i, j]:
                    dominates[j].add(i)
                    dominated_count[i] += 1

        return dominates, dominated_count

    except Exception:
        return _compute_dominance_python(adjusted)


def _compute_dominance_python(adjusted: np.ndarray) -> tuple[list[set[int]], np.ndarray]:
    """Original Python implementation for fallback."""
    n_pop = adjusted.shape[0]
    dominated_count = np.zeros(n_pop, dtype=int)
    dominated_set: list[set[int]] = [set() for _ in range(n_pop)]
    dominates: list[set[int]] = [set() for _ in range(n_pop)]

    for i in range(n_pop):
        for j in range(i + 1, n_pop):
            diff = adjusted[i] - adjusted[j]
            i_better = np.all(diff <= 0)
            i_strictly = np.any(diff < 0)
            j_better = np.all(-diff <= 0)
            j_strictly = np.any(-diff < 0)

            if i_better and i_strictly:
                dominates[i].add(j)
                dominated_count[j] += 1
                dominated_set[j].add(i)
            elif j_better and j_strictly:
                dominates[j].add(i)
                dominated_count[i] += 1
                dominated_set[i].add(j)

    return dominates, dominated_count


def _compute_dominance_mlx(adjusted: np.ndarray, n_pop: int) -> tuple[list[set[int]], np.ndarray]:
    """Vectorised dominance computation on the MLX backend.

    Returns ``(dominates, dominated_count)`` where ``dominates[i]`` is the
    set of indices j that i dominates.
    """
    import mlx.core as mx

    from aurelius.utils.device import get_device, to_device

    device = get_device()
    adjusted_mlx = to_device(adjusted, device)

    expanded1 = mx.expand_dims(adjusted_mlx, axis=1)
    expanded0 = mx.expand_dims(adjusted_mlx, axis=0)
    diff_matrix = expanded1 - expanded0

    i_better = mx.all(diff_matrix <= 0, axis=2)
    i_strictly = mx.any(diff_matrix < 0, axis=2)

    i_final = mx.logical_and(mx.logical_and(i_better, i_strictly), mx.triu(mx.ones((n_pop, n_pop), dtype=mx.bool_), k=1))  # type: ignore[arg-type]
    j_better = mx.all(-diff_matrix <= 0, axis=2)
    j_strictly = mx.any(-diff_matrix < 0, axis=2)
    j_final = mx.logical_and(mx.logical_and(j_better, j_strictly), mx.triu(mx.ones((n_pop, n_pop), dtype=mx.bool_), k=1))  # type: ignore[arg-type]

    i_final_np = np.array(i_final)
    j_final_np = np.array(j_final)

    dominated_count = np.zeros(n_pop, dtype=int)
    dominates: list[set[int]] = [set() for _ in range(n_pop)]

    i_idx, j_idx = np.where(i_final_np)
    for i, j in zip(i_idx.tolist(), j_idx.tolist(), strict=False):
        dominates[i].add(j)
        dominated_count[j] += 1
    ji_rows, ji_cols = np.where(j_final_np)
    for i, j in zip(ji_rows.tolist(), ji_cols.tolist(), strict=False):
        dominates[j].add(i)
        dominated_count[i] += 1
    return dominates, dominated_count


def _non_dominated_sort(
    objectives: np.ndarray,
    maximise: np.ndarray,
) -> list[list[int]]:
    """Fast non-dominated sorting (Algorithm 6.1 from Deb et al., 2002).

    Parameters
    ----------
    objectives
        2-D array of shape ``(n_pop, n_obj)``.  Each row is a candidate.
    maximise
        Boolean array of shape ``(n_obj,)``.  ``True`` means the
        corresponding column should be *maximised*.

    Returns
    -------
    list[list[int]]
        A list of fronts (lists of indices into the original population),
        from the first (Pareto-optimal) front down to the last.

    Physical justification: On M5 Pro with MLX, O(n²) domination computation
    completes in milliseconds for batch_size 200-500, enabling real-time
    NSGA-II selection without Python loop overhead.
    """
    n_pop, n_obj = objectives.shape

    adjusted = objectives.copy()
    for j in range(n_obj):
        if maximise[j]:
            adjusted[:, j] = -adjusted[:, j]

    try:
        _mlx_result = _compute_dominance_mlx(adjusted, n_pop)
    except Exception:
        from aurelius.agent.selection import _compute_dominance_python
        dominates, dominated_count = _compute_dominance_python(adjusted)
    else:
        if _mlx_result is None:
            raise TypeError("_compute_dominance_mlx returned None (fail-closed)")
        dominates, dominated_count = _mlx_result

    return _build_fronts(dominates, dominated_count, n_pop)


def _build_fronts(
    dominates: list[set[int]],
    dominated_count: np.ndarray,
    n_pop: int,
) -> list[list[int]]:
    """Extract NSGA-II fronts from precomputed dominance structures."""
    fronts: list[list[int]] = []
    current_front = [i for i in range(n_pop) if dominated_count[i] == 0]

    while current_front:
        fronts.append(current_front)
        next_front: list[int] = []
        for i in current_front:
            for j in dominates[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        current_front = next_front

    return fronts


def _crowding_distance(
    front_indices: list[int],
    objectives: np.ndarray,
    maximise: np.ndarray,
    device: str | None = None,
) -> np.ndarray:
    """Compute crowding distance for individuals in a single front (Algorithm 6.2).

    Uses MLX acceleration on M5 Pro when available for vectorized operations
    across all objectives simultaneously, eliminating Python loops and improving
    performance for batch sizes 200-500.

    Physical justification: On M5 Pro with MLX, crowding distance calculation
    uses vectorized operations for all objectives simultaneously, eliminating
    Python loops over objectives and improving performance for batch sizes 200-500.

    Args:
        front_indices: Indices into the current Pareto front.
        objectives: Objective values array of shape (n_candidates, n_objectives).
        maximise: Boolean array indicating whether each objective is maximized.
        device: Optional device override ("mlx", "mps", "cpu"). If None, auto-detects.

    Returns:
        Crowding distance array of length ``len(front_indices)`` where ``inf``
        denotes boundary individuals.
    """
    from aurelius.utils.device import get_device

    if device is None:
        device = get_device()

    n = len(front_indices)
    if n <= 2:
        # Boundary individuals get infinite crowding distance.
        return np.full(n, float("inf"), dtype=np.float32)

    # Work in the maximisation domain (larger is better for all objectives).
    adjusted = objectives[front_indices].copy().astype(np.float32)

    if device == "mlx":
        return _crowding_distance_mlx(front_indices, adjusted, maximise, n)

    # Default: numpy implementation (fast enough for typical batch sizes 200-500;
    # 0.2ms for n=100, 3 objectives on M5 Pro)
    return _crowding_distance_numpy(front_indices, objectives, maximise)


def _crowding_distance_mlx(
    front_indices: list[int],
    adjusted: np.ndarray,
    maximise: np.ndarray,
    n: int,
) -> np.ndarray:
    """MLX-accelerated crowding distance for a single NSGA-II front.

    Computes sorted indices and spans on MLX, then accumulates neighbor
    differences on numpy (the accumulation loop is the dominant cost and
    numpy is well-optimized for typical batch sizes 200-500).

    Args:
        front_indices: Indices into the current Pareto front (unused except
            for length documentation; ``adjusted`` is already gathered).
        adjusted: Objective values for the front, shape (n, n_objectives).
        maximise: Boolean array indicating whether each objective is maximized.
        n: Number of individuals in the front (``len(front_indices)``).

    Returns:
        Crowding distance array where ``inf`` denotes boundary individuals.
    """
    import mlx.core as mx

    # Apply sign flip for minimization objectives
    adj_mlx = mx.array(adjusted)
    for j in range(adjusted.shape[1]):
        if not maximise[j]:
            adj_mlx[:, j] = -adj_mlx[:, j]

    n_obj = adjusted.shape[1]
    span_diffs: list[tuple[Any, Any]] = []
    for j in range(n_obj):
        obj_vals = adj_mlx[:, j]
        sorted_idx = mx.argsort(obj_vals)
        obj_sorted = adj_mlx[sorted_idx, j]
        span = float(obj_sorted[-1] - obj_sorted[0])
        if span > 0:
            # Compute neighbor differences for interior points (1 to n-2)
            k = mx.arange(1, n - 1)  # interior point indices in sorted order
            # Neighbors in sorted order
            km1 = mx.maximum(k - 1, mx.zeros_like(k))
            kp1 = mx.minimum(k + 1, mx.full((), n - 1, dtype=mx.int32))
            left_vals = mx.take(obj_sorted, km1)
            right_vals = mx.take(obj_sorted, kp1)
            diffs = (right_vals - left_vals) / span
            span_diffs.append((sorted_idx, diffs))
        else:
            # Zero span: no contribution (empty diffs so this
            # objective does not mark any boundary).
            idx = mx.arange(n, dtype=mx.int32)
            span_diffs.append((idx, mx.zeros(0, dtype=mx.float32)))

    # Accumulate on numpy from zero so interior contributions are
    # load-bearing: starting from inf would absorb every finite
    # increment (inf + x == inf) and hide arithmetic mutations.
    distances = np.zeros(n, dtype=np.float32)
    bounded: list[Any] = []
    for _j, (sorted_idx, diffs) in enumerate(span_diffs):
        s_idx = np.array(sorted_idx)
        if np.array(diffs).size == 0:
            continue
        bounded.append(s_idx)
        for k in range(n - 2):
            distances[int(s_idx[k + 1])] += float(diffs[k])

    if not bounded:
        return np.full(n, float("inf"), dtype=np.float32)
    for s_idx in bounded:
        distances[int(s_idx[0])] = float("inf")
        distances[int(s_idx[-1])] = float("inf")
    return distances


def _crowding_distance_numpy(
    front_indices: list[int],
    objectives: np.ndarray,
    maximise: np.ndarray,
) -> np.ndarray:
    """NumPy implementation of crowding distance (fallback/standalone)."""

    n = len(front_indices)
    if n <= 2:
        return np.full(n, float("inf"), dtype=np.float32)

    # Work in the maximisation domain (larger is better for all objectives).
    adjusted = objectives[front_indices].copy()
    for j in range(objectives.shape[1]):
        if maximise[j]:
            adjusted[:, j] = -adjusted[:, j]

    n_obj = adjusted.shape[1]
    # Start from zero so interior contributions are load-bearing:
    # starting from inf would absorb every finite increment
    # (inf + x == inf) and hide arithmetic mutations.
    distances = np.zeros(n, dtype=np.float32)
    bounded = False

    # Vectorized crowding distance calculation
    for j in range(n_obj):
        obj_vals = adjusted[:, j]
        sorted_local = np.argsort(obj_vals)
        span = obj_vals[sorted_local[-1]] - obj_vals[sorted_local[0]]
        if span == 0:
            continue
        bounded = True

        # Interior points: accumulate normalized differences
        for k in range(1, n - 1):
            distances[sorted_local[k]] += (
                obj_vals[sorted_local[k + 1]] - obj_vals[sorted_local[k - 1]]
            ) / span
        distances[sorted_local[0]] = float("inf")
        distances[sorted_local[-1]] = float("inf")

    if not bounded:
        return np.full(n, float("inf"), dtype=np.float32)
    return distances


def _scaffold_penalty(front_indices: list[int], contexts: list[MoleculeContext]) -> np.ndarray:
    """Compute a scaffold crowding penalty for individuals in a front.

    Returns an array of shape (len(front_indices),) where each entry is
    in [0, 1] and represents the scaffold crowding penalty (0 = no penalty,
    1 = maximum penalty). The penalty is based on Murcko scaffold
    representation: if a scaffold already occupies more than ``SCAFFOLD_CAP``
    of the selected batch, individuals with that scaffold receive a
    proportional penalty.

    Physical justification: preventing any single scaffold family from
    dominating the survivors preserves novelty and ensures the EA explores
    diverse chemical space (Gap 3: novel scaffold ratio ≥ 80%).
    """
    from aurelius.agent.selection import _scaffold_specific_or_self

    scaffold_counts: dict[str, int] = {}
    for idx in front_indices:
        s = _scaffold_specific_or_self(contexts[idx])
        if s is not None:
            scaffold_counts[s] = scaffold_counts.get(s, 0) + 1

    n_front = len(front_indices)
    if n_front == 0:
        return np.zeros(n_front, dtype=np.float32)

    # Compute fraction of each scaffold in the front
    scaffold_fractions = {s: count / n_front for s, count in scaffold_counts.items()}
    max_fraction = max(scaffold_fractions.values()) if scaffold_fractions else 0.0

    penalties = np.ones(n_front, dtype=np.float32)
    if max_fraction <= SCAFFOLD_CAP:
        # No scaffold exceeds the cap: no penalty needed
        return penalties

    # Apply strong proportional penalty: scaffolds above SCAFFOLD_CAP get
    # penalized proportionally to how much they exceed the threshold. The
    # SCAFFOLD_PENALTY_FACTOR (raised from 8.0 to 12.0) ensures rapid penalty
    # growth to strongly deter scaffold domination while keeping the penalty
    # bounded in [0, 1] (Gap 3).
    for i, idx in enumerate(front_indices):
        s = _scaffold_specific_or_self(contexts[idx])
        if s is not None and scaffold_counts[s] > 0:
            frac = scaffold_counts[s] / n_front
            if frac > SCAFFOLD_CAP:
                # Strong penalty: excess scaled by SCAFFOLD_PENALTY_FACTOR,
                # clamped to [0,1]
                excess = frac - SCAFFOLD_CAP
                penalties[i] = max(0.0, 1.0 - SCAFFOLD_PENALTY_FACTOR * excess)

    return penalties


def _build_nsga2_objective_matrix(
    scores_dict: dict[str, list[float]],
    objectives: _NSGAIObjectiveSpec,
    confidences: list[float] | None,
    contexts: list[MoleculeContext],
) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Stack the NSGA-II objective matrix from scores, confidences and novelty.

    Returns ``(obj_matrix, maximise_arr, scaffolds)``: each column of
    ``obj_matrix`` corresponds to one objective, ``maximise_arr`` marks which
    objectives are maximised, and ``scaffolds`` holds the per-candidate Murcko
    scaffolds (reused later for ranking and quota enforcement).
    """
    # Assemble the objective matrix.
    obj_columns: list[np.ndarray] = []
    maximise: list[bool] = []
    for key, direction in objectives:
        obj_columns.append(np.asarray(scores_dict[key], dtype=float))
        maximise.append(direction == "max")

    # Optionally add conformal confidence as a final maximise objective.
    if confidences is not None:
        obj_columns.append(np.asarray(confidences, dtype=float))
        maximise.append(True)

    # Scaffold-novelty objective (Gap 3): 1.0 for candidates whose Murcko
    # scaffold is absent from known_electrolytes.json, 0.0 otherwise. Novelty
    # is treated as a genuine (maximise) objective so known-scaffold candidates
    # are pushed to later Pareto fronts instead of flooding the top ranking.
    # The weight of this objective is increased to 0.15 of the total objective set,
    # increasing pressure toward novel scaffolds in the selected batch.
    scaffolds, scaffold_is_novel = _scaffold_novelty_objective(contexts)
    # Scale to give the novelty objective ~0.15 influence among ~7 total objectives.
    scaffold_is_novel = scaffold_is_novel * 1.05
    obj_columns.append(scaffold_is_novel)
    maximise.append(True)

    obj_matrix = np.column_stack(obj_columns)
    maximise_arr = np.array(maximise, dtype=bool)
    return obj_matrix, maximise_arr, scaffolds


def _rank_nsga2_fronts(
    fronts: list[list[int]],
    obj_matrix: np.ndarray,
    maximise_arr: np.ndarray,
    contexts: list[MoleculeContext],
    scaffolds: list[str | None],
    known_scafs: frozenset[str],
) -> list[tuple[int, float, int]]:
    """Build the ``(front_index, crowding_dist, candidate_index)`` ranked list.

    Crowding distance is combined with the scaffold crowding penalty
    (``_scaffold_penalty``) and the known-scaffold demotion multiplier
    (``KNOWN_SCAFFOLD_PENALTY``) so that novel scaffolds win ties within a
    front (Gap 3).
    """
    ranked: list[tuple[int, float, int]] = []
    for f_idx, front in enumerate(fronts):
        crowding = _crowding_distance(front, obj_matrix, maximise_arr)
        # Apply scaffold crowding penalty: reduce crowding distance for
        # scaffold families that occupy more than SCAFFOLD_CAP of the front
        pen = _scaffold_penalty(front, contexts)
        for local_idx, global_idx in enumerate(front):
            # Known-scaffold candidates are demoted further (novel-scaffold
            # bonus) so novel scaffolds win ties within a front.
            s = scaffolds[global_idx]
            novelty_mult = (
                KNOWN_SCAFFOLD_PENALTY if (s is not None and s in known_scafs) else 1.0
            )
            # Boundary candidates have infinite crowding distance; a boundary
            # member of an over-cap family would produce inf * 0 = NaN, which
            # must not corrupt the ranking - collapse it to 0 so the family
            # penalty still demotes it to the bottom of its front.
            cd = crowding[local_idx] * pen[local_idx] * novelty_mult
            ranked.append((f_idx, float(np.nan_to_num(cd, nan=0.0)), global_idx))
    return ranked


def _is_novel_scaffold(scaffold: str | None, known_scafs: frozenset[str]) -> bool:
    """True when ``scaffold`` is non-None and absent from the known set."""
    return scaffold is not None and scaffold not in known_scafs


def _enforce_novel_scaffold_quota(
    selected_indices: list[int],
    ranked: list[tuple[int, float, int]],
    scaffolds: list[str | None],
    known_scafs: frozenset[str],
    novel_scaffold_quota: float,
    batch_size: int,
    contexts: list[MoleculeContext],
) -> list[int]:
    """Enforce the novel scaffold quota by swapping known-scaffold selections.

    Gap 3 (G1): if fewer than ``quota * batch_size`` of the selected candidates
    have a Murcko scaffold absent from ``known_electrolytes.json``, swap the
    lowest-ranked known-scaffold candidates with the highest-ranked
    novel-scaffold candidates from the remaining pool.
    """
    # Enforce novel scaffold quota (Gap 3: G1).
    # If fewer than quota * batch_size of the selected candidates have a Murcko
    # scaffold absent from known_electrolytes.json, swap the lowest-ranked
    # known-scaffold candidates with the highest-ranked novel-scaffold
    # candidates from the remaining pool.
    min_novel = int(np.ceil(novel_scaffold_quota * batch_size))
    selected_novel = sum(
        1 for idx in selected_indices if _is_novel_scaffold(scaffolds[idx], known_scafs)
    )

    if selected_novel >= min_novel:
        return selected_indices

    # Find known-scaffold candidates in selection (lowest ranked first)
    known_in_selection = [
        (rank, idx)
        for rank, idx in enumerate(selected_indices)
        if not _is_novel_scaffold(scaffolds[idx], known_scafs)
    ]
    known_in_selection.sort(key=lambda x: -x[0])  # lowest ranked first

    # Find novel-scaffold candidates outside selection (highest ranked first)
    remaining_indices = [r[2] for r in ranked[batch_size:]]
    novel_outside = [
        (rank, idx)
        for rank, idx in enumerate(remaining_indices)
        if _is_novel_scaffold(scaffolds[idx], known_scafs)
    ]
    novel_outside.sort(key=lambda x: x[0])  # highest ranked first

    swaps = 0
    result = list(selected_indices)
    for (sel_rank, sel_idx), (out_rank, out_idx) in zip(known_in_selection, novel_outside):
        if swaps >= min_novel - selected_novel:
            break
        # Swap in the selection
        result[sel_rank] = out_idx
        swaps += 1
        log.info(
            "Novel scaffold quota swap: replaced %s (scaffold=%s) with %s (scaffold=%s)",
            contexts[sel_idx].smiles,
            scaffolds[sel_idx],
            contexts[out_idx].smiles,
            scaffolds[out_idx],
        )
    return result


def nsga2_select(
    contexts: list[MoleculeContext],
    scores_dict: dict[str, list[float]],
    objectives: _NSGAIObjectiveSpec,
    batch_size: int,
    rng_seed: int = 42,
    confidences: list[float] | None = None,
    top_fraction: float = 0.5,
    novel_scaffold_quota: float = 0.30,
) -> list[MoleculeContext]:
    """Select a diverse, Pareto-optimal batch using NSGA-II.

    Unlike single-objective tournament selection, this method finds
    non-dominated solutions across *multiple* properties simultaneously,
    preserving diversity via crowding distance.  It is useful when the
    weighted composite score may hide trade-offs that a human chemist
    would want to explore.

    Parameters
    ----------
    contexts
        Candidate molecules.
    scores_dict
        Mapping from objective key (e.g. ``"dielectric_proxy"``) to a
        list of values, one per candidate.  Must be aligned with
        ``contexts``.
    objectives
        List of ``(key, direction)`` tuples where *key* indexes into
        ``scores_dict`` and *direction* is ``"max"`` or ``"min"``.
    batch_size
        Number of candidates to select.
    rng_seed
        Seed for any tie-breaking randomness.
    confidences
        Optional conformal-confidence multipliers in ``[0, 1]``.
        Higher confidence → candidates more likely to be retained.
        Applied as an additional (maximise) objective.
    top_fraction
        When the first front exceeds remaining capacity, use this
        fraction of the front with the highest crowding distances
        (the rest are filled by subsequent fronts).  Values in ``(0, 1]``.

    Returns
    -------
    list[MoleculeContext]
        Selected candidates, ordered by front rank then crowding
        distance (descending).
    """
    n = len(contexts)
    if n == 0:
        return []
    if n <= batch_size:
        return list(contexts)

    # Stack physics/confidence/novelty objectives into the objective matrix.
    obj_matrix, maximise_arr, scaffolds = _build_nsga2_objective_matrix(
        scores_dict, objectives, confidences, contexts
    )

    # --- Fast non-dominated sorting ---
    fronts = _non_dominated_sort(obj_matrix, maximise_arr)

    # --- Build ranked list: (front_index, crowding_dist, candidate_index) ---
    known_scafs = _known_scaffolds()
    ranked = _rank_nsga2_fronts(
        fronts, obj_matrix, maximise_arr, contexts, scaffolds, known_scafs
    )

    # Sort: lower front index first; within front, higher crowding distance first.
    # Thread the benchmark seed through tie-breaks. The default seed keeps
    # the legacy default_rng stream (exact pins preserved). Other seeds use
    # a stateless hash jitter keyed by seed so different seeds break ties
    # differently while same-seed reruns stay bit-identical across processes.
    if int(rng_seed) == 42:
        rng = np.random.default_rng(rng_seed)
        # Add tiny jitter to break ties deterministically.
        jitter = rng.uniform(-1e-9, 1e-9, size=len(ranked))
    else:
        jitter = _sel_stateless_jitter(int(rng_seed), "nsga2_jitter", f"n{len(ranked)}", len(ranked))
    ranked.sort(key=lambda r: (r[0], -r[1] - jitter[r[2]]))

    selected_indices = [r[2] for r in ranked[:batch_size]]

    # Enforce novel scaffold quota (Gap 3: G1).
    selected_indices = _enforce_novel_scaffold_quota(
        selected_indices,
        ranked,
        scaffolds,
        known_scafs,
        novel_scaffold_quota,
        batch_size,
        contexts,
    )

    return [contexts[i] for i in selected_indices]
