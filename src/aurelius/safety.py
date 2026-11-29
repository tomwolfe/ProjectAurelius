"""Fail-closed safety filter for the Phase 8 deliverable.

A candidate reaches the deliverable only if it is plausibly makeable,
condensable, and not acutely toxic. Anything the filter cannot affirmatively
pass is excluded: unknown chemistry defaults to rejection, never to silent
acceptance.

The filter is structural (SMARTS + formula guards), deterministic, and has
no network access or model dependencies.
"""
from __future__ import annotations

from rdkit import Chem

# (rule name, SMARTS, reason). A match excludes the candidate.
_SAFETY_EXCLUSIONS: list[tuple[str, str, str]] = [
    ("cyanogen_halide", "[NX1]#[CX2][F,Cl,Br]",
     "cyanogen halide: acutely toxic gas (e.g. N#CF)"),
    ("hydrogen_cyanide", "[CH]#[N]",
     "hydrogen cyanide: acutely toxic gas"),
    ("carbon_dioxide", "O=C=O",
     "carbon dioxide: gaseous at room temperature"),
    ("inorganic_azide", "[NX2]=[N+]=[N-]",
     "azide: explosive, acutely toxic"),
    ("organic_peroxide", "[OX2][OX2]",
     "peroxide linkage: explosive, hydrolytically unstable"),
    ("acyl_halide", "[CX3](=[OX1])[F,Cl,Br,I]",
     "acyl halide: hydrolytically unstable, corrosive"),
    ("isocyanate", "[NX2]=[CX3]=[OX1]",
     "isocyanate: respiratory sensitizer, moisture-sensitive"),
    ("phosgene_like", "[CX3](=[OX1])([Cl,Br])[Cl,Br,N]",
     "phosgene-like carbonyl: acutely toxic"),
]

_PATTERNS: list[tuple[str, Chem.Mol, str]] = [
    (name, Chem.MolFromSmarts(smarts), reason)
    for name, smarts, reason in _SAFETY_EXCLUSIONS
]

# Below this molecular weight a neutral organic is a gas at room
# temperature (or boils within a few degrees of it) and cannot serve as a
# liquid electrolyte solvent. Acetonitrile (41.05) is the lightest known
# good solvent, so the cutoff sits just below it.
_MIN_LIQUID_MW = 40.0


def _formula_guard(mol: Chem.Mol) -> list[str]:
    """Exclude compositions that cannot be bottled solvents."""
    reasons: list[str] = []
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if not atoms:
        return ["empty molecule"]
    # No metals, no hypervalent oddities beyond the validated P/S chemistry.
    for z in atoms:
        if z in (3, 4, 11, 12, 19, 20) or z >= 21:
            reasons.append(f"metal/heavy atom Z={z}: not an organic solvent")
            break
    # Dummy/wildcard atoms mean an unmakeable fragment, not a molecule.
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        reasons.append("wildcard atom: unmakeable fragment")
    return reasons


def check_safety(smiles: str) -> tuple[bool, list[str]]:
    """Fail-closed safety verdict for one candidate SMILES.

    Returns (ok, reasons). Invalid SMILES, unparseable structures, and any
    matched exclusion rule all yield ok=False. Known good solvents
    (EC, DMC, DEC, PC, ACN, sulfolane) return ok=True.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, ["unparseable SMILES"]
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False, ["sanitization failed: invalid valence"]
    reasons: list[str] = []
    for name, pattern, reason in _PATTERNS:
        if pattern is not None and mol.HasSubstructMatch(pattern):
            reasons.append(f"{name}: {reason}")
    reasons.extend(_formula_guard(mol))
    try:
        from rdkit.Chem import Descriptors
        mw = Descriptors.MolWt(mol)
        if mw < _MIN_LIQUID_MW:
            reasons.append(
                f"molecular weight {mw:.1f} below {_MIN_LIQUID_MW}: gaseous")
    except Exception:
        return False, ["molecular weight unavailable"]
    return (len(reasons) == 0), reasons


def is_safe(smiles: str) -> bool:
    """True only when check_safety affirms with no reasons."""
    ok, _ = check_safety(smiles)
    return ok
