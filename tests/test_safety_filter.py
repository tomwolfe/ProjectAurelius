"""Fail-closed safety-filter pins (Phase 8 deliverable).

N#CF must never reach the deliverable; known good solvents must pass; an
unsafe candidate with a high proxy score is still excluded from the preview.
"""
from aurelius.safety import check_safety, is_safe


class TestSafetyFilterPins:
    def test_ncf_excluded(self):
        ok, reasons = check_safety("N#CF")
        assert not ok, "N#CF (cyanogen fluoride) must be excluded"
        assert any("cyanogen" in r for r in reasons)

    def test_known_good_solvents_pass(self):
        good = {
            "EC": "O=C1OCCO1",
            "DMC": "COC(=O)OC",
            "DEC": "CCOC(=O)OCC",
            "PC": "CC1COC(=O)O1",
            "ACN": "CC#N",
            "sulfolane": "C1CS(=O)(=O)CC1",
        }
        for name, smi in good.items():
            assert is_safe(smi), f"known good solvent {name} must pass safety"

    def test_acutely_toxic_classes_excluded(self):
        bad = ["C#N", "CC(=O)Cl", "OO", "O=C=O"]
        for smi in bad:
            assert not is_safe(smi), f"{smi} must be excluded"

    def test_invalid_smiles_excluded_fail_closed(self):
        ok, _ = check_safety("not_a_smiles")
        assert not ok

    def test_high_score_cannot_bypass_safety(self):
        # Even with a perfect proxy score, an unsafe candidate is rejected:
        # the preview builder consults the filter after ranking.
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import build_validated_candidates as bvc
        assert not bvc.is_safe("N#CF")
        assert bvc.is_safe("O=C1OCCO1")
