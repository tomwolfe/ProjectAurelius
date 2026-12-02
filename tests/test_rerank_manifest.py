"""Rerank-manifest pins (Phase 8, Task 2).

No mock backend anywhere: the RERANKED test runs the real xTB DeltaSCF
path, and the NOT RERANKED test simulates xTB absence by disabling
discovery (fail-closed direction only) and asserts nothing is labeled
reranked and the exit code is the distinct 3.
"""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "rerank_validated.py"
SRC_DIR = PROJECT_ROOT / "src"


def _run(*args: str):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )


class TestRerankManifestPins:
    def test_real_rerank_labels_reranked_with_values(self, tmp_path):
        inn = tmp_path / "preview.json"
        inn.write_text(json.dumps({"candidates": [
            {"smiles": "O=C1OCCO1"}, {"smiles": "CC#N"}]}))
        out = tmp_path / "reranked.json"
        man = tmp_path / "manifest.json"
        proc = _run("--inn", str(inn), "--out", str(out), "--manifest", str(man))
        assert proc.returncode == 0, proc.stdout[-800:] + proc.stderr[-800:]
        manifest = json.loads(man.read_text())
        assert manifest["status"] == "RERANKED"
        assert manifest["candidates_not_reranked"] == []
        payload = json.loads(out.read_text())
        for c in payload["candidates"]:
            assert c["dscf_ea_method"] == "xtb_dscf"
            assert isinstance(c["dscf_ea_eV"], float)
            assert isinstance(c["homo_rerank_eV"], float)
        eas = [c["dscf_ea_eV"] for c in payload["candidates"]]
        assert eas == sorted(eas), "rerank sorts ascending EA (harder to reduce first)"

    def test_simulated_absence_is_fail_closed_not_reranked(self, tmp_path, monkeypatch):
        sys.path.insert(0, str(SRC_DIR))
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from aurelius.scoring.oracle import quantum as _q
        import rerank_validated as _rv
        monkeypatch.setattr(_q, "_find_xtb_binary", lambda: None)
        inn = tmp_path / "preview.json"
        inn.write_text(json.dumps({"candidates": [{"smiles": "O=C1OCCO1"}]}))
        out = tmp_path / "reranked.json"
        man = tmp_path / "manifest.json"
        rc = _rv.main(["--inn", str(inn), "--out", str(out), "--manifest", str(man)])
        assert rc == 3
        manifest = json.loads(man.read_text())
        assert manifest["status"] == "NOT RERANKED"
        assert manifest["candidates_not_reranked"] == ["O=C1OCCO1"]
        assert not out.is_file(), "no reranked file may be written when xTB is absent"

    def test_missing_input_is_usage_error_not_rerank(self, tmp_path):
        proc = _run("--inn", str(tmp_path / "nope.json"),
                    "--out", str(tmp_path / "o.json"),
                    "--manifest", str(tmp_path / "m.json"))
        assert proc.returncode == 2
