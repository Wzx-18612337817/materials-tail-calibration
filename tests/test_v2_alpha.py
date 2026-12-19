"""Standard-library regression checks for v2 JSON I/O. No models or datasets."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRITER = ROOT / "scripts/eval/select_inner_alpha.py"
READER = ROOT / "scripts/verify_paper.py"


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = load_module(READER)


class V2ParameterIO(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "sample.json"

    def write_folds(self, **keys):
        data = {"outer": {str(i): dict(keys) for i in range(5)}}
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_historical_and_explicit_names(self):
        for fields in ({"selected_alpha": 10}, {"selected_huber_alpha": 10.0},
                       {"selected_alpha": 10, "selected_huber_alpha": 10.0,
                        "selected_ridge_alpha": 100}):
            with self.subTest(fields=fields):
                self.write_folds(**fields)
                self.assertEqual(verify.read_v2_alphas(self.path), [10] * 5)

    def test_conflicting_aliases(self):
        self.write_folds(selected_alpha=10, selected_huber_alpha=100)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            verify.read_v2_alphas(self.path)

    def test_reject_missing_invalid_or_ridge_only(self):
        for fields in ({}, {"selected_ridge_alpha": 1}, {"selected_alpha": True},
                       {"selected_alpha": 0}, {"selected_huber_alpha": -1},
                       {"selected_alpha": None}, {"selected_alpha": float("inf")}):
            with self.subTest(fields=fields):
                self.write_folds(**fields)
                with self.assertRaises(ValueError):
                    verify.read_v2_alphas(self.path)

    def test_incomplete_folds(self):
        self.path.write_text('{"outer": {"0": {"selected_alpha": 1}}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "five"):
            verify.read_v2_alphas(self.path)

    def test_writer_aliases_default_location_and_no_clobber(self):
        # A disposable copy exercises the default output without touching a real archive.
        writer = self.folder / "scripts/eval/select_inner_alpha.py"
        writer.parent.mkdir(parents=True)
        writer.write_bytes(WRITER.read_bytes())
        controls = self.folder / "dummy"
        for i in range(5):
            for j in range(4):
                folder = controls / f"outer_{i}/inner_{j}/controls"
                folder.mkdir(parents=True)
                record = {"baseline": {"mae": 2}, "huber": {"alpha": 1, "mae": 1},
                          "ridge": {"alpha": 10, "mae": 3}}
                (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
        command = [sys.executable, "-I", "-B", str(writer), "--root", str(controls)]
        subprocess.run(command, check=True, capture_output=True)
        output = self.folder / "recomputed/v2_inner_selected_alpha.json"
        for row in json.loads(output.read_text(encoding="utf-8"))["outer"].values():
            self.assertEqual(row["selected_alpha"], row["selected_huber_alpha"])
            self.assertEqual(row["selected_ridge_alpha"], 10)
        self.assertEqual(verify.read_v2_alphas(output), [1] * 5)
        self.path.write_bytes(b"existing file")
        denied = subprocess.run(command + ["--out", str(self.path)], capture_output=True)
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn(b"Refusing to overwrite", denied.stderr)
        self.assertEqual(self.path.read_bytes(), b"existing file")


if __name__ == "__main__":
    unittest.main()
