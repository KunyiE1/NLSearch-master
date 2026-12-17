"""Check the packaged inference weights with two synthetic spectra on CPU."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class TestPretrained(unittest.TestCase):
    def test_synthetic_search(self):
        with tempfile.TemporaryDirectory() as work:
            result = Path(work) / "demo.tsv"
            subprocess.run([sys.executable, "-B", "search.py",
                            "--mgf", "examples/example.mgf",
                            "--peptide-fasta", "examples/peptides.fasta",
                            "--device", "cpu", "--output", str(result)],
                           cwd=ROOT, check=True, timeout=180)
            actual = rows(result.with_suffix(".best.tsv"))
            expected = rows(ROOT / "examples/expected.best.tsv")
            self.assertEqual(len(actual), 2)
            for hit, reference in zip(actual, expected):
                for col in ("title", "search_result", "charge", "rank", "is_decoy"):
                    self.assertEqual(hit[col], reference[col])
                self.assertAlmostEqual(float(hit["score"]), float(reference["score"]), places=5)
