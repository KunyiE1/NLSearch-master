"""Direct training CLI cache regression tests. All data live in a temporary directory."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "nlsearch" / "psm"
CONFIG = ROOT / "config" / "model.yaml"
CLI = ROOT / "train.py"
DEPS = all(importlib.util.find_spec(x) is not None for x in ("lightning", "torch", "lmdb", "pyteomics"))


def text_fixture(directory):
    seqs = (("PEPTIDE", "EPTPIDE", "EPTDIPE"), ("AGKLSPY", "GLKSPYA", "GYLKSAP"))
    spectra = []
    for scan, peptides in enumerate(seqs, 1):
        stem = "train" if scan == 1 else "val"
        title = f"File:tiny.raw_Scan:{scan}"
        spectra.append(f"BEGIN IONS\nTITLE={title}\nSCANS={scan}\nPEPMASS=400.2\n"
                       f"CHARGE=2+\nSEQ={peptides[0]}\n" +
                       "".join(f"{85.25+i*35:.2f} {12+i}\n" for i in range(16)) + "END IONS\n\n")
        rows = "".join(f"{title}\ttiny.raw\t{scan}\t{seq}\t{label}\t{role}\n"
                       for seq, label, role in zip(peptides, (1, 0, 0),
                                                   ("positive", "hard_decoy", "random_negative")))
        (directory / (stem + "_pairs.tsv")).write_bytes(
            ("title\tfilename\tscan\tpeptide_sequence\tlabel\trole\n" + rows).encode())
    (directory / "spectra.mgf").write_bytes("".join(spectra).encode())
    outputs = {}
    for name in ("spectra.mgf", "train_pairs.tsv", "val_pairs.tsv"):
        b = (directory / name).read_bytes()
        outputs[name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    (directory / "manifest.json").write_text(json.dumps({
        "status": "complete", "outputs": outputs,
        "audit": {"train_triplets": 1, "val_triplets": 1, "pair_rows": 6}
    }), encoding="utf8")


@unittest.skipUnless(DEPS, "requires NLSearch training environment")
class TrainingCacheCLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nlsearch-cli-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        text_fixture(self.dir)
        for p in (ROOT, BIN):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
                self.addCleanup(sys.path.remove, str(p))

    def run_massnet(self):
        return subprocess.run([sys.executable, "-B", "-u", str(CLI),
                               "--massnet-dir", str(self.dir), "--lmdb-map-gib", "1",
                               "--config", str(CONFIG), "--checkpoint-dir", str(self.dir / "ckpt"),
                               "--smoke-test", "--batch-size", "2", "--n-workers", "0"],
                              cwd=self.dir, capture_output=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=180)

    def test_one_command_creates_and_reuses_verified_caches(self):
        first = self.run_massnet()
        self.assertEqual(0, first.returncode, first.stdout + first.stderr)
        self.assertIn("all gradients are finite", first.stdout)
        names = ("spectra.lmdb", "train_pairs.lmdb", "val_pairs.lmdb")
        mtimes = [(self.dir / n).stat().st_mtime_ns for n in names]
        again = self.run_massnet()
        self.assertEqual(0, again.returncode, again.stdout + again.stderr)
        self.assertIn("all gradients are finite", again.stdout)
        self.assertEqual(mtimes, [(self.dir / n).stat().st_mtime_ns for n in names])
        self.assertIn("[reuse]", again.stdout)

    def test_checksum_failure_stops_before_training(self):
        path = self.dir / "spectra.mgf"
        path.write_bytes(path.read_bytes().replace(b"400.2", b"410.2"))
        proc = self.run_massnet()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SHA-256", proc.stdout + proc.stderr)
        self.assertNotIn("[smoke]", proc.stdout)
        self.assertFalse(list(self.dir.glob("*.lmdb")))

    def test_legacy_cli_passes_limit_to_both_writers(self):
        import train as entry
        from nlsearch.psm import dataset
        real_open = dataset.lmdb.open
        requests = {}

        def open_small(path, **kw):
            if "map_size" in kw:
                requests[Path(path).name] = kw["map_size"]
                kw["map_size"] = 4 << 20  # never allocate the large maps in this test
            return real_open(path, **kw)

        with patch.object(sys, "argv", [str(CLI), "--config", str(CONFIG), "--smoke-test",
                                        "--data", str(self.dir / "spectra.mgf"), "--lmdb-map-gib", "512",
                                        "--train-pairs", str(self.dir / "train_pairs.tsv"),
                                        "--val-pairs", str(self.dir / "val_pairs.tsv")]), \
                patch.object(dataset.lmdb, "open", open_small), \
                patch.object(entry, "run_smoke_test", lambda dm, model: dm.setup("fit")):
            entry.main()
        self.assertEqual(requests, {k: 512 * 1024**3 for k in
                                    ("spectra.lmdb", "train_pairs.lmdb", "val_pairs.lmdb")})

    def test_reject_invalid_cli_combinations_before_any_lmdb(self):
        import train as entry
        for extra in (
            ["--massnet-dir", str(self.dir), "--data", "bad.mgf"],
            ["--massnet-dir", str(self.dir), "--train-pairs", "bad.tsv"],
            ["--massnet-dir", str(self.dir), "--lmdb-map-gib", "-1"],
            ["--massnet-dir", str(self.dir), "--lmdb-map-gib", "0"],
            ["--data", "bad.mgf"],
        ):
            with self.subTest(args=extra), patch.object(sys, "argv", [str(CLI), "--config", str(CONFIG), *extra]):
                with self.assertRaises((ValueError, SystemExit)):
                    entry.main()
            self.assertFalse(list(self.dir.glob("*.lmdb")))


if __name__ == "__main__":
    unittest.main()
