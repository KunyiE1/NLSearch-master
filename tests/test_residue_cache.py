"""Tiny relocatable old-format MassNet caches; no real dataset is modified."""
import hashlib
import io
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import lmdb
import torch
import yaml

from test_training_cache_cli import text_fixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nlsearch" / "psm"))
from build_massnet_training_lmdb import main as build
from existing_massnet_caches import existing_caches
from nlsearch.psm.dataset import PairTablePSMDataset, LMDB_ENV_CACHE
from nlsearch.psm.residues import encode_residues


def _read_first(ds, queue):
    queue.put(ds[0]["seq"])


class ResidueCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.original = Path(cls.tmp.name) / "source"
        cls.original.mkdir()
        text_fixture(cls.original)
        config = ROOT / "config/model.yaml"
        cls.meta = yaml.safe_load(config.read_bytes())["Meta"]
        with redirect_stdout(io.StringIO()):
            build(["--data-dir", str(cls.original), "--config", str(config), "--initial-map-mib", "1",
                   "--reserve-disk-mib", "0"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.data = Path(d.name)
        for file in self.original.glob("*.lmdb"):
            shutil.copyfile(file, self.data / file.name)

    def check(self):
        return existing_caches(self.data, self.meta)

    def test_three_files_only(self):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data.iterdir()}
        spec, train, val = self.check()
        ds = PairTablePSMDataset(train, spec, self.meta)
        try:
            sample = ds[0]
            self.assertEqual(len(ds), 3)
            self.assertEqual(sample['residue_ids'].dtype, torch.long)
            torch.testing.assert_close(sample["residue_ids"], torch.from_numpy(encode_residues("PEPTIDE", 32)))
        finally:
            for var, p in [("_env", spec), ("_pair_env", train)]:
                if p in LMDB_ENV_CACHE:
                    LMDB_ENV_CACHE.pop(p).close()
                setattr(ds, var, None)
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data.iterdir()})

    def test_missing_does_not_rebuild(self):
        p = self.data / "train_pairs.lmdb"
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            self.check()
        with self.assertRaisesRegex(ValueError, "read-only"):
            PairTablePSMDataset(p, self.data / "spectra.lmdb", self.meta)
        self.assertFalse(p.exists())

    def test_readers_share_map_without_invalidating_each_other(self):
        spec, train, val = self.check()
        a = PairTablePSMDataset(train, spec, self.meta)
        self.assertEqual(a[0]["seq"], "PEPTIDE")
        b = PairTablePSMDataset(val, spec, self.meta)
        self.assertEqual(b[0]["seq"], "AGKLSPY")
        del b
        self.assertEqual(a[0]["seq"], "PEPTIDE")

    @unittest.skipUnless("fork" in mp.get_all_start_methods(), "requires Linux/Unix fork")
    def test_worker_after_parent_preopened_lmdb(self):
        spec, train, _ = self.check()
        ds = PairTablePSMDataset(train, spec, self.meta)
        self.assertEqual(ds[0]["seq"], "PEPTIDE")
        ctx = mp.get_context("fork")
        result = ctx.Queue()
        p = ctx.Process(target=_read_first, args=(ds, result))
        p.start()
        p.join(20)
        if p.is_alive():
            p.terminate()
            p.join()
            self.fail("Timed out reading cache from a forked worker")
        self.assertEqual(p.exitcode, 0)
        self.assertEqual(result.get(timeout=1), "PEPTIDE")
        self.assertEqual(ds[0]["seq"], "PEPTIDE")

    def test_mixed_provenance(self):
        p = self.data / "train_pairs.lmdb"
        with lmdb.open(str(p), subdir=False) as env, env.begin(write=True) as txn:
            txn.put(b"__massnet_manifest_sha256__", b"0"*64)
        with self.assertRaisesRegex(ValueError, "same export"):
            self.check()

    def test_manifest_digest(self):
        data = json.loads((self.original / "manifest.json").read_bytes())
        (self.data / "manifest.json").write_text(json.dumps(data, indent=3), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            self.check()

    def test_incompatible_max_length(self):
        with self.assertRaisesRegex(ValueError, "align"):
            existing_caches(self.data, {**self.meta, "max_pep_len": self.meta["max_pep_len"] + 1})

    def test_wrong_spectrum_reference(self):
        p = self.data / "train_pairs.lmdb"
        with lmdb.open(str(p), subdir=False) as env, env.begin(write=True) as txn:
            row = pickle.loads(txn.get(b"0"))
            txn.put(b"0", pickle.dumps({**row, "title": "File:other.raw_Scan:999999"}))
        with self.assertRaisesRegex(ValueError, "align"):
            self.check()
