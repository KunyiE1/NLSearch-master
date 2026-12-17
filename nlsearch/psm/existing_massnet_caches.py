"""Validate three trusted, already-built MassNet LMDBs without opening any writer."""
import hashlib
import json
import pickle
import re
from contextlib import ExitStack
from pathlib import Path, PureWindowsPath

import lmdb
import numpy as np

from nlsearch.psm.dataset import LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION
from nlsearch.psm.residues import encode_residues


def existing_caches(directory, meta):
    directory = Path(directory).resolve(strict=True)
    sources = ("spectra.mgf", "train_pairs.tsv", "val_pairs.tsv")
    paths = [directory / Path(n).with_suffix(".lmdb") for n in sources]
    counts, fingerprints, old_config = [], [], []
    with ExitStack() as stack:
        txns = []
        for path, source, version in zip(paths, sources, (LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION)):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty cache: {path}; no cache will be built.")
            env = stack.enter_context(lmdb.open(str(path), readonly=True, create=False, subdir=False, lock=False))
            txn = stack.enter_context(env.begin())
            txns.append(txn)
            count = int(txn.get(b"__length__") or 0)
            sha, config_sha = txn.get(b"__massnet_manifest_sha256__"), txn.get(b"__config_sha256__")
            metadata_entries = 3 + int(sha is not None) + int(config_sha is not None)
            if (count < 1 or txn.stat()["entries"] != count + metadata_entries
                    or txn.get(b"__cache_version__") != version.encode()
                    or PureWindowsPath((txn.get(b"__source__") or b"").decode()).name != source):
                raise ValueError(f"Wrong cache role, format/version, or incomplete row count: {path}")
            if (sha is None) != (config_sha is None) or any(
                not re.fullmatch(rb"[0-9a-f]{64}", x) for x in (sha, config_sha) if x is not None
            ):
                raise ValueError(f"Invalid cache provenance metadata: {path}")
            counts.append(count)
            fingerprints.append(sha)
            old_config.append(config_sha)

        if len(set(fingerprints)) != 1 or len(set(old_config)) != 1:
            raise ValueError("The three caches did not come from the same export and original config.")
        if any(n % 3 for n in counts[1:]) or sum(counts[1:]) != 3 * counts[0]:
            raise ValueError(f"Not a complete MassNet one-positive/two-negative export: counts={counts}")
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            raw = manifest_path.read_bytes()
            manifest = json.loads(raw)
            audit = manifest.get("audit", {})
            if (manifest.get("status") != "complete" or counts[1:] !=
                    [3 * audit.get(k, -1) for k in ("train_triplets", "val_triplets")]
                    or (fingerprints[0] is not None and
                        hashlib.sha256(raw).hexdigest().encode() != fingerprints[0])):
                raise ValueError(f"Cache/manifest mismatch: {manifest_path}")
        elif fingerprints[0] is None:
            raise ValueError("Legacy caches without export hashes require their original manifest.json to check split counts.")
        if fingerprints[0] is None:
            print("[cache] Legacy caches: checking counts and sample keys; no stored manifest fingerprint.", flush=True)
        # Include broad cross-cache referential/shape checks without scanning all spectra.
        for txn, count in zip(txns[1:], counts[1:]):
            for idx in sorted({0, count // 2, count - 1}):
                buf = txn.get(str(idx).encode())
                if buf is None:
                    raise ValueError(f"Missing pair cache row: {idx}")
                row = pickle.loads(buf)  # existing training caches must be from a trusted source
                ids = encode_residues(row["peptide_sequence"], int(meta["max_pep_len"]))
                prefix = np.asarray(row["prefix_masses"])
                title = row["title"]
                if (prefix.shape != (int(meta["max_pep_len"]) + 1,)
                        or np.count_nonzero(prefix) != np.count_nonzero(ids)
                        or row["label"] not in (0, 1)
                        or not title
                        or txns[0].get(("title::" + title).encode()) is None):
                    raise ValueError(f"Pair row {idx} does not align with this spectrum cache/config.")
    print(f"[cache] Read-only: {counts[0]:,} spectra; {counts[1]:,} training pairs; {counts[2]:,} validation pairs.", flush=True)
    return [str(p) for p in paths]
