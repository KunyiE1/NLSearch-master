"""Stream a completed MassNet MGF/TSV dataset to the NLSearch cache format."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import warnings
from pathlib import Path


import lmdb
import yaml
from pyteomics import mgf

from nlsearch.psm.dataset import (
    LMDB_CACHE_VERSION,
    LMDB_ENV_CACHE,
    PAIR_LMDB_CACHE_VERSION,
    PairTablePSMDataset,
    PositivePairPSMDataset,
)

MIB = 1024**2
GIB = 1024**3
NAMES = ("spectra.mgf", "train_pairs.tsv", "val_pairs.tsv")
PAIR_FIELDS = {"title", "filename", "scan", "peptide_sequence", "label", "role"}
ROLE_LABEL = {"positive": "1", "hard_decoy": "0", "random_negative": "0"}


class RecordCodec(PositivePairPSMDataset):
    """Reuse the stock encoding helpers without initializing a Dataset or cache."""

    def __init__(self, config):
        self._env = None
        self.min_n_peaks = int(config.get("min_npeaks", 0))
        self.min_pep_len = int(config.get("min_pep_len", 0))
        self.max_pep_len = int(config["max_pep_len"])


def spectrum_rows(path: Path, codec: RecordCodec):
    with mgf.MGF(str(path)) as spectra:
        for i, spectrum in enumerate(spectra, 1):
            record = codec._build_spectrum_record_from_params(spectrum.get("params") or {}, spectrum)
            if record is None or not record["title"]:
                raise ValueError(f"{path.name}:{i}: missing title or fewer peaks than configured")
            key = codec._build_spectrum_key(record["title"], record["filename"], record["scan"])
            # Exactly the fields consumed by PairTablePSMDataset._get_record.
            value = {field: record[field] for field in ("mz_array", "intensity_array", "charge", "pre_mz")}
            yield key.encode(), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def pair_rows(path: Path, codec: RecordCodec, spectra_path: Path):
    with (lmdb.open(str(spectra_path), subdir=False, readonly=True, lock=False) as env,
          env.begin(buffers=True) as spectra,
          path.open(encoding="utf-8", newline="") as f):
        reader = csv.DictReader(f, delimiter="\t")
        if not PAIR_FIELDS.issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or repeated MassNet pair fields: {path}")
        previous_title, roles = None, set()
        for i, row in enumerate(reader):
            title, filename, scan = (row[name] for name in ("title", "filename", "scan"))
            role = row["role"]
            if not (title and filename and scan and role in ROLE_LABEL and row["label"] == ROLE_LABEL[role]):
                raise ValueError(f"{path.name}:{i+2}: invalid title, run, scan or role/label")
            if title != f"File:{filename}_Scan:{scan}":
                raise ValueError(f"{path.name}:{i+2}: title does not agree with run/scan")
            if title != previous_title:
                if previous_title is not None and roles != ROLE_LABEL.keys():
                    raise ValueError(f"{path.name}:{i+2}: incomplete triplet {previous_title}")
                key = codec._build_spectrum_key(title, filename, scan)
                if spectra.get(key.encode()) is None:
                    raise ValueError(f"{path.name}:{i+2}: missing spectrum {title}")
                previous_title, roles = title, set()
            if role in roles:
                raise ValueError(f"{path.name}:{i+2}: repeated role in triplet {title}")
            roles.add(role)
            peptide = row["peptide_sequence"]
            seq, shifts = codec._parse_annotated_seq(peptide)
            if not codec.min_pep_len <= len(seq) <= codec.max_pep_len:
                raise ValueError(f"{path.name}:{i+2}: peptide length would be filtered by config")
            value = dict(title=title, filename=filename, scan=scan, peptide_sequence=peptide,
                         label=float(row["label"]), prefix_masses=codec._build_prefix_masses(seq, shifts))
            yield str(i).encode(), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        if previous_title is None or roles != ROLE_LABEL.keys():
            raise ValueError(f"{path.name}: empty split or incomplete final triplet")


def commit_chunk(env, entries, dest: Path, max_map: int, reserve: int):
    while True:
        try:
            with env.begin(write=True) as txn:
                for key, value in entries:
                    if not txn.put(key, value, overwrite=False):
                        raise ValueError(f"Duplicate cache key in {dest.name}: {key!r}")
            return
        except lmdb.MapFullError:
            old = env.info()["map_size"]
            target = min(max_map, max(old + 64 * MIB, old + old // 2))
            if target <= old:
                raise ValueError(f"{dest.name} reached its map limit; raise --max-map-gib") from None
            # On Windows LMDB may extend the on-disk file when reserving the map.
            required = (target - dest.stat().st_size) if os.name == "nt" else min(target - old, GIB)
            if shutil.disk_usage(dest.parent).free < max(0, required) + reserve:
                raise OSError(f"Not enough free space to expand {dest.name} while retaining disk reserve") from None
            env.set_mapsize(target)
            print(f"[map] {dest.name}: {target / MIB:.0f} MiB", flush=True)


def write_cache(dest: Path, source: Path, rows, expected: int, version: str,
                config_sha: str, manifest_sha: str, args):
    initial_map = args.initial_map_mib * MIB
    max_map = args.max_map_gib * GIB
    reserve = args.reserve_disk_mib * MIB
    if shutil.disk_usage(dest.parent).free < initial_map + reserve:
        raise OSError(f"Not enough free space to create {dest.name} while retaining disk reserve")
    count = 0
    batch, batch_bytes = [], 0
    with lmdb.open(str(dest), subdir=False, map_size=initial_map, max_readers=256) as env:
        for key, val in rows:
            size = len(key) + len(val)
            if batch and (len(batch) >= args.chunk_rows or batch_bytes + size > args.chunk_mib * MIB):
                commit_chunk(env, batch, dest, max_map, reserve)
                batch, batch_bytes = [], 0
            batch.append((key, val))
            batch_bytes += size
            count += 1
            if count % 100000 == 0:
                print(f"[write] {dest.name}: {count:,}/{expected:,}", flush=True)
        if count != expected:
            raise ValueError(f"{source.name}: expected {expected:,} rows from manifest, found {count:,}")
        batch.extend((key.encode(), value.encode()) for key, value in {
            "__length__": str(count), "__source__": str(source.resolve()), "__cache_version__": version,
            "__config_sha256__": config_sha, "__massnet_manifest_sha256__": manifest_sha,
        }.items())
        commit_chunk(env, batch, dest, max_map, reserve)
        env.sync()
    with lmdb.open(str(dest), subdir=False, readonly=True, lock=False) as env:
        with env.begin() as txn:
            if int(txn.get(b"__length__")) != expected or txn.stat()["entries"] != expected + 5:
                raise ValueError(f"Cache count verification failed: {dest}")
    print(f"[done] {dest.name}: {count:,} rows", flush=True)


def verify_reader(stage: Path, config, expected):
    # Use a separate read-only cache path so the stock reader cannot attempt to
    # build an LMDB from the original text during this check.
    for split, count in zip(("train_pairs", "val_pairs"), expected[1:]):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"(Pair )?LMDB source mismatch")
            check = PairTablePSMDataset(str(stage / (split + ".lmdb")), str(stage / "spectra.lmdb"), config)
        try:
            if len(check) != count:
                raise ValueError(f"Stock loader count mismatch for {split}")
            for i in sorted({0, count // 2, count - 1}):
                check._get_record(i)
        finally:
            # PairTablePSMDataset stores read handles in a process-global cache.
            # Close and remove those temporary-stage handles before publication.
            for attr, path in (("_env", stage / "spectra.lmdb"), ("_pair_env", stage / (split + ".lmdb"))):
                entry = LMDB_ENV_CACHE.pop(str(path.resolve()), None)
                if entry is not None:
                    entry.close()
                setattr(check, attr, None)


def verify_transfer(path: Path, entry):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 * MIB), b""):
            digest.update(block)
    if digest.hexdigest() != entry.get("sha256"):
        raise ValueError(f"SHA-256 mismatch for {path.name}; retransmit the original file in binary mode.")
    print(f"[sha256] {path.name}: OK", flush=True)


def verify_existing(paths, sources, counts, config_sha, manifest_sha, config):
    versions = (LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION)
    for path, source, count, version in zip(paths, sources, counts, versions):
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked cache: {path}; will not overwrite or automatically rebuild it.")
        expected = {"__length__": str(count), "__config_sha256__": config_sha,
                    "__massnet_manifest_sha256__": manifest_sha, "__cache_version__": version,
                    "__source__": str(source.resolve())}
        with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
            if (txn.stat()["entries"] != count + len(expected) or
                    any(txn.get(k.encode()) != v.encode() for k, v in expected.items())):
                raise ValueError(f"Incomplete or unrelated cache: {path}; training not started.")
    verify_reader(paths[0].parent, config, counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Completed output containing manifest.json and the three text files")
    parser.add_argument("--config", required=True, type=Path, help="The same NLSearch YAML used for training")
    parser.add_argument("--output-dir", type=Path, help="Defaults to --data-dir")
    parser.add_argument("--initial-map-mib", type=int, default=64)
    parser.add_argument("--max-map-gib", type=int, default=512, help="Upper bound per LMDB, not allocated up front")
    parser.add_argument("--reserve-disk-mib", type=int, default=2048)
    parser.add_argument("--chunk-rows", type=int, default=2000)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--verify-sha256", action="store_true",
                        help="Check all three uploaded text files against manifest hashes before conversion")
    parser.add_argument("--reuse-complete", action="store_true",
                        help="If all three matching caches already exist, validate and reuse; never overwrite")
    args = parser.parse_args(argv)
    if (min(args.initial_map_mib, args.max_map_gib, args.chunk_rows, args.chunk_mib) < 1
            or args.initial_map_mib * MIB > args.max_map_gib * GIB or args.reserve_disk_mib < 0):
        parser.error("Invalid map, reserve or chunk limits")

    data = args.data_dir.resolve(strict=True)
    output = (args.output_dir or data).resolve()
    paths = [data / name for name in NAMES]
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)["Meta"]
    manifest_bytes = (data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("status") != "complete":
        parser.error("Dataset manifest does not say status=complete")
    audit = manifest["audit"]
    expected = [audit["train_triplets"] + audit["val_triplets"],
                3 * audit["train_triplets"], 3 * audit["val_triplets"]]
    if min(expected) < 1 or sum(expected[1:]) != audit["pair_rows"]:
        parser.error("Invalid manifest train/validation counts")
    for path in paths:
        if path.stat().st_size != manifest["outputs"][path.name]["bytes"]:
            parser.error(f"Source size does not match manifest: {path}")
        if args.verify_sha256:
            verify_transfer(path, manifest["outputs"][path.name])
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    codec = RecordCodec(config)
    output.mkdir(parents=True, exist_ok=True)
    final = [output / path.with_suffix(".lmdb").name for path in paths]
    if args.reuse_complete and any(os.path.lexists(path) for path in final):
        verify_existing(final, paths, expected, config_sha, manifest_sha, config)
        print("[reuse] Three complete server caches match this manifest and configuration.", flush=True)
        return
    for path in final:
        if os.path.lexists(path) or os.path.lexists(f"{path}-lock"):
            parser.error(f"Will not overwrite an existing LMDB or lock: {path}")

    with tempfile.TemporaryDirectory(prefix=".massnet-lmdb-", dir=output) as work:
        stage = Path(work).resolve()
        if stage.parent != output:
            raise RuntimeError(f"Unsafe staging directory: {stage}")
        staged = [stage / path.name for path in final]
        rows = (spectrum_rows(paths[0], codec), *(pair_rows(path, codec, staged[0]) for path in paths[1:]))
        for dest, src, iterator, count, version in zip(staged, paths, rows, expected,
                                                       (LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION, PAIR_LMDB_CACHE_VERSION)):
            try:
                write_cache(dest, src, iterator, count, version, config_sha, manifest_sha, args)
            finally:
                iterator.close()
        verify_reader(stage, config, expected)
        # Same-volume hard links publish the complete files and fail if a
        # destination appeared while we were writing. No existing file is replaced.
        for src, dest in zip(staged, final):
            os.link(src, dest)
            print(f"[published] {dest}", flush=True)


if __name__ == "__main__":
    main()
