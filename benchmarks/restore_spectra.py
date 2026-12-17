"""Rebuild the NLSearch training MGF from the released pair tables and MassNet Sage ZIPs."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import quote
from zipfile import ZipFile

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nlsearch.constants import H2O, PROTON, RESIDUE_MASS

SOURCES = HERE / "manifests" / "massnet_sources.tsv"
RESIDUE = re.compile(r"([A-Z])([+-]\d+\.\d+)?")


def read_pairs(rows, count, filename, scans):
    """Read one run from one split. Each scan has three consecutive rows."""
    for _ in range(count):
        positive, hard, random = next(rows), next(rows), next(rows)
        scan = int(positive["scan"])
        title = f"File:{filename}_Scan:{scan}"
        if (scan in scans or
                [r["role"] for r in (positive, hard, random)] !=
                ["positive", "hard_decoy", "random_negative"] or
                any(r["title"] != title for r in (positive, hard, random))):
            raise ValueError(f"Incorrect triplet or unexpected scan order at {title}")

        # The hard decoy and the positive have the same precursor charge.
        # The TSV stores observed minus theoretical neutral mass, in Da.
        residues = RESIDUE.findall(hard["peptide_sequence"])
        mass = H2O + sum(RESIDUE_MASS[aa] + float(shift or 0) for aa, shift in residues)
        observed = mass + float(hard["neutral_mass_error_da"])
        scans[scan] = title, positive["peptide_sequence"], observed


def format_spectrum(row, title, sequence, observed):
    mz = float(row["precursor_mz"])
    charge = round(observed / (mz - PROTON))
    if (charge not in (2, 3, 4) or charge not in row["charge"] or
            abs((mz - PROTON) * charge - observed) > 1e-6):
        raise ValueError(f"Cannot recover precursor charge for {title}")

    header = (f"BEGIN IONS\nTITLE={title}\nSCANS={int(row['scan'])}\n"
              f"PEPMASS={mz:.12g}\nCHARGE={charge}+\nSEQ={sequence}\n")
    if row.get("rt") is not None:
        header += f"RTINSECONDS={float(row['rt']) * 60:.9g}\n"
    peaks = "".join(f"{m:.9g} {i:.9g}\n"
                    for m, i in zip(row["mz_array"], row["intensity_array"]))
    return (header + peaks + "END IONS\n\n").encode("ascii")


def restore_run(run, sage_dir, train, val):
    """Return MGF blocks in the original scan order, buffering only one run."""
    filename = "::".join(quote(run[k], safe="._-") for k in ("source_project", "raw_file"))
    scans = {}
    read_pairs(train, int(run["training_spectra"]), filename, scans)
    read_pairs(val, int(run["validation_spectra"]), filename, scans)

    with ZipFile(sage_dir / run["sage_archive"]) as archive:
        data = archive.read(run["sage_member"])
    if hashlib.sha256(data).hexdigest() != run["member_sha256"]:
        raise ValueError(f"Unexpected Parquet checksum: {run['sage_member']}")

    parquet = pq.ParquetFile(io.BytesIO(data))
    columns = ["scan", "precursor_mz", "charge", "mz_array", "intensity_array"]
    if "rt" in parquet.schema_arrow.names:
        columns.append("rt")
    blocks = {}
    for batch in parquet.iter_batches(columns=columns, batch_size=256):
        for row in batch.to_pylist():
            scan = int(row["scan"])
            if scan in scans:
                blocks[scan] = format_spectrum(row, *scans.pop(scan))
    if scans:
        raise ValueError(f"Missing {len(scans)} scans in {run['sage_member']}")
    digest = hashlib.sha256()
    for scan in sorted(blocks):
        block = blocks[scan]
        digest.update(block)
        yield block
    if digest.hexdigest() != run["mgf_sha256"]:
        raise ValueError(f"MGF checksum mismatch for {filename}")


def restore(data_dir, sage_dir):
    output = data_dir / "spectra.mgf"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    outputs = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["outputs"]
    for name in ("train_pairs.tsv", "val_pairs.tsv"):
        if (data_dir / name).stat().st_size != outputs[name]["bytes"]:
            raise ValueError(f"Unexpected file size for {name}; use the original uncompressed TSV")
    with SOURCES.open(encoding="utf-8", newline="") as source:
        runs = list(csv.DictReader(source, delimiter="\t"))
    archives = {r["sage_archive"] for r in runs}
    missing = sorted(name for name in archives if not (sage_dir / name).is_file())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} Sage ZIPs in {sage_dir}: {', '.join(missing)}")

    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        staged = Path(tmp) / output.name
        with (data_dir / "train_pairs.tsv").open(encoding="ascii", newline="") as t, \
             (data_dir / "val_pairs.tsv").open(encoding="ascii", newline="") as v, \
             staged.open("xb") as mgf:
            train = csv.DictReader(t, delimiter="\t")
            val = csv.DictReader(v, delimiter="\t")
            for i, run in enumerate(runs, 1):
                print(f"[{i}/{len(runs)}] {run['sage_member']}", flush=True)
                for block in restore_run(run, sage_dir, train, val):
                    digest.update(block)
                    mgf.write(block)
            if next(train, None) or next(val, None):
                raise ValueError("Unexpected rows after the last run")

        expected = outputs[output.name]
        if staged.stat().st_size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Final MGF does not match manifest.json: {digest.hexdigest()}")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        staged.rename(output)
    print(f"Verified {output}  SHA256: {digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory with train_pairs.tsv, val_pairs.tsv and manifest.json; output goes here")
    parser.add_argument("--sage-dir", type=Path, required=True,
                        help="Directory with the Sage_*.zip archives from PXD071590")
    args = parser.parse_args()
    restore(args.data_dir, args.sage_dir)
