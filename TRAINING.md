# Training the NLSearch scoring model

For database search use the included [weights](weights/nlsearch.pt).
The following steps are only needed to retrain the model.

## 1. Obtain the pairs and spectra

Use the **NLSearch training and validation** deposit, not the separate
nine-species evaluation record. Download `train_pairs.tsv.gz`,
`val_pairs.tsv.gz` and `manifest.json` to `inputs/training/`.
Check the deposit's SHA256SUMS.txt and decompress the two tables there
with gzip or 7-Zip. Do not change line endings, shuffle the tables or
split them again.

Download the 112 distinct files named in the `sage_archive` column of
[massnet_sources.tsv](benchmarks/manifests/massnet_sources.tsv) from
[MassNet, PRIDE PXD071590](https://www.ebi.ac.uk/pride/archive/projects/PXD071590).
Keep the original ZIP names and place the archives in `inputs/sage/`.
The published pairs already encode the target and decoy choices, so
the FragPipe archives are not required to retrieve the peak arrays.

```bash
python -m pip install pyarrow==18.0.0
python benchmarks/restore_spectra.py --data-dir inputs/training --sage-dir inputs/sage
```

The script streams the two splits in run order, matches the project, raw
file and native scan, and writes one spectrum per triplet. It verifies
member and run checksums, then checks the final MGF against the manifest.
Allow space for the archives, 14.83 GB of uncompressed pair tables,
125.35 GB for the reconstructed MGF and additional storage for LMDB caches.
Use a local filesystem that supports hard links.

## 2. Build caches and train

With all four files in `inputs/training/`, start from a single process:

```bash
python train.py --massnet-dir inputs/training --checkpoint-dir results/run01/checkpoints
```

The first run verifies the manifest and builds three LMDB files alongside
the inputs. Do not launch concurrent cache writers. To check one batch
after the caches have been built:

```bash
python train.py --cache-dir inputs/training --smoke-test --batch-size 2 --n-workers 0
```

The smoke test loads a batch, computes the binary cross-entropy loss and
checks the gradients. Only use caches and training checkpoints from trusted
sources. [model.yaml](config/model.yaml) specifies the model and training
settings. The paper used one GPU, 32 data-loader workers, batches of 1,024
pairs and up to 50 epochs. Adjust workers with `--n-workers`. Training is not
bitwise deterministic. To resume use `--resume` with a full Lightning
checkpoint, not the distributed inference-only weights.

## 3. Search with a trained checkpoint

Pass the validation-selected checkpoint to `search.py --checkpoint` and
supply the matching model YAML with `--config`. Keep the dataset-specific
search parameters separate in `--search-config`. See the
[benchmark documentation](benchmarks/README.md) for details.
