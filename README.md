# NLSearch

NLSearch searches tandem mass spectra against a **predigested peptide FASTA**.
It enumerates peptidoforms within the specified modification settings, filters
candidates by precursor mass and scores each spectrum–peptide pair. A neural
network combines evidence from b and y ions with and without neutral losses
at each cleavage, then integrates the cleavage representations along the
candidate sequence.

The [trained weights](weights/nlsearch.pt) are included. No training data,
external search engine or account is needed to run the example.

## Quick start

Run the commands from the root of this repository in a clean Python 3.10
environment. Install PyTorch 2.4.0 for your hardware, then the remaining
[dependencies](requirements.txt). For a CPU installation:

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python search.py --mgf examples/example.mgf --peptide-fasta examples/peptides.fasta --output results/demo.tsv --device cpu
```

The two synthetic spectra should return `APELTGSVK` and
`GENM+15.995STALPQK`, respectively. Compare `results/demo.best.tsv` with
[the expected CPU output](examples/expected.best.tsv). Small numerical
differences between devices are possible. The example tests ranking, not
FDR accuracy. It is too small for meaningful FDR estimation.

## Search your own data

Supply an MGF file with precursor mass-to-charge ratio (`PEPMASS`) and
`CHARGE` for each spectrum and a FASTA with **one unmodified peptide per
record**, not full proteins. Use unique identifiers. For FDR estimation,
include both target and decoy peptides in the same FASTA; by default decoy
headers begin with `>DECOY_`. NLSearch does not create decoys for you.

```bash
python search.py --mgf inputs/sample.mgf --peptide-fasta inputs/peptides.fasta --output results/sample.tsv
```

- The default [search settings](config/search.yaml) use a ±10 ppm precursor
  tolerance, lengths 7–32, fixed C+57.021 and variable M+15.995, with up to
  two variable modifications per peptide. Use
  `--search-config config/search_phospho.yaml` to also consider phosphorylation
  of S, T and Y with the same weights.
- Use `--device cpu` or `--device cuda`. Without an override the program uses
  CUDA if available. The in-memory candidate index can be large; for low GPU
  memory reduce `--batch-size` and `--spectra-per-batch`.
- `--top-k` controls the number of reported candidates. Use `--fdr 0.001`
  for 0.1% PSM-level FDR. Use `--fdr 1` to skip FDR filtering. Run
  `python search.py --help` for the full interface.
- Use a **new output name** for each run. Existing results are not overwritten.

### Reading the output

| Default example filename | Contents |
| --- | --- |
| `demo.tsv` | Up to ten ranked PSMs per spectrum with eligible candidates |
| `demo.best.tsv` | The highest-scoring PSM for each such spectrum |
| `demo.fdr_1.best.tsv` | Best PSMs passing 1% PSM-level FDR, including decoys |

`search_result` is the predicted peptidoform. `target_sequence` is the optional
annotation copied from the MGF, not the prediction. Larger `score` means a
better match. For identification counts, use only rows with `is_decoy=False`
in the filtered file. FDR is estimated from cumulative decoy/target counts
at distinct score thresholds, keeping ties together across spectra. No FDR
file is generated for a target-only database, an empty best-hit list, a
limited run or a disabled filter.

## Reproducibility

- [Benchmark datasets, input checksums and search settings](benchmarks/README.md)
- [Training data, spectrum reconstruction and training](TRAINING.md)
- Run `python -m unittest discover -s tests -v` from this directory for tests
  covering the model, training caches, search and score thresholds. Some
  tests require CUDA or a Unix process model.
- Tested on Windows with Python 3.10.20 and PyTorch 2.4.0 (CUDA 12.1 build),
  including CPU and GPU searches. The released checkpoint contains the
  selected model state and a signature for checking the model configuration;
  it does not contain optimiser state or training paths.
