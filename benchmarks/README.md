# Benchmark inputs and search settings

Use [evaluation_inputs.tsv](manifests/evaluation_inputs.tsv) to match a dataset
to its spectra and predigested peptide database. Each row records a filename,
source project, UniProt proteome, uncompressed size in bytes and SHA-256 digest.
The project accession identifies the matching directory under
[search_configurations](search_configurations/). Spectra, databases and
third-party search engines are not bundled here.

| Experiment | Inputs | Evaluation |
| --- | --- | --- |
| `search_accuracy` | 10,000 annotated spectra per species, nine target-only peptide databases | Top-ranked peptidoform against the `SEQ` annotation, with I and L treated as equivalent |
| `FDR_control` | 605,636 spectra across five datasets, including phosphopeptide-enriched HeLa | Target–decoy competition at the PSM level |
| `expanded_ions` | The same FDR inputs except HeLa | Additional MSFragger fragment-ion series |

The nine-species benchmark originates from [MassIVE MSV000081382](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=b7789710a31f488c9a74eb3e3b6f61eb).
Use the **nine MGF and nine FASTA files** from [Figshare](https://doi.org/10.6084/m9.figshare.34885839.v1)
listed by file ID in the manifest. The training pairs in that deposit are
not used by NLSearch. The target-only databases include the ground-truth
peptide backbones missing from the original digests.

For FDR evaluation, the raw runs are in [PRIDE](https://www.ebi.ac.uk/pride/archive/)
under PXD012708, PXD001364, PXD000498, PXD001468 and PXD000612. The manifest
identifies the **processed** MGF files (at least 64 peaks, precursor charge
2–4) and target–decoy peptide databases, not the raw files. HEK293 and HeLa
use the same human FASTA. The peptide databases are ready for search:
do not digest them again or generate additional decoys.

## Example: NLSearch on the Bacillus benchmark

From the repository root, create `inputs/` and `results/` and place the
Bacillus MGF and FASTA files in `inputs/`. Run:

```sh
python search.py --mgf inputs/high.bacillus.PXD004565_len7_32_mod_within_scope_10000.mgf \
  --peptide-fasta inputs/for_bacillus_test_inscope_peptide.fasta \
  --checkpoint weights/nlsearch.pt --config config/model.yaml \
  --search-config benchmarks/search_configurations/NLSearch/search_accuracy/Bacillus_PXD004565/search.yaml \
  --output results/Bacillus.tsv
```

For another dataset, change both inputs, the search configuration and
the output path. All searches use the same NLSearch model and weights.

## Other engines

The folders contain the input settings used for each experiment. File paths
are relative to the repository root. Command templates assume third-party
tools are installed separately.

- **MSFragger 4.4.1:** use `fragger.params` with the corresponding spectra.
- **Sage 0.14.7:** use `sage_config.json`. FDR searches use one filtered MGF
  per run. If starting from the combined MGF, group complete spectrum blocks
  by the raw file in `TITLE` and use the filenames in `mzml_paths`.
- **MS-GF+ 2024.03.26:** use `command.txt` and the adjacent modifications
  file. The templates expect `tools/MSGFPlus.jar`. For Mouse, M. mazei,
  Ricebean, Tomato and Yeast, convert the annotated MGF to mzML first.
- **DeepSearch 1.0:** use `command.txt` with the adjacent YAML file.
  The templates expect a DeepSearch checkout under `tools/DeepSearch/`,
  its pretrained weights and an environment with DeepSearch installed.

## Training and validation

[training_and_validation_runs.tsv](manifests/training_and_validation_runs.tsv)
lists the 1,710 runs from 112 projects that contributed examples from
[MassNet, PXD071590](https://www.ebi.ac.uk/pride/archive/projects/PXD071590).
Identify each run by source project and case-folded raw filename. For each
split, one spectrum contributes three pairs: one positive, one hard negative
and one random negative. Run counts describe the split; they do not replace
the individual pair assignments.
