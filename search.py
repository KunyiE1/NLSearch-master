from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent

from nlsearch.search.engine import search_mgf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search an MGF with the NLSearch scorer."
    )
    parser.add_argument("--mgf", required=True)
    parser.add_argument("--checkpoint", default=str(ROOT / "weights" / "nlsearch.pt"))
    parser.add_argument(
        "--config", default=str(ROOT / "config" / "model.yaml"),
        help="NLSearch model YAML (must match the checkpoint).",
    )
    parser.add_argument("--search-config", default=None)
    parser.add_argument(
        "--peptide-fasta",
        required=True,
        help="Pre-digested peptide FASTA; target/decoy status comes from its IDs.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precursor-ppm", type=float, help="Override candidate neutral-mass half-window (ppm).")
    parser.add_argument("--top-k", type=int, help="Override the number of ranked hits saved per spectrum.")
    parser.add_argument("--window-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="Cache each spectrum peak's clipped-tail embedding and score (FP32 search only).")
    parser.add_argument("--reencode-winners", action="store_true",
                        help="With --window-cache only: retain the baseline post-selection encoder call.")
    parser.add_argument("--ion-chunk", type=int, choices=(0, 1, 2, 4, 8, 16), default=0,
                        help="0: original scorer; 1: skip unavailable 2+ fragment slots; "
                             "2/4/8/16: additionally vectorize that many hypotheses (search only).")
    parser.add_argument("--limit-spectra", type=int, metavar="N",
                        help="Benchmark only the first N valid spectra without FDR estimation.")
    parser.add_argument("--fdr", type=float, help="PSM q-value cutoff as a fraction, e.g. 0.01. Use 1 to skip filtering.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="PSM pairs per GPU forward pass; overrides Search.batch_size.",
    )
    parser.add_argument(
        "--spectra-per-batch",
        type=int,
        default=None,
        help="Distinct spectra preprocessed together; overrides YAML.",
    )
    parser.add_argument("--flush-every", type=int, default=None)
    parser.add_argument("--prefix-cache-size", type=int, default=None)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable FP16 autocast. Float32 is recommended for FDR ranking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    search_config_path = Path(
        args.search_config
        or Path(args.config).with_name("search.yaml")
    )
    with search_config_path.open("r", encoding="utf-8") as handle:
        search_cfg = yaml.safe_load(handle)
    search_params = dict(search_cfg["Search"])
    mods_cfg = dict(search_cfg.get("Mods", {}))

    fdr_threshold = (
        args.fdr
        if args.fdr is not None
        else float(search_params.get("fdr", 1.0))
    )
    amp = args.amp if args.amp is not None else bool(search_params.get("amp", False))
    window_cache = args.window_cache
    if window_cache is None:
        window_cache = not (args.ion_chunk or amp)
    search_mgf(
        peptide_db_path=args.peptide_fasta,
        mgf_path=args.mgf,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        precursor_ppm=args.precursor_ppm if args.precursor_ppm is not None else float(search_params.get("precursor_ppm", 10.0)),
        fixed_mods=mods_cfg.get("fixed"),
        variable_mods=mods_cfg.get("variable"),
        max_variable_mods=int(search_params.get("max_variable_mods", 2)),
        decoy_prefix=str(search_params.get("decoy_prefix", "DECOY_")),
        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else int(search_params.get("batch_size", 1024))
        ),
        spectra_per_batch=(
            args.spectra_per_batch
            if args.spectra_per_batch is not None
            else int(search_params.get("spectra_per_batch", 32))
        ),
        top_k=args.top_k if args.top_k is not None else int(search_params.get("top_k", 10)),
        ion_chunk=args.ion_chunk,
        window_cache=window_cache,
        reencode_winners=args.reencode_winners,
        limit_spectra=args.limit_spectra,
        output_path=args.output,
        device=args.device,
        min_pep_len=(
            int(search_params["min_pep_len"])
            if search_params.get("min_pep_len") is not None
            else None
        ),
        max_pep_len=(
            int(search_params["max_pep_len"])
            if search_params.get("max_pep_len") is not None
            else None
        ),
        min_score=float(search_params.get("min_score", 0.0)),
        fdr_threshold=fdr_threshold,
        label_mods=mods_cfg.get("label"),
        flush_every=(
            args.flush_every
            if args.flush_every is not None
            else int(search_params.get("flush_every", 1000))
        ),
        prefix_cache_size=(
            args.prefix_cache_size
            if args.prefix_cache_size is not None
            else int(search_params.get("prefix_cache_size", 100000))
        ),
        amp=amp,
    )


if __name__ == "__main__":
    main()
