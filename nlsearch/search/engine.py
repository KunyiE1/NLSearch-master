"""Stream spectra, rank candidate peptidoforms and filter the top PSMs."""
from __future__ import annotations

import heapq
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from nlsearch.psm.residues import encode_residues
from nlsearch.psm.model import NLSearchModel
from nlsearch.search.database import (
    CandidateMeta,
    build_candidate_bucket_index,
    enumerate_peptides_from_peptide_db,
    retrieve_candidates_by_mass_inmem,
)
from nlsearch.search.peptide_utils import build_prefix_masses, parse_mod_spec
from nlsearch.search.result_io import (
    StreamingSearchWriter,
    check_new_output_paths,
    write_fdr_filtered_best,
)
from nlsearch.search.spectrum_io import SpectrumRecord, load_mgf_spectra


SpectrumCandidates = Tuple[SpectrumRecord, Sequence[CandidateMeta]]
PrefixBuilder = Callable[[str], Tuple[np.ndarray, np.ndarray]]


def load_model(
    checkpoint_path: str | Path,
    config_path: str | Path,
    device: str | torch.device = "cuda",
) -> NLSearchModel:
    print(f"[search] loading NLSearch config: {config_path}", flush=True)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    model = NLSearchModel(
        model_params=dict(config["Model"]["params"]),
        train_params=dict(config.get("Train", {})),
        meta_params=dict(config["Meta"]),
    )
    print(f"[search] loading checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.validate_checkpoint(checkpoint)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _make_prefix_builder(max_pep_len: int, cache_size: int) -> tuple[PrefixBuilder, Callable]:
    def build(annotated_sequence: str) -> Tuple[np.ndarray, np.ndarray]:
        # Masses retain the PTMs; flank embeddings use the same bare sequence
        # codec as the training loader. Both travel in the same candidate row.
        bare, prefix = build_prefix_masses(annotated_sequence, max_pep_len)
        return prefix, encode_residues(bare, max_pep_len)

    if cache_size <= 0:
        return build, lambda: None

    cached = lru_cache(maxsize=cache_size)(build)
    return cached, cached.cache_info


def _candidate_batch(chunk, prefix_builder, device):
    records = [prefix_builder(candidate[1]) for _, _, candidate in chunk]
    prefixes, ids = map(np.stack, zip(*records))
    lengths = np.count_nonzero(ids, axis=1).astype(np.int64, copy=False)
    return tuple(torch.from_numpy(x).to(device) for x in (prefixes, lengths, ids))


def _pair_chunks(
    group: Sequence[SpectrumCandidates],
    batch_size: int,
) -> Iterable[List[Tuple[int, int, CandidateMeta]]]:
    chunk: List[Tuple[int, int, CandidateMeta]] = []
    for spectrum_local_index, (_, candidates) in enumerate(group):
        for candidate_order, candidate in enumerate(candidates):
            chunk.append((spectrum_local_index, candidate_order, candidate))
            if len(chunk) == batch_size:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


def score_spectrum_group(
    model: NLSearchModel,
    group: Sequence[SpectrumCandidates],
    batch_size: int,
    device: torch.device,
    max_pep_len: int,
    top_k: int,
    min_score: float,
    prefix_builder: PrefixBuilder,
    amp: bool = False,
    window_cache: bool = False,
    reencode_winners: bool = False,
) -> List[List[Dict[str, object]]]:
    """Score several spectra together while retaining only top-k PSMs.

    Each distinct spectrum is peak-selected and normalized once. Candidate
    pairs from all spectra in the group are then packed into large GPU batches.
    This keeps the GPU occupied without retaining every scored PSM in memory.
    """
    if not group:
        return []

    raw_mz = torch.from_numpy(np.stack([item[0].raw_mz for item in group]))
    raw_intensity = torch.from_numpy(
        np.stack([item[0].raw_intensity for item in group])
    )
    raw_peak_mask = torch.from_numpy(
        np.stack([item[0].raw_peak_mask for item in group])
    )
    top_mz, normalized_intensity, top_valid = model.prepare_spectrum_batch(
        raw_mz,
        raw_intensity,
        raw_peak_mask,
    )

    # Heap key is (score, -candidate_order). Thus the lowest-scoring and, for
    # exact ties, latest-enumerated candidate is discarded first. This matches
    # the old stable descending sort while keeping only O(spectra * top_k) rows.
    heaps: List[List[Tuple[float, int, Dict[str, object]]]] = [
        [] for _ in group
    ]
    observed_neutral_mass = [spectrum.query_neutral_mass for spectrum, _ in group]
    precursor_charges = torch.tensor(
        [spectrum.charge for spectrum, _ in group],
        dtype=torch.long,
        device=device,
    )
    use_amp = bool(amp and device.type == "cuda")

    with torch.inference_mode():
        if window_cache:
            from nlsearch.psm.window_cache import build_window_cache, select_window_cached
            if amp or model.training:
                raise ValueError("Window cache is for FP32 evaluation only.")
            # Scoped to this spectrum group; no cache survives a spectrum or weight change.
            cache = build_window_cache(model.encoder, top_mz, normalized_intensity, top_valid)
        for chunk in _pair_chunks(group, batch_size):
            spectrum_indices_np = np.fromiter(
                (item[0] for item in chunk),
                dtype=np.int64,
                count=len(chunk),
            )
            spectrum_indices = torch.from_numpy(spectrum_indices_np).to(device)
            prefix_masses, peptide_length, residue_ids = _candidate_batch(chunk, prefix_builder, device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                charges = precursor_charges.index_select(0, spectrum_indices)
                if window_cache:
                    ions = model.build_ion_features(prefix_masses, peptide_length, charges)
                    selected = select_window_cached(
                        model.encoder, cache, spectrum_indices, ions["theoretical_mz"],
                        ions["error_scale"], ions["ion_mask"],
                        return_indices_only=reencode_winners,
                    )
                    if reencode_winners:
                        # Compatibility diagnostic: selection still caches every tail; only
                        # the tiny winning-cell tensor follows the original encoder layout.
                        ok = selected >= 0
                        sid, pid = spectrum_indices[:, None, None], selected.clamp_min(0)
                        residual = ((top_mz[sid, pid] - ions["theoretical_mz"]) / ions["error_scale"]).clamp(-8., 8.)
                        raw = torch.stack(((-0.5 * residual.square()).exp(), normalized_intensity[sid, pid]), dim=1)
                        x = model.encoder.encode_evidence(raw.masked_fill_(~ok[:, None], 0.),
                                                          ok, ions["z2_available"], ions["cleavage_mask"])
                    else:
                        x = model.encoder.pack_evidence(selected, ions["z2_available"], ions["cleavage_mask"])
                    logits = model.encoder.score_cleavages(x, ions["cleavage_mask"], residue_ids)
                else:
                    logits = model.score_candidates(
                        top_mz.index_select(0, spectrum_indices),
                        normalized_intensity.index_select(0, spectrum_indices),
                        top_valid.index_select(0, spectrum_indices),
                        prefix_masses, peptide_length, charges, residue_ids,
                    )

            logits_cpu = logits.float().cpu().numpy()
            scores_cpu = torch.sigmoid(logits.float()).cpu().numpy()
            for item, score_value, logit_value in zip(
                chunk,
                scores_cpu,
                logits_cpu,
            ):
                spectrum_local_index, candidate_order, candidate = item
                score = float(score_value)
                logit = float(logit_value)
                if not np.isfinite(score) or not np.isfinite(logit):
                    raise RuntimeError(
                        "Non-finite NLSearch score for "
                        f"spectrum={group[spectrum_local_index][0].title!r}, "
                        f"candidate={candidate[1]!r}"
                    )
                if score < min_score:
                    continue
                spectrum = group[spectrum_local_index][0]
                neutral_mass = float(candidate[2])
                precursor_mass = observed_neutral_mass[spectrum_local_index]
                ppm_error = (
                    (neutral_mass - precursor_mass)
                    / max(precursor_mass, 1e-8)
                    * 1e6
                )
                row: Dict[str, object] = {
                    "spectrum_index": spectrum.spectrum_index,
                    "title": spectrum.title,
                    "charge": spectrum.charge,
                    "pre_mz": spectrum.pre_mz,
                    "sequence": candidate[0],
                    "search_result": candidate[1],
                    "target_sequence": spectrum.target_sequence,
                    "neutral_mass": neutral_mass,
                    "ppm_error": ppm_error,
                    "score": score,
                    "logit": logit,
                    "protein_id": candidate[3],
                    "is_decoy": candidate[4],
                }
                heap = heaps[spectrum_local_index]
                heap_item = (score, -candidate_order, row)
                if len(heap) < top_k:
                    heapq.heappush(heap, heap_item)
                elif heap_item[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, heap_item)

    ranked: List[List[Dict[str, object]]] = []
    for (spectrum, _), heap in zip(group, heaps):
        ordered = sorted(heap, key=lambda item: item[:2], reverse=True)
        ranked.append([item[2] for item in ordered])
    return ranked


def search_mgf(
    peptide_db_path: str | Path,
    mgf_path: str | Path,
    checkpoint_path: str | Path,
    config_path: str | Path,
    precursor_ppm: float,
    fixed_mods: Optional[str],
    variable_mods: Optional[str],
    max_variable_mods: int,
    decoy_prefix: str,
    batch_size: int,
    spectra_per_batch: int,
    top_k: int,
    output_path: str | Path,
    device: str | torch.device = "cuda",
    min_pep_len: Optional[int] = None,
    max_pep_len: Optional[int] = None,
    min_score: float = 0.0,
    fdr_threshold: float = 1.0,
    label_mods: Optional[str] = None,
    flush_every: int = 1000,
    prefix_cache_size: int = 100000,
    amp: bool = False,
    return_dataframe: bool = False,
    ion_chunk: int = 0,
    limit_spectra: Optional[int] = None,
    window_cache: bool = False,
    reencode_winners: bool = False,
) -> Path | pd.DataFrame:
    """Run a bounded-memory NLSearch search on an MGF file."""
    if ion_chunk not in (0, 1, 2, 4, 8, 16):
        raise ValueError("ion_chunk must be 0, 1, 2, 4, 8 or 16")
    if window_cache and (ion_chunk or amp):
        raise ValueError("--window-cache is a separate FP32 search path; use without --ion-chunk or --amp")
    if reencode_winners and not window_cache:
        raise ValueError("--reencode-winners requires --window-cache")
    if not np.isfinite(precursor_ppm) or precursor_ppm <= 0:
        raise ValueError("precursor_ppm must be finite and positive")
    if not 0 <= fdr_threshold <= 1:
        raise ValueError("fdr must be a fraction between 0 and 1.")
    if limit_spectra is not None and limit_spectra < 1:
        raise ValueError("limit_spectra must be positive")
    if limit_spectra is not None:
        print(f"[benchmark] First {limit_spectra} valid spectra only; no dataset FDR will be computed.", flush=True)
    compute_fdr = limit_spectra is None and fdr_threshold < 1.0
    if min(batch_size, spectra_per_batch, top_k, flush_every) < 1:
        raise ValueError(
            "batch_size, spectra_per_batch, top_k and flush_every must be at least 1"
        )

    output_path = Path(output_path)
    best_path = output_path.with_name(output_path.stem + ".best.tsv")
    fdr_best_path = output_path.with_name(
        output_path.stem + f".fdr_{fdr_threshold * 100:g}.best.tsv"
    )
    check_new_output_paths(
        output_path,
        best_path,
        *([fdr_best_path] if compute_fdr else []),
    )

    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    meta = config["Meta"]
    cpu_pre_topk = int(meta.get("cpu_pre_topk", 1024))
    max_mz = float(meta["max_mz"])
    model_width = int(meta["max_pep_len"])
    if max_pep_len is None:
        max_pep_len = model_width
    if not 1 <= max_pep_len <= model_width:
        raise ValueError(f"Search max_pep_len={max_pep_len} must be between 1 and trained width {model_width}.")
    if min_pep_len is None:
        min_pep_len = int(meta.get("min_pep_len", 0))
    min_n_peaks = int(meta.get("min_npeaks", 0))

    fixed_mod_map = parse_mod_spec(fixed_mods)
    variable_mod_map = parse_mod_spec(variable_mods)
    label_mod_map = parse_mod_spec(label_mods)
    print(
        f"[search] precursor_ppm={precursor_ppm} top_k={top_k} "
        f"batch_size={batch_size} spectra_per_batch={spectra_per_batch} "
        f"amp={amp}",
        flush=True,
    )
    print(
        f"[search] fixed_mods={fixed_mod_map} "
        f"variable_mods={variable_mod_map} label_mods={label_mod_map}",
        flush=True,
    )

    # Reject a peak-only or incompatible checkpoint before spending minutes
    # indexing a potentially very large FASTA.
    device = torch.device(device)
    model = load_model(checkpoint_path, config_path, device=device)
    candidate_iter = enumerate_peptides_from_peptide_db(
        peptide_db_path=peptide_db_path,
        fixed_mods=fixed_mod_map,
        variable_mods=variable_mod_map,
        min_len=min_pep_len,
        max_len=max_pep_len,
        max_variable_mods=max_variable_mods,
        decoy_prefix=decoy_prefix,
        max_pep_len=max_pep_len,
        label_mods=label_mod_map,
    )
    print("[search] building in-memory candidate index...", flush=True)
    metas, buckets = build_candidate_bucket_index(candidate_iter)
    decoy_counts = Counter(candidate[4] for candidate in metas)
    print(
        f"[search] indexed: {len(metas)} candidates "
        f"({decoy_counts.get(False, 0)} target, "
        f"{decoy_counts.get(True, 0)} decoy) in {len(buckets)} mass buckets",
        flush=True,
    )

    if compute_fdr and not decoy_counts.get(True):
        print("[search] no decoys in the database; skipping FDR estimation.", flush=True)
        compute_fdr = False

    if window_cache:
        print("[search] window_cache=on: reuse clipped-tail embeddings across candidates", flush=True)
        if reencode_winners:
            print("[search] reencode_winners=on: historical downstream evidence layout", flush=True)
    if ion_chunk:
        if not hasattr(model.encoder, "select_cells_for_search"):
            raise RuntimeError("Missing parallel selector; check the model and library versions.")
        model.encoder.search_ion_chunk = ion_chunk
        print(f"[search] skipping unavailable 2+ fragment slots; ion_chunk={ion_chunk}", flush=True)
    prefix_builder, prefix_cache_info = _make_prefix_builder(
        max_pep_len=model_width,
        cache_size=prefix_cache_size,
    )

    n_valid_spectra = 0
    n_candidate_pairs = 0
    print(f"[search] streaming top-k results to: {output_path}", flush=True)
    print(f"[search] streaming best-hit results to: {best_path}", flush=True)
    print(f"[search] scoring spectra from MGF: {mgf_path}", flush=True)

    def process_group(
        writer: StreamingSearchWriter,
        group: List[SpectrumCandidates],
    ) -> None:
        nonlocal n_candidate_pairs
        n_candidate_pairs += sum(len(candidates) for _, candidates in group)
        ranked_group = score_spectrum_group(
            model=model,
            group=group,
            batch_size=batch_size,
            device=device,
            max_pep_len=max_pep_len,
            top_k=top_k,
            min_score=min_score,
            prefix_builder=prefix_builder,
            amp=amp,
            window_cache=window_cache,
            reencode_winners=reencode_winners,
        )
        for ranked_rows in ranked_group:
            writer.write_spectrum(ranked_rows, top_k=top_k)

    benchmark = limit_spectra is not None or ion_chunk != 0 or window_cache
    if benchmark and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if benchmark:
        started = perf_counter()
    spectra = load_mgf_spectra(mgf_path, max_mz=max_mz, cpu_pre_topk=cpu_pre_topk,
                               min_peaks=min_n_peaks)
    with StreamingSearchWriter(output_path, flush_every=flush_every) as writer:
        group: List[SpectrumCandidates] = []
        for spectrum in tqdm(
            spectra if limit_spectra is None else islice(spectra, limit_spectra),
            desc="search spectra",
            unit="spectrum",
        ):
            candidates = retrieve_candidates_by_mass_inmem(
                metas,
                buckets,
                spectrum.query_neutral_mass,
                precursor_ppm,
            )
            group.append((spectrum, candidates))
            n_valid_spectra += 1
            if len(group) >= spectra_per_batch:
                process_group(writer, group)
                group = []
        if group:
            process_group(writer, group)

    if benchmark:
        memory = ""
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            memory = f" peak_allocated_GiB={torch.cuda.max_memory_allocated(device) / 2**30:.3f}"
        elapsed = perf_counter() - started
        mode = "window_cache=on" if window_cache else f"ion_chunk={ion_chunk}"
        print(f"[benchmark] {mode} search_loop_s={elapsed:.3f} "
              f"spectra/s={n_valid_spectra / elapsed:.2f} pairs/s={n_candidate_pairs / elapsed:.2f}"
              f"{memory} (excludes index/model loading and FDR)", flush=True)

    print(f"[search] total valid spectra searched: {n_valid_spectra}", flush=True)
    print(f"[search] total candidate PSMs scored: {n_candidate_pairs}", flush=True)
    print(
        f"[search] saved {writer.n_rows} top-k rows and {writer.n_best} best hits",
        flush=True,
    )
    cache_info = prefix_cache_info()
    if cache_info is not None:
        print(f"[search] prefix-mass and residue-ID cache: {cache_info}", flush=True)

    del model, metas, buckets, candidate_iter
    if writer.n_best and compute_fdr:
        print("[search] computing global FDR from best-hit numeric columns only", flush=True)
        kept = write_fdr_filtered_best(best_path, fdr_best_path, fdr_threshold)
        print(
            f"[search] saved FDR-controlled results to: {fdr_best_path} "
            f"(spectra passing: {kept})",
            flush=True,
        )

    if return_dataframe:
        return pd.read_csv(output_path, sep="\t", float_precision="round_trip")
    return output_path


__all__ = [
    "load_model",
    "score_spectrum_group",
    "search_mgf",
]
