"""Inference-only reuse for the clipped Gaussian, with no cutoff on eligible peaks."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SpectrumWindowCache:
    # All arrays are indexed by distinct spectrum, not candidate PSM.
    sorted_mz: torch.Tensor
    sorted_to_original: torch.Tensor
    intensity: torch.Tensor
    far_evidence: torch.Tensor  # [S,P,E+1] in original peak order
    prefix: torch.Tensor  # max key strictly to the left of this boundary
    suffix: torch.Tensor  # max key at or to the right of this boundary


# Bound the temporary arrays even when *every* peak lies within every window.
_MAX_NEAR_CELLS = 262144


def _key(score, original, peaks):
    # For finite nonnegative FP32 scores the IEEE bit pattern sorts like the
    # float. Pack the reversed original ID as a low part so a tie goes to the
    # first ORIGINAL peak, independent of m/z sorting or parallel reduction.
    # A valid zero score has a nonzero low part; 0 is the invalid sentinel.
    return score.contiguous().view(torch.int32).long() * (peaks + 1) + (peaks - original)


def _original(key, peaks):
    return (peaks - key.remainder(peaks + 1)).clamp_max(peaks - 1)


def _encode(scorer, cells):
    embedding = scorer.cell_encoder(cells)
    score = cells[:, :1] * scorer.peak_selector(embedding).sigmoid()
    return torch.cat((embedding, score), dim=1)


def _require_inference(scorer, tensor):
    if scorer.training or tensor.dtype != torch.float32 or torch.is_autocast_enabled(tensor.device.type):
        raise ValueError("window cache requires eval mode and FP32 without autocast")


@torch.no_grad()
def build_window_cache(scorer, top_mz, normalized_intensity, top_valid):
    """Score each spectrum peak at g=exp(-32) once, retaining its embedding."""
    _require_inference(scorer, top_mz)
    if (top_mz.ndim != 2 or top_mz.shape[1] < 1 or normalized_intensity.shape != top_mz.shape
            or normalized_intensity.dtype != torch.float32 or top_valid.shape != top_mz.shape
            or top_valid.dtype != torch.bool):
        raise ValueError("expected aligned [spectra,peaks] FP32 inputs and a boolean mask")
    s, p = top_mz.shape
    g_floor = torch.full_like(normalized_intensity, -32.).exp()
    cells = torch.stack((g_floor, normalized_intensity), dim=1).unsqueeze(2)
    far = _encode(scorer, cells).squeeze(2).transpose(1, 2).contiguous()
    mz, order = top_mz.masked_fill(~top_valid, float("inf")).sort(dim=1)
    ids = torch.arange(p, device=top_mz.device).expand(s, p)
    keys = _key(far[:, :, -1], ids, p).masked_fill_(~top_valid, 0).gather(1, order)
    pad = torch.zeros_like(keys[:, :1])
    prefix = torch.cat((pad, keys.cummax(1).values), dim=1)
    suffix = torch.cat((keys.flip((1,)).cummax(1).values.flip((1,)), pad), dim=1)
    return SpectrumWindowCache(mz, order, normalized_intensity, far, prefix, suffix)


@torch.no_grad()
def select_window_cached(scorer, cache, spectrum_indices, theoretical_mz, error_scale, ion_mask,
                         *, return_indices=False, return_indices_only=False):
    """Return the selected [embedding,score] for each slot, and optionally its original peak ID."""
    _require_inference(scorer, theoretical_mz)
    b, h, c = theoretical_mz.shape
    if (error_scale.shape != theoretical_mz.shape or error_scale.dtype != torch.float32
            or ion_mask.shape != theoretical_mz.shape or ion_mask.dtype != torch.bool
            or spectrum_indices.shape != (b,) or spectrum_indices.dtype != torch.long):
        raise ValueError("unaligned window-cache query arrays")
    p = cache.sorted_mz.shape[1]
    q_per_psm = h * c
    center = theoretical_mz.reshape(b, q_per_psm)
    scale = error_scale.reshape_as(center)
    valid = ion_mask.reshape_as(center)
    # Searching inclusively at the rounded endpoints is conservative: an FP32
    # mz strictly between the real endpoints cannot lie outside those rounded
    # endpoints. Boundary candidates below are classified via the ORIGINAL
    # subtraction/division; those that clip reuse the cached tail embedding.
    mz = cache.sorted_mz.index_select(0, spectrum_indices)
    radius = scale * 8.
    lo = torch.searchsorted(mz, center - radius)
    hi = torch.searchsorted(mz, center + radius, right=True)
    sp = spectrum_indices[:, None]
    winner = torch.maximum(cache.prefix[sp, lo], cache.suffix[sp, hi]).masked_fill_(~valid, 0)
    if not return_indices_only:
        far_idx = _original(winner, p)
        result = cache.far_evidence[sp, far_idx].masked_fill_((winner == 0)[:, :, None], 0.)
        flat_result = result.view(-1, result.shape[-1])
    width = (hi - lo).masked_fill_(~valid, 0).reshape(-1)
    ends = width.cumsum(0)
    total = int(ends[-1].item()) if ends.numel() else 0
    best_key = winner.reshape(-1)
    for start in range(0, total, _MAX_NEAR_CELLS):
        offset = torch.arange(start, min(start + _MAX_NEAR_CELLS, total), device=mz.device)
        query = torch.searchsorted(ends, offset, right=True)
        pos = lo.reshape(-1)[query] + offset - (ends[query] - width[query])
        srow = spectrum_indices[query // q_per_psm]
        pid = cache.sorted_to_original[srow, pos]
        residual = (cache.sorted_mz[srow, pos] - center.reshape(-1)[query]) / scale.reshape(-1)[query]
        interior = (residual.abs() < 8.).nonzero(as_tuple=True)[0]
        ev = cache.far_evidence[srow, pid]
        if interior.numel():
            g = (-0.5 * residual[interior].square()).exp()
            intens = cache.intensity[srow[interior], pid[interior]]
            cells = torch.stack((g, intens), dim=0)[None, :, None, :]
            ev[interior] = _encode(scorer, cells)[0, :, 0, :].transpose(0, 1)
        rank = _key(ev[:, -1], pid, p)
        best_key.scatter_reduce_(0, query, rank, reduce="amax", include_self=True)
        # Each (query,pid) appears only once. Distinct equal-scoring peaks have
        # different packed keys, hence this assignment has no write conflict.
        if not return_indices_only:
            promote = (rank == best_key[query]).nonzero(as_tuple=True)[0]
            flat_result[query[promote]] = ev[promote]
    if return_indices_only:
        return _original(best_key, p).masked_fill_(best_key == 0, -1).reshape(b, h, c)
    out = result.reshape(b, h, c, result.shape[-1]).permute(0, 3, 1, 2)
    if not return_indices:
        return out
    ids = _original(best_key, p).masked_fill_(best_key == 0, -1)
    return out, ids.reshape(b, h, c)
