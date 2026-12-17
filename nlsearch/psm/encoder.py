"""Fixed-slot ion evidence with the pointwise encoder and cleavage CNN."""
from __future__ import annotations

import torch
from torch import nn

from nlsearch.psm.hierarchical_by import HierarchicalBYScorer
from nlsearch.psm.residues import RESIDUE_EMBEDDING_DIM, VOCABULARY


N_HYPOTHESES = 46


class NLSearchScorer(HierarchicalBYScorer):
    """Select one peak for each of 46 hypotheses, then concatenate its evidence.

    The ion bank has 14 b and 9 y hypotheses at each of charges 1 and 2.
    Every slot retains the selected embedding AND g * sigmoid(coefficient).
    The packed spectrum has a flag for charge-2 availability. Only AFTER peak
    selection is it concatenated with ordered left and right residue embeddings.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_hypotheses = N_HYPOTHESES
        # Runtime-only search option; neither a weight nor part of a checkpoint.
        self.search_ion_chunk = 0
        self.cell_embedding_dim = int(self.peak_selector.in_channels)
        self.evidence_channels = N_HYPOTHESES * (self.cell_embedding_dim + 1) + 1
        self.residue_embedding = nn.Embedding(len(VOCABULARY), RESIDUE_EMBEDDING_DIM, padding_idx=0)
        self.fused_channels = self.evidence_channels + 2 * RESIDUE_EMBEDDING_DIM

        # The wider input is the only change to the cleavage CNN. Preserve its
        # output width, kernel, padding and absence of bias/normalization.
        first = self.cleavage_encoder[0]
        self.cleavage_encoder[0] = nn.Conv1d(
            self.fused_channels,
            first.out_channels,
            kernel_size=first.kernel_size,
            padding=first.padding,
            bias=False,
        )

    @torch.no_grad()
    def select_cells(
        self,
        top_mz: torch.Tensor,
        normalized_intensity: torch.Tensor,
        top_valid: torch.Tensor,
        theoretical_mz: torch.Tensor,
        error_scale: torch.Tensor,
        ion_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose hard-argmax indices without retaining all-peak activations.

        Input ion tensors are [batch, hypothesis, cleavage]. Returned features
        are [batch, 2, hypothesis, cleavage], with a separate validity mask.

        Hard argmax has no derivative through its indices.
        Because its cell encoder is pointwise and has no dropout or batch
        statistics, re-encoding only the chosen cells gives the same selected
        embedding/score parameter gradients as gathering all-peak embeddings.
        """
        # A no-grad autocast pass must not populate the shared weight cache:
        # reusing detached casts in the subsequent grad-enabled pass would
        # silently disconnect the cell encoder and selector from training.
        with torch.autocast(
            device_type=top_mz.device.type,
            enabled=torch.is_autocast_enabled(top_mz.device.type),
            cache_enabled=False,
        ):
            return self._select_cells_impl(
                top_mz, normalized_intensity, top_valid,
                theoretical_mz, error_scale, ion_mask,
            )

    def _select_cells_impl(
        self,
        top_mz: torch.Tensor,
        normalized_intensity: torch.Tensor,
        top_valid: torch.Tensor,
        theoretical_mz: torch.Tensor,
        error_scale: torch.Tensor,
        ion_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if theoretical_mz.shape[1] != self.n_hypotheses:
            raise ValueError(f"Expected {self.n_hypotheses} ion hypotheses")
        chosen = []
        valid_slots = []
        for h in range(self.n_hypotheses):
            delta = top_mz[:, None, :] - theoretical_mz[:, h, :, None]
            r = (delta / error_scale[:, h, :, None]).clamp(-8.0, 8.0)
            g = torch.exp(-0.5 * r.square())
            valid = ion_mask[:, h, :, None] & top_valid[:, None, :]
            g = g.masked_fill(~valid, 0.0)
            intensity = normalized_intensity[:, None, :].expand_as(g)
            intensity = intensity.masked_fill(~valid, 0.0)
            cells = torch.stack([g, intensity], dim=1)
            values = self.cell_encoder(cells)
            scores = g * torch.sigmoid(self.peak_selector(values)).squeeze(1)
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            best_index = scores.argmax(dim=-1, keepdim=True)
            has_peak = valid.any(dim=-1)
            selected = cells.gather(
                -1, best_index[:, None].expand(-1, 2, -1, -1)
            ).squeeze(-1)
            selected = selected.masked_fill(~has_peak[:, None], 0.0)
            chosen.append(selected)
            valid_slots.append(has_peak)
        return torch.stack(chosen, dim=2), torch.stack(valid_slots, dim=1)

    def _select_search_tile(self, mz, intensity, peak_mask, centers, scales, ion_mask):
        """Apply the same pointwise selector to K*C rows; argmax stays over P."""
        batch, slots, cuts = centers.shape
        # Flatten only the ion and cleavage axes. A 1x1 convolution has no
        # spatial coupling, so adjacent rows cannot influence one another.
        centers = centers.reshape(batch, slots * cuts, 1)
        scales = scales.reshape_as(centers)
        valid = ion_mask.reshape_as(centers) & peak_mask[:, None, :]
        r = ((mz[:, None, :] - centers) / scales).clamp(-8.0, 8.0)
        # Keep the same Gaussian expression and operation order as the reference.
        g = torch.exp(-0.5 * r.square()).masked_fill(~valid, 0.0)
        intens = intensity[:, None, :].expand_as(g).masked_fill(~valid, 0.0)
        cells = torch.stack((g, intens), dim=1)
        scores = g * self.peak_selector(self.cell_encoder(cells)).squeeze(1).sigmoid()
        scores.masked_fill_(~valid, torch.finfo(scores.dtype).min)
        idx = scores.argmax(dim=-1, keepdim=True)
        # valid factorizes over ion eligibility and the presence of any peak.
        has_peak = ion_mask & peak_mask.any(dim=-1)[:, None, None]
        selected = cells.gather(-1, idx[:, None].expand(-1, 2, -1, -1))
        selected = selected.reshape(batch, 2, slots, cuts)
        return selected.masked_fill_(~has_peak[:, None], 0.0), has_peak

    @torch.no_grad()
    def select_cells_for_search(
        self, top_mz, normalized_intensity, top_valid, theoretical_mz,
        error_scale, ion_mask, z2_available, chunk_size,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Search-only: tile the ion axis and omit masked charge-2 fragments."""
        if chunk_size not in (1, 2, 4, 8, 16):
            raise ValueError("search ion chunk size must be 1, 2, 4, 8 or 16")
        batch, slots, cuts = theoretical_mz.shape
        if slots != self.n_hypotheses:
            raise ValueError(f"Expected {self.n_hypotheses} ion hypotheses")
        chosen = top_mz.new_zeros((batch, 2, slots, cuts))
        valid_slots = ion_mask.new_zeros((batch, slots, cuts))
        # build_ion_bank orders all charge-1 hypotheses before charge-2.
        half = slots // 2
        for start, end in ((0, half), (half, slots)):
            mz, intens, valid = top_mz, normalized_intensity, top_valid
            centers = theoretical_mz[:, start:end]
            scales = error_scale[:, start:end]
            mask = ion_mask[:, start:end]
            rows = None
            if start:  # Second half: compact once, not inside the tile loop.
                active = z2_available.nonzero(as_tuple=True)[0]
                if active.numel() == 0:
                    break
                if active.numel() != batch:
                    rows = active
                    mz, intens, valid, centers, scales, mask = (
                        t.index_select(0, rows) for t in (mz, intens, valid, centers, scales, mask)
                    )
            for i in range(0, end - start, chunk_size):
                j = min(i + chunk_size, end - start)
                features, has_peak = self._select_search_tile(
                    mz, intens, valid, centers[:, i:j], scales[:, i:j], mask[:, i:j],
                )
                out = chosen[:, :, start+i:start+j]
                flags = valid_slots[:, start+i:start+j]
                if rows is None:
                    out.copy_(features)
                    flags.copy_(has_peak)
                else:
                    out.index_copy_(0, rows, features)
                    flags.index_copy_(0, rows, has_peak)
        return chosen, valid_slots

    def encode_evidence(
        self,
        selected_features: torch.Tensor,
        has_peak: torch.Tensor,
        z2_available: torch.Tensor,
        cleavage_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Re-encode selected cells, retaining the gradient path."""
        values = self.cell_encoder(selected_features)
        scores = selected_features[:, :1] * torch.sigmoid(self.peak_selector(values))
        evidence = torch.cat([values, scores], dim=1)
        evidence = evidence * has_peak[:, None].to(evidence.dtype)
        return self.pack_evidence(evidence, z2_available, cleavage_mask)

    @staticmethod
    def pack_evidence(evidence, z2_available, cleavage_mask):
        # [B, E+1, H, C] -> [B, H*(E+1), C], with one fixed block per ion.
        evidence = evidence.permute(0, 2, 1, 3).reshape(
            evidence.shape[0], -1, evidence.shape[-1]
        )
        flag = z2_available[:, None, None].to(evidence.dtype)
        flag = flag.expand(-1, 1, cleavage_mask.shape[1])
        evidence = torch.cat([evidence, flag], dim=1)
        return evidence * cleavage_mask[:, None].to(evidence.dtype)

    def forward(
        self,
        top_mz: torch.Tensor,
        normalized_intensity: torch.Tensor,
        top_valid: torch.Tensor,
        theoretical_mz: torch.Tensor,
        error_scale: torch.Tensor,
        ion_mask: torch.Tensor,
        cleavage_mask: torch.Tensor,
        z2_available: torch.Tensor,
        residue_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.search_ion_chunk and not self.training:
            features, has_peak = self.select_cells_for_search(
                top_mz, normalized_intensity, top_valid, theoretical_mz,
                error_scale, ion_mask, z2_available, self.search_ion_chunk,
            )
        else:
            features, has_peak = self.select_cells(
                top_mz, normalized_intensity, top_valid,
                theoretical_mz, error_scale, ion_mask,
            )
        x = self.encode_evidence(features, has_peak, z2_available, cleavage_mask)
        return self.score_cleavages(x, cleavage_mask, residue_ids)

    def fuse_residues(self, x, cleavage_mask, residue_ids):
        """Cut i is after residue i: prefix ending at i | suffix starting at i+1 (0-based)."""
        if residue_ids.shape != (x.shape[0], x.shape[2] + 1):
            raise ValueError("residue_ids must have shape [batch, padded cleavages + 1]")
        # One lookup for both flanks. Casting the sequence branch protects AMP:
        # an fp32 embedding must not promote the entire spectral tensor to fp32.
        emb = self.residue_embedding(residue_ids).transpose(1, 2).to(dtype=x.dtype)
        # Mask BEFORE the first convolution. The first invalid cut can still
        # have the peptide's final residue as its left flank.
        return torch.cat((x, emb[:, :, :-1], emb[:, :, 1:]), dim=1) * cleavage_mask[:, None]

    def score_cleavages(self, x, cleavage_mask, residue_ids):
        x = self.fuse_residues(x, cleavage_mask, residue_ids)
        mask = cleavage_mask[:, None].to(x.dtype)
        for layer in self.cleavage_encoder:
            x = layer(x)
            x = x * mask
        pooled = x.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
        return self.score_head(pooled).squeeze(-1)


__all__ = ["NLSearchScorer", "N_HYPOTHESES"]
