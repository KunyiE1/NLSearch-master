"""The NLSearch scoring model, ion hypotheses and checkpoint validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict

import torch

from nlsearch.constants import C, H, H2O, N, O, PROTON
from nlsearch.psm.hierarchical_by_module import PSMHierarchicalBY
from nlsearch.psm.residues import RESIDUE_EMBEDDING_DIM, VOCABULARY
from nlsearch.psm.encoder import NLSearchScorer


B_OFFSETS = (0, -17, -18, -28, -34, -35, -36, -45, -46, -52, -53, -54, -62, -63)
Y_OFFSETS = (0, -17, -18, -34, -35, -36, -52, -53, -54)
FORWARD_KEYS = (
    "top_mz", "normalized_intensity", "top_valid", "theoretical_mz",
    "error_scale", "ion_mask", "cleavage_mask", "z2_available", "residue_ids",
)


@dataclass(frozen=True)
class IonHypothesis:
    series: str
    charge: int
    nominal_offset: int
    neutral_offset: float
    approximate: bool

    @property
    def label(self) -> str:
        return f"{self.series}{self.charge}+:{self.nominal_offset:+d}"


def build_ion_bank(nominal_multiplier: float = 1.0005) -> tuple[IonHypothesis, ...]:
    """Fixed order: b1, y1, b2, y2; each group follows the tuples above.

    Table 2 of FullMS2Former treats offsets -34 through -64 as uncertain.
    We follow its nominal * 1.0005 centers for the selected members of that
    range. The 0/-17/-18/-28 centers use exact chemical masses instead.
    These are hypotheses, not assertions that a loss occurs at every cleavage.
    """
    exact = {0: 0.0, -17: -(N + 3 * H), -18: -H2O, -28: -(C + O)}
    return tuple(
        IonHypothesis(
            series=series,
            charge=charge,
            nominal_offset=offset,
            neutral_offset=exact.get(offset, offset * nominal_multiplier),
            approximate=offset not in exact,
        )
        for charge in (1, 2)
        for series, offsets in (("b", B_OFFSETS), ("y", Y_OFFSETS))
        for offset in offsets
    )


class NLSearchModel(PSMHierarchicalBY):
    """Learn a PSM score from a spectrum and one candidate peptidoform."""

    def __init__(self, model_params: Dict, train_params: Dict, meta_params: Dict) -> None:
        super().__init__(model_params, train_params, meta_params)
        self.encoder = NLSearchScorer(**dict(model_params))
        if int(meta_params.get("max_fragment_charge", 2)) != 2:
            raise ValueError("This fixed NLSearch bank supports charges 1 and 2 only")
        self.min_precursor_charge_for_z2 = int(meta_params.get("min_precursor_charge_for_z2", 3))
        self.approximate_loss_sigma_da = float(meta_params.get("approximate_loss_sigma_da", 0.05))
        self.approximate_offset_multiplier = float(meta_params.get("approximate_offset_multiplier", 1.0005))
        if self.min_precursor_charge_for_z2 < 2:
            raise ValueError("min_precursor_charge_for_z2 must be at least 2")
        for name, value in (
            ("approximate_loss_sigma_da", self.approximate_loss_sigma_da),
            ("approximate_offset_multiplier", self.approximate_offset_multiplier),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.hypotheses = build_ion_bank(self.approximate_offset_multiplier)
        self.register_buffer("_ion_offsets", torch.tensor([h.neutral_offset for h in self.hypotheses]))
        self.register_buffer("_ion_charges", torch.tensor([h.charge for h in self.hypotheses], dtype=torch.float32))
        self.register_buffer("_ion_is_y", torch.tensor([h.series == "y" for h in self.hypotheses]))
        self.register_buffer("_ion_approximate", torch.tensor([h.approximate for h in self.hypotheses]))

    def build_candidate_features(
        self,
        top_mz: torch.Tensor,
        normalized_intensity: torch.Tensor,
        top_valid: torch.Tensor,
        prefix_masses: torch.Tensor,
        peptide_length: torch.Tensor,
        precursor_charge: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Construct compact ion centers/masks, never the full 46-way cell grid.

        Candidate prefix masses already include all enumerated modifications.
        Neutral offsets are then added to those fragment masses before adding
        charge-carrying protons. No modification is enumerated again here.
        """
        device = self.device
        top_mz = top_mz.to(device=device, dtype=torch.float32)
        normalized_intensity = normalized_intensity.to(device=device, dtype=torch.float32)
        top_valid = top_valid.to(device=device, dtype=torch.bool)
        batch_size = prefix_masses.shape[0]
        for name, value in (
            ("top_mz", top_mz), ("normalized_intensity", normalized_intensity),
            ("top_valid", top_valid),
        ):
            if value.shape[0] != batch_size:
                raise ValueError(f"{name} batch size does not match prefix_masses")
        if top_mz.ndim != 2 or top_mz.shape != normalized_intensity.shape or top_mz.shape != top_valid.shape:
            raise ValueError("Peak m/z, intensity and mask must have the same [batch, peak] shape")
        if top_mz.shape[1] == 0:
            raise ValueError("Peak arrays must have at least one (possibly masked) entry")
        return dict(top_mz=top_mz, normalized_intensity=normalized_intensity, top_valid=top_valid,
                    **self.build_ion_features(prefix_masses, peptide_length, precursor_charge))

    def build_ion_features(self, prefix_masses, peptide_length, precursor_charge):
        """Shared chemistry for all paths. No per-candidate copies of observed peaks needed."""
        device = self.device
        prefix_masses = prefix_masses.to(device=device, dtype=torch.float32)
        peptide_length = peptide_length.to(device=device, dtype=torch.long).view(-1)
        precursor_charge = precursor_charge.to(device=device, dtype=torch.long).view(-1)
        if prefix_masses.shape[1] < self.max_pep_len + 1:
            raise ValueError("prefix_masses must include max_pep_len + 1 entries")
        if prefix_masses.shape[0] != peptide_length.numel() or peptide_length.numel() != precursor_charge.numel():
            raise ValueError("Candidate lengths/charges must match prefix_masses")

        n_cleavages = self.max_pep_len - 1
        prefix = prefix_masses[:, 1:1 + n_cleavages]
        total = prefix_masses.gather(1, peptide_length[:, None])
        b_neutral = prefix[:, None, :]
        y_neutral = (total - prefix + H2O)[:, None, :]
        neutral_mass = torch.where(self._ion_is_y[None, :, None], y_neutral, b_neutral)
        neutral_mass = neutral_mass + self._ion_offsets[None, :, None]
        charges = self._ion_charges[None, :, None]
        theoretical_mz = neutral_mass / charges + PROTON
        exact_scale = theoretical_mz.clamp_min(1e-6) * (self.fragment_tolerance_ppm * 1e-6)
        approximate_scale = (self.approximate_loss_sigma_da / charges).expand_as(theoretical_mz)
        error_scale = torch.where(self._ion_approximate[None, :, None], approximate_scale, exact_scale)

        rows = torch.arange(n_cleavages, device=device)[None]
        cleavage_mask = rows < (peptide_length[:, None] - 1).clamp_min(0)
        z2_available = precursor_charge >= self.min_precursor_charge_for_z2
        charge_mask = (charges == 1) | z2_available[:, None, None]
        ion_mask = cleavage_mask[:, None, :] & charge_mask & (neutral_mass > 0)
        # All retained peaks remain eligible: there is no delta-m/z window,
        # residue-composition mask or fragment-length-based charge restriction.
        return {
            "theoretical_mz": theoretical_mz,
            "error_scale": error_scale,
            "ion_mask": ion_mask,
            "cleavage_mask": cleavage_mask,
            "z2_available": z2_available,
        }

    def prepare_batch(self, batch: Dict) -> Dict[str, torch.Tensor]:
        top_mz, intensity, valid = self.prepare_spectrum_batch(
            batch["mz_array"], batch["intensity_array"], batch["raw_peak_mask"]
        )
        batch.update(self.build_candidate_features(
            top_mz, intensity, valid, batch["prefix_masses"],
            batch["peptide_length"], batch["charge"],
        ))
        batch["npeaks"] = valid.sum(dim=1).to(torch.long)
        return batch

    def forward(
        self, top_mz, normalized_intensity, top_valid, theoretical_mz,
        error_scale, ion_mask, cleavage_mask, z2_available, residue_ids,
    ) -> torch.Tensor:
        return self.encoder(
            top_mz, normalized_intensity, top_valid, theoretical_mz,
            error_scale, ion_mask, cleavage_mask, z2_available, residue_ids,
        )

    def score_candidates(
        self, top_mz, normalized_intensity, top_valid,
        prefix_masses, peptide_length, precursor_charge, residue_ids,
    ) -> torch.Tensor:
        return self(residue_ids=residue_ids, **self.build_candidate_features(
            top_mz, normalized_intensity, top_valid,
            prefix_masses, peptide_length, precursor_charge,
        ))

    def _shared_step(self, batch: Dict) -> Dict[str, torch.Tensor]:
        logits = self(**{key: batch[key] for key in FORWARD_KEYS})
        return self.loss_fn(logits, batch["label"].view(-1))

    def scientific_signature(self) -> Dict:
        """Bind a checkpoint to its ion bank and feature-generation settings."""
        return {
            "architecture": "NLSearch",
            "schema_version": 2,
            "residue_fusion": {
                "location": "post_peak_selection",
                "ordered_flanks": ["left", "right"],
                "embedding_dim": RESIDUE_EMBEDDING_DIM,
                "vocabulary": list(VOCABULARY),
                "aliases": {"L": "I"},
            },
            "model_params": dict(self.hparams["model_params"]),
            "meta_params": dict(self.meta_params),
            "ion_hypotheses": [asdict(h) for h in self.hypotheses],
        }

    def validate_checkpoint(self, checkpoint: Dict) -> None:
        if checkpoint.get("nlsearch_signature") != self.scientific_signature():
            raise ValueError(
                "Checkpoint is not a matching NLSearch checkpoint. "
                "Use a residue-fusion checkpoint and the matching training config. "
            )

    def on_save_checkpoint(self, checkpoint: Dict) -> None:
        checkpoint["nlsearch_signature"] = self.scientific_signature()

    def on_load_checkpoint(self, checkpoint: Dict) -> None:
        self.validate_checkpoint(checkpoint)


__all__ = ["NLSearchModel", "IonHypothesis", "build_ion_bank", "B_OFFSETS", "Y_OFFSETS", "FORWARD_KEYS"]
