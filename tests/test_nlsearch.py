"""Small scientific checks for the expanded ion evidence scorer.

Run from the repository root with ``python -m unittest discover -s tests -v``.
The reference below deliberately encodes every peak before selecting it;
the production path selects without retaining those large activation grids.
"""

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import lightning.pytorch as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlsearch.constants import H2O, PROTON
from nlsearch.psm.encoder import NLSearchScorer
from nlsearch.psm.model import NLSearchModel


INPUT_KEYS = (
    "top_mz", "normalized_intensity", "top_valid", "theoretical_mz",
    "error_scale", "ion_mask", "cleavage_mask", "z2_available", "residue_ids",
)


def make_module():
    return NLSearchModel(
        model_params={"dropout": 0.0},
        train_params={"lr": 0.00035, "n_epochs": 50},
        meta_params={
            "max_mz": 6000.0,
            "max_pep_len": 6,
            "max_npeaks": 5,
            "fragment_tolerance_ppm": 20.0,
        },
    )


def make_raw_batch():
    # Prefix masses already include a hypothetical modification on residue 3.
    return {
        "mz_array": torch.tensor([
            [58.01, 129.01, 216.01, 313.01, 900.0],
            [58.01, 129.01, 232.005, 329.005, 900.0],
        ]),
        "intensity_array": torch.tensor([
            [1.0, 4.0, 9.0, 16.0, 0.0],
            [1.0, 4.0, 9.0, 16.0, 0.0],
        ]),
        "raw_peak_mask": torch.tensor([[True] * 4 + [False]] * 2),
        "prefix_masses": torch.tensor([
            [0.0, 57.0, 128.0, 215.0, 312.0, 441.0, 0.0],
            [0.0, 57.0, 128.0, 230.995, 327.995, 456.995, 0.0],
        ]),
        "peptide_length": torch.tensor([5, 5]),
        "residue_ids": torch.tensor([[2, 5, 7, 9, 12, 0]] * 2),
        "charge": torch.tensor([2, 3]),
        "label": torch.tensor([0.0, 1.0]),
    }


def naive_evidence(scorer, inputs):
    """Full-cell autograd reference for the original hard-selection rule."""
    mz = inputs["top_mz"]
    intensity = inputs["normalized_intensity"]
    theoretical = inputs["theoretical_mz"]
    scale = inputs["error_scale"]
    batch, hypotheses, cleavages = theoretical.shape
    n_peaks = mz.shape[1]
    valid = inputs["ion_mask"][..., None] & inputs["top_valid"][:, None, None, :]
    standardized = ((mz[:, None, None, :] - theoretical[..., None]) / scale[..., None]).clamp(-8, 8)
    g = torch.exp(-0.5 * standardized.square()).masked_fill(~valid, 0)
    peak_i = intensity[:, None, None, :].expand_as(g).masked_fill(~valid, 0)
    cells = torch.stack([g, peak_i], dim=1)
    values = scorer.cell_encoder(cells.reshape(batch, 2, hypotheses * cleavages, n_peaks))
    score = g * torch.sigmoid(
        scorer.peak_selector(values).reshape(batch, hypotheses, cleavages, n_peaks)
    )
    indices = score.masked_fill(~valid, torch.finfo(score.dtype).min).argmax(-1)
    has_peak = valid.any(-1) & inputs["cleavage_mask"][:, None, :]
    embedding_dim = values.shape[1]
    values = values.reshape(batch, embedding_dim, hypotheses, cleavages, n_peaks)
    selected = values.gather(
        -1, indices[:, None, :, :, None].expand(-1, embedding_dim, -1, -1, 1)
    ).squeeze(-1)
    selected = selected * has_peak[:, None].to(selected.dtype)
    selected_score = score.gather(-1, indices[..., None]).squeeze(-1)
    selected_score = selected_score * has_peak.to(selected_score.dtype)
    packed = torch.cat([selected.permute(0, 2, 1, 3), selected_score[:, :, None]], dim=2)
    packed = packed.reshape(batch, hypotheses * (embedding_dim + 1), cleavages)
    charge_flag = inputs["z2_available"].to(packed.dtype).reshape(batch, 1, 1).expand(-1, 1, cleavages)
    evidence = torch.cat([packed, charge_flag], dim=1)
    return evidence * inputs["cleavage_mask"][:, None].to(evidence.dtype)


def naive_forward(scorer, inputs):
    x = naive_evidence(scorer, inputs)
    mask = inputs["cleavage_mask"][:, None].to(x.dtype)
    ids = inputs["residue_ids"]
    left = scorer.residue_embedding(ids[:, :-1]).transpose(1, 2).to(x.dtype)
    right = scorer.residue_embedding(ids[:, 1:]).transpose(1, 2).to(x.dtype)
    x = torch.cat([x, left, right], dim=1) * mask
    for layer in scorer.cleavage_encoder:
        x = layer(x) * mask
    pooled = x.sum(-1) / mask.sum(-1).clamp_min(1.0)
    return scorer.score_head(pooled).squeeze(-1)


class NLSearchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        torch.set_num_threads(1)

    def test_ion_bank_centers_scales_and_charge_gating(self):
        module = make_module()
        raw = make_raw_batch()
        mz, intensity, valid = module.prepare_spectrum_batch(
            raw["mz_array"], raw["intensity_array"], raw["raw_peak_mask"]
        )
        inputs = module.build_candidate_features(
            mz, intensity, valid, raw["prefix_masses"], raw["peptide_length"], raw["charge"]
        )
        bank = module.hypotheses
        self.assertEqual(len(bank), 46)
        self.assertEqual([(h.charge, h.series) for h in bank],
                         [(1, "b")] * 14 + [(1, "y")] * 9 + [(2, "b")] * 14 + [(2, "y")] * 9)
        excluded = {-42, -44, -55, -57, -59, -60, -61, -64, -73, -76, -81, -82, -91, -92, -143, -159}
        self.assertFalse({h.nominal_offset for h in bank} & excluded)
        self.assertEqual(inputs["theoretical_mz"].shape, (2, 46, 5))
        self.assertFalse(inputs["ion_mask"][0, 23:].any())
        self.assertTrue(inputs["ion_mask"][1, 23:, 1:4].any())
        self.assertEqual(inputs["z2_available"].tolist(), [False, True])
        self.assertFalse(inputs["ion_mask"][..., 4].any())

        for index, hypothesis in enumerate(bank):
            c = hypothesis.charge
            prefix = raw["prefix_masses"][:, 2]
            total = raw["prefix_masses"][:, 5]
            neutral = prefix if hypothesis.series == "b" else total - prefix + H2O
            center = (neutral + hypothesis.neutral_offset) / c + PROTON
            torch.testing.assert_close(inputs["theoretical_mz"][:, index, 1], center)
            expected_scale = torch.full_like(center, 0.05 / c) if hypothesis.approximate else center * 20e-6
            torch.testing.assert_close(inputs["error_scale"][:, index, 1], expected_scale)
            if hypothesis.approximate:
                self.assertAlmostEqual(hypothesis.neutral_offset, hypothesis.nominal_offset * 1.0005)

        # The -63 hypothesis is impossible for a b1 fragment of neutral mass 57.
        b_minus_63 = next(i for i, h in enumerate(bank) if h.series == "b" and h.charge == 1 and h.nominal_offset == -63)
        self.assertFalse(inputs["ion_mask"][:, b_minus_63, 0].any())

    def test_modifications_are_already_in_fragment_baseline(self):
        module = make_module()
        raw = make_raw_batch()
        inputs = module.build_candidate_features(
            raw["mz_array"], raw["intensity_array"], raw["raw_peak_mask"],
            raw["prefix_masses"], raw["peptide_length"], torch.tensor([3, 3]),
        )
        for index, h in enumerate(module.hypotheses):
            difference = inputs["theoretical_mz"][1, index] - inputs["theoretical_mz"][0, index]
            expected = torch.tensor([0.0, 0.0, 15.995, 15.995]) if h.series == "b" else torch.tensor([15.995, 15.995, 0.0, 0.0])
            torch.testing.assert_close(difference[:4], expected / h.charge, atol=5e-5, rtol=1e-5)

    def test_memory_saving_selection_matches_all_cell_logits_and_gradients(self):
        scorer = NLSearchScorer(dropout=0.0)
        reference = copy.deepcopy(scorer)
        batch, hypotheses, cleavages, peaks = 2, 46, 3, 5
        mz = torch.tensor([[100.0, 101.0, 102.0, 103.0, 104.0], [110.0, 111.0, 112.0, 113.0, 114.0]])
        inputs = {
            "top_mz": mz,
            "normalized_intensity": torch.softmax(torch.randn(batch, peaks), dim=1),
            "top_valid": torch.tensor([[True, True, True, True, False], [True] * peaks]),
            "theoretical_mz": mz[:, None, :3].expand(-1, hypotheses, -1) + torch.rand(batch, hypotheses, cleavages) * 0.7,
            "error_scale": torch.full((batch, hypotheses, cleavages), 0.8),
            "ion_mask": torch.ones(batch, hypotheses, cleavages, dtype=torch.bool),
            "cleavage_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "z2_available": torch.tensor([False, True]),
            "residue_ids": torch.tensor([[1, 2, 3, 0], [2, 3, 4, 1]]),
        }
        inputs["ion_mask"][0, 23:] = False
        inputs["ion_mask"][0, :, 2] = False
        selected, has_peak = scorer.select_cells(*(inputs[key] for key in INPUT_KEYS[:6]))
        self.assertEqual(selected.shape, (batch, 2, hypotheses, cleavages))
        self.assertFalse(selected.requires_grad)
        actual_evidence = scorer.encode_evidence(selected, has_peak, inputs["z2_available"], inputs["cleavage_mask"])
        expected_evidence = naive_evidence(reference, inputs)
        self.assertEqual(actual_evidence.shape, (batch, 783, cleavages))
        torch.testing.assert_close(actual_evidence, expected_evidence, atol=1e-7, rtol=2e-6)
        actual_logits = scorer(**inputs)
        expected_logits = naive_forward(reference, inputs)
        torch.testing.assert_close(actual_logits, expected_logits, atol=1e-7, rtol=2e-6)
        actual_logits.square().sum().backward()
        expected_logits.square().sum().backward()
        for (name, actual), (other_name, expected) in zip(scorer.named_parameters(), reference.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertIsNotNone(actual.grad, name)
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-8, rtol=2e-5, msg=name)
        self.assertGreater(scorer.peak_selector.weight.grad.abs().sum().item(), 0)

    def test_distant_peaks_are_not_removed_by_a_hidden_window(self):
        scorer = NLSearchScorer(dropout=0.0)
        selected, has_peak = scorer.select_cells(
            torch.tensor([[1000.0, 1100.0]]), torch.tensor([[0.25, 0.75]]),
            torch.tensor([[True, True]]), torch.full((1, 46, 1), 100.0),
            torch.full((1, 46, 1), 0.01), torch.ones((1, 46, 1), dtype=torch.bool),
        )
        self.assertTrue(has_peak.all())
        torch.testing.assert_close(selected[:, 0], torch.full((1, 46, 1), torch.exp(torch.tensor(-32.0)).item()))
        self.assertTrue((selected[:, 1] > 0).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_amp_keeps_cell_encoder_and_selector_gradients(self):
        # Autocast can cache detached weight casts from the no-grad selection
        # pass. Re-encoding must retain gradients under the training precision.
        scorer = NLSearchScorer(dropout=0.0).cuda()
        reference = copy.deepcopy(scorer)
        inputs = {
            "top_mz": torch.tensor([[100.0, 101.0, 102.0]], device="cuda"),
            "normalized_intensity": torch.tensor([[0.2, 0.3, 0.5]], device="cuda"),
            "top_valid": torch.ones((1, 3), dtype=torch.bool, device="cuda"),
            "theoretical_mz": torch.tensor([100.2, 101.1], device="cuda").reshape(1, 1, 2).expand(1, 46, 2),
            "error_scale": torch.full((1, 46, 2), 0.8, device="cuda"),
            "ion_mask": torch.ones((1, 46, 2), dtype=torch.bool, device="cuda"),
            "cleavage_mask": torch.ones((1, 2), dtype=torch.bool, device="cuda"),
            "z2_available": torch.ones(1, dtype=torch.bool, device="cuda"),
            "residue_ids": torch.tensor([[3, 1, 7]], device="cuda"),
        }
        with torch.autocast("cuda", dtype=torch.float16):
            actual = scorer(**inputs)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(actual.float(), torch.ones_like(actual.float()))
        loss.backward()
        with torch.autocast("cuda", dtype=torch.float16):
            expected = naive_forward(reference, inputs)
            reference_loss = torch.nn.functional.binary_cross_entropy_with_logits(expected.float(), torch.ones_like(expected.float()))
        reference_loss.backward()
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-3)
        for name, parameter in scorer.named_parameters():
            self.assertIsNotNone(parameter.grad, f"Autocast detached {name}")
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        actual_grad = torch.cat([p.grad.flatten() for p in scorer.parameters()])
        expected_grad = torch.cat([p.grad.flatten() for p in reference.parameters()])
        similarity = torch.nn.functional.cosine_similarity(actual_grad, expected_grad, dim=0)
        self.assertGreater(similarity.item(), 0.999)
        self.assertGreater(scorer.peak_selector.weight.grad.abs().sum().item(), 0)

    def test_masked_cleavage_padding_cannot_change_scores(self):
        module = make_module().eval()
        inputs = {key: value for key, value in module.prepare_batch(make_raw_batch()).items() if key in INPUT_KEYS}
        # No padded cleavage can send evidence back into a valid neighbour.
        extended = {key: value.clone() for key, value in inputs.items()}
        for key in ("theoretical_mz", "error_scale"):
            extended[key] = torch.cat([extended[key], torch.full((2, 46, 3), 123.0)], dim=-1)
        extended["ion_mask"] = torch.cat([extended["ion_mask"], torch.zeros((2, 46, 3), dtype=torch.bool)], dim=-1)
        extended["cleavage_mask"] = torch.cat([extended["cleavage_mask"], torch.zeros((2, 3), dtype=torch.bool)], dim=-1)
        extended["residue_ids"] = torch.cat([extended["residue_ids"], torch.zeros((2, 3), dtype=torch.long)], dim=-1)
        with torch.no_grad():
            torch.testing.assert_close(module(**inputs), module(**extended), atol=1e-7, rtol=1e-6)

    def test_training_search_and_checkpoint_roundtrip(self):
        module = make_module().eval()
        raw = make_raw_batch()
        prepared = module.prepare_batch(copy.deepcopy(raw))
        features = {key: prepared[key] for key in INPUT_KEYS}
        with torch.no_grad():
            direct = module(**features)
            searched = module.score_candidates(
                features["top_mz"], features["normalized_intensity"], features["top_valid"],
                raw["prefix_masses"], raw["peptide_length"], raw["charge"], raw["residue_ids"],
            )
        torch.testing.assert_close(direct, searched)
        self.assertEqual(module.encoder.cleavage_encoder[0].in_channels, 799)
        self.assertEqual(sum(p.numel() for p in module.parameters() if p.requires_grad),
                         83729 + 16 * 32 * 3 + module.encoder.residue_embedding.weight.numel())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.ckpt"
            checkpoint = {
                "state_dict": module.state_dict(),
                "hyper_parameters": dict(module.hparams),
                "pytorch-lightning_version": pl.__version__,
                "nlsearch_signature": module.scientific_signature(),
            }
            torch.save(checkpoint, path)
            restored = NLSearchModel.load_from_checkpoint(path).eval()
            with torch.no_grad():
                torch.testing.assert_close(direct, restored(**features))


if __name__ == "__main__":
    unittest.main()
