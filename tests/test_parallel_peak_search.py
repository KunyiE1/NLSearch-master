"""CPU regressions for charge-aware, chunked peak selection at search time."""
from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nlsearch.psm.encoder import NLSearchScorer


def inputs_for(charges):
    # Unique intensities let us detect a different winning peak, even for
    # equal m/z. Use different winning peaks across hypotheses and rows.
    batch, slots, cleavages, peaks = len(charges), 46, 5, 9
    available = torch.tensor(charges) >= 3
    row_offset = torch.arange(batch, dtype=torch.float32)[:, None] * 10
    mz = 150 + row_offset + torch.arange(peaks)[None, :]
    peak_i = (torch.arange(1, peaks + 1, dtype=torch.float32) / 45).repeat(batch, 1)
    peak_valid = torch.ones(batch, peaks, dtype=torch.bool)
    peak_valid[:, 4] = False
    peak_valid[-1, :] = False
    cleavage_valid = torch.ones(batch, cleavages, dtype=torch.bool)
    cleavage_valid[:, -1] = False
    target_idx = (
        torch.arange(slots)[:, None] + torch.arange(cleavages)[None, :] * 3
    ) % peaks
    theoretical = 150 + row_offset[:, None, :] + target_idx[None, :, :] + 0.2
    valid = cleavage_valid[:, None, :].expand(-1, slots, -1).clone()
    valid[:, 23:, :] &= available[:, None, None]
    valid[:, ::4, 1] = False  # Some chemically invalid ions within valid cleavages.
    return (mz, peak_i, peak_valid, theoretical, torch.full_like(theoretical, 0.5),
            valid, cleavage_valid, available,
            torch.tensor([1, 2, 3, 4, 5, 0]).repeat(batch, 1))


class ParallelPeakSearchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(375)
        torch.set_num_threads(1)
        self.model = NLSearchScorer(dropout=0).cpu().eval()

    @torch.no_grad()
    def test_masks_picks_logits_and_no_scoring_of_disabled_slots(self):
        for charges in ((2, 3, 2, 4), (2, 2, 2), (3, 4, 3)):
            args = inputs_for(charges)
            batch, _, cleavages = args[3].shape
            n_peaks = args[0].shape[1]
            self.model.search_ion_chunk = 0
            ref, ref_mask = self.model.select_cells(*args[:6])
            expected = self.model(*args)
            for chunk in (1, 2, 4, 8, 16):
                with self.subTest(charges=charges, chunk=chunk):
                    # Count actual cells passed to the pointwise encoder
                    # during peak selection, excluding winner re-encoding.
                    processed = []
                    handle = self.model.cell_encoder.register_forward_pre_hook(
                        lambda _, inputs: processed.append(inputs[0].numel() // 2)
                    )
                    try:
                        observed, mask = self.model.select_cells_for_search(
                            *args[:6], args[7], chunk
                        )
                    finally:
                        handle.remove()
                    self.assertEqual(sum(processed), 23 * (batch + sum(z >= 3 for z in charges)) * cleavages * n_peaks)
                    self.assertTrue(torch.equal(mask, ref_mask))
                    self.assertTrue(torch.equal(observed[:, 1], ref[:, 1]))
                    torch.testing.assert_close(observed[:, 0], ref[:, 0], rtol=1e-6, atol=1e-8)
                    self.model.search_ion_chunk = chunk
                    torch.testing.assert_close(self.model(*args), expected, rtol=2e-6, atol=1e-7)

    @torch.no_grad()
    def test_full_size_tiles_keep_gaussian_values_finite(self):
        # A small MKL/CPU fixture can miss numerical defects in a vectorized
        # exp kernel above its size threshold. Use actual search dimensions.
        batch, slots, cuts, peaks = 3, 46, 31, 256
        self.assertGreater(cuts * peaks, 4096)
        z2 = torch.tensor([True, False, True])
        row = torch.arange(batch, dtype=torch.float32)[:, None]
        mz = 100 + row * 10 + torch.arange(peaks)[None, :]
        intens = ((1 + torch.arange(peaks, dtype=torch.float32)) / (peaks * (peaks + 1) / 2)).repeat(batch, 1)
        idx = (13 * torch.arange(slots)[:, None] + 5 * torch.arange(cuts)[None, :]) % peaks
        centers = 100 + row[:, None] * 10 + idx[None] + 0.125
        scales = torch.full_like(centers, 0.25)
        cuts_ok = torch.ones(batch, cuts, dtype=torch.bool)
        cuts_ok[0, -3:] = False
        ion_mask = cuts_ok[:, None].expand(-1, slots, -1).clone()
        ion_mask[:, 23:] &= z2[:, None, None]
        args = (mz, intens, torch.ones_like(mz, dtype=torch.bool), centers, scales, ion_mask)
        self.model.peak_selector.weight.zero_()  # Only proximity breaks ties.
        ref, ref_ok = self.model.select_cells(*args)
        ids = torch.ones((batch, cuts + 1), dtype=torch.long)
        ref_logit = self.model(*args, cuts_ok, z2, ids)
        # At each valid slot, the unique closest peak is exactly 0.5 sigma away.
        correct_g = torch.full_like(centers, math.exp(-0.125)) * ion_mask
        correct_i = intens[0, idx][None].expand_as(centers) * ion_mask
        for chunk in (2, 4, 8, 16):
            with self.subTest(chunk=chunk):
                selected, ok = self.model.select_cells_for_search(*args, z2, chunk)
                self.assertTrue(torch.isfinite(selected).all())
                self.assertTrue(torch.equal(ok, ref_ok))
                torch.testing.assert_close(selected, ref, rtol=1e-6, atol=1e-8)
                torch.testing.assert_close(selected[:, 0], correct_g, rtol=1e-6, atol=1e-8)
                torch.testing.assert_close(selected[:, 1], correct_i, rtol=0, atol=0)
                self.model.search_ion_chunk = chunk
                logit = self.model(*args, cuts_ok, z2, ids)
                self.assertTrue(torch.isfinite(logit).all())
                torch.testing.assert_close(logit, ref_logit, rtol=2e-6, atol=1e-7)

    @torch.no_grad()
    def test_exact_ties_pick_first_valid_peak(self):
        # Equal m/z and a constant selector give an exact three-way score
        # tie. The first peak is masked, so the winner must be peak index 1.
        self.model.peak_selector.weight.zero_()
        mz, peak_i, mask, center, scale, ion_mask, _, z2, _ = inputs_for((3, 2, 4))
        mz.fill_(200)
        mask[:, 0] = False
        mask[:, 4:] = False
        center.fill_(200)
        for chunk in (1, 2, 4, 8, 16):
            selected, has_peak = self.model.select_cells_for_search(
                mz, peak_i, mask, center, scale, ion_mask, z2, chunk
            )
            self.assertTrue(has_peak.any())
            self.assertTrue(torch.all(selected[:, 1][has_peak] == peak_i[0, 1]))
            self.assertTrue(torch.all(selected[:, 1][~has_peak] == 0))

    def test_search_flag_does_not_change_training_or_checkpoint(self):
        self.model.search_ion_chunk = 4
        clone = NLSearchScorer(dropout=0)
        clone.load_state_dict(self.model.state_dict(), strict=True)
        self.assertEqual(clone.search_ion_chunk, 0)
        self.model.train()
        with patch.object(self.model, "select_cells_for_search", side_effect=AssertionError("search-only optimization used for training")):
            self.model(*inputs_for((2, 3, 4))).sum().backward()
        self.assertIsNotNone(self.model.peak_selector.weight.grad)


if __name__ == "__main__":
    unittest.main()
