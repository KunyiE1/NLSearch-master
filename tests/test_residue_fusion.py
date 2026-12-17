"""Contracts for post-selection, ordered and padding-safe sequence fusion."""
import unittest

import numpy as np
import torch

from nlsearch.constants import RESIDUE_MASS
from nlsearch.psm.residues import TOKEN_ID, encode_residues
from nlsearch.psm.encoder import NLSearchScorer


class ResidueFusionTests(unittest.TestCase):
    def test_order_can_change_score_but_not_the_selected_peak(self):
        # Hold the theoretical m/z deliberately fixed: we isolate the label
        # supplied to the sequence branch, not the mass effects of a real swap.
        enc = NLSearchScorer(cleavage_channels=(1,), kernel_size=1,
                              head_hidden_dim=1, dropout=0.0).eval()
        with torch.no_grad():
            enc.residue_embedding.weight.zero_()
            enc.residue_embedding.weight[TOKEN_ID["P"], 0] = 1.
            conv = enc.cleavage_encoder[0]
            conv.weight.zero_()
            conv.weight[0, enc.evidence_channels, 0] = 1.  # only left flank
            for layer in (enc.score_head[0], enc.score_head[-1]):
                layer.weight.fill_(1.)
                layer.bias.zero_()
            mz = torch.tensor([[100., 110.]]).expand(2, 2)
            intensity = torch.tensor([[.8, 1.]]).expand(2, 2)
            valid = torch.ones_like(mz, dtype=torch.bool)
            centers = torch.full((2, 46, 1), 100.)
            ion_mask = torch.ones_like(centers, dtype=torch.bool)
            cells, ok = enc.select_cells(mz, intensity, valid, centers, centers * 1e-5, ion_mask)
            torch.testing.assert_close(cells[0], cells[1])
            self.assertTrue(ok.all())
            cut = torch.ones((2, 1), dtype=torch.bool)
            x = enc.encode_evidence(cells, ok, cut[:, 0], cut)
            ids = torch.from_numpy(np.stack([encode_residues(s, 2) for s in ("PT","TP")]))
            result = enc.score_cleavages(x, cut, ids)
            self.assertGreater(result[0].item(), result[1].item())

    def test_token_alignment_modifications_and_alphabet(self):
        self.assertEqual(set(TOKEN_ID), set(RESIDUE_MASS))
        expected = [TOKEN_ID[c] for c in "MUCII"] + [0, 0]
        actual = encode_residues("+42.011M+15.995UC+57.021IL-0.50", 7)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.int64)
        self.assertNotEqual(TOKEN_ID["U"], TOKEN_ID["C"])
        self.assertEqual(TOKEN_ID["L"], TOKEN_ID["I"])
        np.testing.assert_array_equal(encode_residues("ACD", 2), [TOKEN_ID["A"], TOKEN_ID["C"]])
        for bad in ("", "+15.995", "M+SC", "ACXX", "AC+12.3.4M"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                encode_residues(bad, 10)

    def test_handedness_mask_and_amp_dtype(self):
        enc = NLSearchScorer(dropout=0.0)
        # Stamp each ID into its embedding to expose off-by-one/side swaps.
        with torch.no_grad():
            w = enc.residue_embedding.weight
            w.copy_(torch.arange(len(w))[:, None].expand_as(w))
        ids = torch.from_numpy(encode_residues("PEPTIDE", 9)).unsqueeze(0)
        mask = torch.arange(8)[None] < 6
        spectral = torch.ones(1, enc.evidence_channels, 8, dtype=torch.float16)
        f = enc.fuse_residues(spectral, mask, ids)
        width = enc.evidence_channels
        self.assertEqual(f.shape, (1, 799, 8))
        self.assertEqual(f.dtype, torch.float16)
        self.assertTrue((f[0, width:width+8, 2] == TOKEN_ID["P"]).all())
        self.assertTrue((f[0, width+8:, 2] == TOKEN_ID["T"]).all())
        self.assertTrue((f[..., 6:] == 0).all())
        self.assertTrue((f[:, :width, :6] == 1).all())
        f.float().sum().backward()
        self.assertGreater(enc.residue_embedding.weight.grad[TOKEN_ID["P"]].abs().sum().item(), 0)
        self.assertEqual(enc.residue_embedding.weight.grad[0].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            enc.fuse_residues(spectral, mask, ids[:, :-1])
