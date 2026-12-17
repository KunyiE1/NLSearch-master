"""The clipped-tail speedup must preserve the original peak identity, not just final logits."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nlsearch.psm.encoder import NLSearchScorer
from nlsearch.psm.window_cache import build_window_cache, select_window_cached


def dense_oracle(net, mz, intensity, valid, rows, center, scale, slot_ok):
    # Evaluate every peak and use ordinary argmax in ORIGINAL peak order.
    # This oracle does not use any cached/sorted tensors or window membership.
    b, h, c = center.shape
    p = mz.shape[-1]
    r = (mz[rows, None, None, :] - center[..., None]) / scale[..., None]
    g = torch.exp(-0.5 * r.clamp(-8., 8.).square())
    ok = slot_ok[..., None] & valid[rows, None, None, :]
    cells = torch.stack((g, intensity[rows, None, None, :].expand_as(g)), dim=1)
    v = net.cell_encoder(cells.reshape(b, 2, h*c, p))
    s = g.reshape(b, 1, h*c, p) * net.peak_selector(v).sigmoid()
    score = s.reshape_as(g).masked_fill(~ok, -torch.inf)
    idx = score.argmax(-1)
    features = torch.cat((v, s), dim=1)
    keep = idx.reshape(b, 1, h*c, 1).expand(-1, features.shape[1], -1, 1)
    picked = features.gather(-1, keep).reshape(b, -1, h, c)
    has_peak = ok.any(-1)
    return picked.masked_fill(~has_peak[:, None], 0), idx.masked_fill(~has_peak, -1)


class WindowCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(84)
        torch.set_num_threads(1)

    @torch.no_grad()
    def check(self, net, mz, intensity, valid, rows, center, scale, slot_ok):
        ref, ref_idx = dense_oracle(net, mz, intensity, valid, rows, center, scale, slot_ok)
        cache = build_window_cache(net, mz, intensity, valid)
        got, got_idx = select_window_cached(net, cache, rows, center, scale, slot_ok,
                                             return_indices=True)
        ids_only = select_window_cached(net, cache, rows, center, scale, slot_ok,
                                        return_indices_only=True)
        self.assertTrue(torch.equal(got_idx, ids_only))
        self.assertTrue(torch.equal(got_idx, ref_idx), f"unequal selected peak indices: {(got_idx != ref_idx).sum().item()}")
        torch.testing.assert_close(got[:, :-1], ref[:, :-1], rtol=3e-5, atol=3e-7)
        # The floor is about 1e-14; a usual 1e-7 atol would let zero pass.
        torch.testing.assert_close(got[:, -1], ref[:, -1], rtol=3e-5, atol=1e-26)
        self.assertEqual(torch.count_nonzero(got.masked_select((ref_idx == -1)[:, None])).item(), 0)
        return got, got_idx

    def random_case(self, device):
        net = NLSearchScorer(dropout=0).eval().to(device)
        mz = torch.randint(0, 27, (3, 43)).float() + 400.  # repeated & unsorted m/z
        intensity = torch.rand_like(mz) / 3
        valid = torch.rand_like(mz) > .25
        valid[1] = False
        rows = torch.tensor([2, 0, 2, 1, 0])
        center = 399 + torch.rand(5, 46, 6) * 50
        scale = torch.stack((center[..., 0]*20e-6, *[torch.full_like(center[..., 0], x)
                             for x in (0.05, .025, .5, 2., 50.)]), dim=-1)
        slot_ok = torch.rand_like(center) > .15
        slot_ok[0, 23:] = False
        self.check(net, *(x.to(device) for x in (mz, intensity, valid, rows, center, scale, slot_ok)))

    def test_reference_scores_and_peak_id_including_masks_and_repeated_spectra(self):
        self.random_case('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_reference_scores_and_peak_id_on_cuda(self):
        # Test ordinary FP32 as in the packaged search.
        prev_matmul = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self.random_case('cuda')
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            torch.backends.cudnn.allow_tf32 = prev_cudnn

    @torch.no_grad()
    def test_window_can_contain_peaks_but_the_best_peak_is_outside(self):
        net = NLSearchScorer(dropout=0).eval()
        for m in (net.cell_encoder[0], net.cell_encoder[2], net.peak_selector):
            m.weight.zero_()
        # Strong negative response to g: exact mass match receives zero;
        # every clipped far peak has the same strictly positive score.
        net.cell_encoder[0].weight[0, 0] = 2
        net.cell_encoder[2].weight[0, 0] = 2
        net.peak_selector.weight[0, 0] = -1000
        mz = torch.tensor([[140., 100., 60., 100., 200.]])
        intensity = torch.tensor([[.3, .1, .4, .12, .08]])
        valid = torch.tensor([[False, True, True, True, True]])
        center = torch.full((1, 46, 1), 100.)
        got, idx = self.check(net, mz, intensity, valid, torch.tensor([0]), center,
                              torch.ones_like(center), torch.ones_like(center, dtype=torch.bool))
        self.assertTrue((idx == 2).all())
        self.assertTrue((got[:, -1] > 0).all())

    @torch.no_grad()
    def test_original_index_ties_duplicate_mass_and_fp32_clip_boundaries(self):
        net = NLSearchScorer(dropout=0).eval()
        net.peak_selector.weight.zero_()  # use proximity alone to select
        center = torch.tensor([[[128.]]]).expand(4, 46, 1)
        before = torch.nextafter(torch.tensor(136.), torch.tensor(128.))
        after = torch.nextafter(torch.tensor(136.), torch.tensor(160.))
        mz = torch.tensor([[140., 120., 136., 117., 100.],
                           [95., 136., before.item(), after.item(), 99.],
                           [130., 126., 130., 128., 125.],
                           [128., 130., 128., 126., 128.]])
        valid = torch.ones_like(mz, dtype=torch.bool)
        valid[2, 3] = False
        valid[3, 0] = False
        _, idx = self.check(net, mz, torch.arange(20).float().reshape_as(mz)/20, valid,
                            torch.arange(4), center, torch.ones_like(center),
                            torch.ones_like(center, dtype=torch.bool))
        # First original (not mass-sorted) wins ties. One ULP inside wins.
        self.assertEqual(idx[:, 0, 0].tolist(), [0, 2, 0, 2])

    @torch.no_grad()
    def test_all_256_peaks_in_window_even_if_winner_is_last(self):
        net = NLSearchScorer(dropout=0).eval()
        net.peak_selector.weight.zero_()
        mz = 400. + torch.arange(256, dtype=torch.float32)[None] / 256.
        center = torch.full((1, 46, 2), float(mz[0, -1]))
        _, idx = self.check(net, mz, mz/1000, torch.ones_like(mz, dtype=torch.bool),
                            torch.tensor([0]), center, torch.ones_like(center),
                            torch.ones_like(center, dtype=torch.bool))
        self.assertTrue((idx == 255).all())

    @torch.no_grad()
    def test_peak_reduction_spans_workspace_blocks(self):
        # Deliberately split a query across multiple workspace blocks: a later
        # block may replace a winner, but may not overwrite one with a loser.
        net = NLSearchScorer(dropout=0).eval()
        net.peak_selector.weight.zero_()
        mz = torch.tensor([[100.2, 100.4, 100.6, 100.8, 100., 101.]])
        center = torch.tensor([[[101., 100., 100.4]]])
        with patch("nlsearch.psm.window_cache._MAX_NEAR_CELLS", 4):
            _, idx = self.check(net, mz, mz/1000, torch.ones_like(mz, dtype=torch.bool),
                                torch.tensor([0]), center, torch.ones_like(center),
                                torch.ones_like(center, dtype=torch.bool))
        self.assertEqual(idx.flatten().tolist(), [5, 4, 1])

    @torch.no_grad()
    def test_empty_windows_reuse_encoded_tail_across_candidates_and_batches(self):
        net = NLSearchScorer(dropout=0).eval()
        mz = torch.arange(12.).reshape(2, 6) + 400
        intensity = torch.rand_like(mz)
        valid = torch.ones_like(mz, dtype=torch.bool)
        cells = []
        hook = net.cell_encoder.register_forward_pre_hook(
            lambda _mod, inputs: cells.append(inputs[0].numel() // 2))
        try:
            cache = build_window_cache(net, mz, intensity, valid)
            for rows in (torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1, 1])):
                center = torch.full((len(rows), 46, 9), 700.)
                got = select_window_cached(net, cache, rows, center, torch.ones_like(center),
                                           torch.ones_like(center, dtype=torch.bool))
                self.assertTrue((got[:, -1] > 0).all())
        finally:
            hook.remove()
        self.assertEqual(sum(cells), mz.numel(), "all-far rows must reuse the per-spectrum tail embeddings")


if __name__ == '__main__':
    unittest.main()
