"""Search integration: candidate-specific local residue IDs reach dense AND cached scorers."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "nlsearch" / "psm"))

from nlsearch.psm.residues import encode_residues
from nlsearch.psm.model import NLSearchModel
from nlsearch.search.engine import _make_prefix_builder, score_spectrum_group
from nlsearch.search.spectrum_io import SpectrumRecord


class ResidueSearchTests(unittest.TestCase):
    def test_sequence_and_modifications_follow_each_candidate_in_all_search_paths(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        net = NLSearchModel({"dropout": 0.}, {"lr": 0.00035, "n_epochs": 1},
                           {"max_mz": 6000., "max_pep_len": 8, "max_npeaks": 6}).eval()
        build, stats = _make_prefix_builder(8, 20)
        annotated = ["M+15.995AC+57.021K", "ACKM+15.995", "ACKM", "AUL"]
        bare = ["MACK", "ACKM", "ACKM", "AUL"]
        for a, b in zip(annotated, bare):
            np.testing.assert_array_equal(build(a)[1], encode_residues(b, 8))
        np.testing.assert_array_equal(build(annotated[1])[1], build(annotated[2])[1])
        self.assertAlmostEqual(build(annotated[1])[0][4] - build(annotated[2])[0][4], 15.995, places=3)
        peaks = np.asarray([75., 90., 145., 177., 200., 245.], dtype=np.float32)
        ions = [(b, a, float(build(a)[0][len(b)]) + 18.01056, "p", i == 1)
                for i, (a, b) in enumerate(zip(annotated, bare))]
        group = [(SpectrumRecord(i, str(i), str(i), charge, 250., "", peaks, peaks[::-1].copy(),
                                 np.ones(len(peaks), dtype=bool)), ions) for i, charge in enumerate((2, 3))]
        expected = np.stack([encode_residues(b, 8) for b in bare * 2])
        ref = None
        for chunk, cache, reencode in [(0, False, False), (2, False, False),
                                        (0, True, False), (0, True, True)]:
            net.encoder.search_ion_chunk = chunk
            with mock.patch.object(net.encoder, "score_cleavages", wraps=net.encoder.score_cleavages) as call:
                ranked = score_spectrum_group(net, group, batch_size=2, device=torch.device("cpu"), max_pep_len=8,
                                              top_k=4, min_score=0., prefix_builder=build,
                                              window_cache=cache, reencode_winners=reencode)
                passed = torch.cat([c.args[2] for c in call.call_args_list]).numpy()
                np.testing.assert_array_equal(expected, passed)
            observed = [[(r["spectrum_index"], r["search_result"], r["logit"]) for r in rows] for rows in ranked]
            if ref is None:
                ref = observed
            self.assertEqual([[r[:2] for r in rows] for rows in observed], [[r[:2] for r in rows] for rows in ref])
            np.testing.assert_allclose([[r[2] for r in rows] for rows in observed],
                                       [[r[2] for r in rows] for rows in ref], atol=1e-6)
        self.assertEqual(stats().currsize, 4)
