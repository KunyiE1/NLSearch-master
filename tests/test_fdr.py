"""The published FDR rule uses one cutoff for every distinct score."""
import unittest

import pandas as pd

from nlsearch.search.fdr import compute_psm_q_values


class TestFDR(unittest.TestCase):
    def test_tied_winners_have_one_q_value(self):
        for middle in ([True, False], [False, True]):
            table = pd.DataFrame({"score": [4., 3., 3., 2.],
                                  "is_decoy": [False, *middle, False]})
            observed = compute_psm_q_values(table)
            self.assertEqual(observed.q_value.tolist(), [0., 1/3, 1/3, 1/3])

    def test_empty(self):
        empty = pd.DataFrame(columns=["score", "is_decoy"])
        self.assertTrue(compute_psm_q_values(empty).empty)

    def test_only_decoys(self):
        table = pd.DataFrame({"score": [1., 2.], "is_decoy": [True, True]})
        self.assertEqual(compute_psm_q_values(table).q_value.tolist(), [1., 1.])
