"""Regression checks for residue modifications at peptide boundary positions."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlsearch.constants import H2O
from nlsearch.psm.model import NLSearchModel
from nlsearch.search.peptide_utils import (
    add_shift_to_sequence,
    build_prefix_masses,
    compute_neutral_mass,
    enumerate_mod_site_combinations,
    neutral_mass_from_prefix,
)


OXIDATION = 15.995
CARBAMIDOMETHYL = 57.021


def enumerate_states(sequence, cap=2, fixed=None, variable=None):
    return list(enumerate_mod_site_combinations(
        sequence,
        fixed_mods=fixed or {},
        variable_mods={"M": [OXIDATION]} if variable is None else variable,
        max_variable_mods=cap,
    ))


def state_identity(state):
    sites, nterm, shifts = state
    return tuple(sorted(sites)), nterm, tuple(shifts)


class TerminalModificationTests(unittest.TestCase):
    def test_first_and_last_methionine_are_both_eligible(self):
        for sequence, position in (("MPEPTIDE", 0), ("PEPTIDEM", 7), ("M", 0)):
            with self.subTest(sequence=sequence):
                states = enumerate_states(sequence)
                self.assertEqual(len(states), 2)
                self.assertEqual({tuple(sites) for sites, _, _ in states}, {(), ((position, OXIDATION),)})
                oxidized = next(state for state in states if state[0])
                self.assertEqual(oxidized[1], 0.0)
                self.assertEqual(oxidized[2][position], OXIDATION)
                annotation = add_shift_to_sequence(sequence, oxidized[2], oxidized[1])
                expected = sequence[:position + 1] + "+15.995" + sequence[position + 1:]
                self.assertEqual(annotation, expected)

    def test_two_terminal_methionines_allow_the_double_oxidized_state(self):
        states = enumerate_states("MAM", cap=2)
        self.assertEqual(len(states), 4)
        self.assertEqual(
            {tuple(position for position, _ in sites) for sites, _, _ in states},
            {(), (0,), (2,), (0, 2)},
        )
        self.assertEqual(len({state_identity(state) for state in states}), 4)
        self.assertEqual(max(len(sites) for sites, _, _ in states), 2)

    def test_maximum_variable_modifications_and_unique_combinations(self):
        expected_counts = {0: 1, 1: 6, 2: 16, 5: 32, 8: 32}
        for cap, expected_count in expected_counts.items():
            with self.subTest(cap=cap):
                states = enumerate_states("MMMMM", cap=cap)
                self.assertEqual(len(states), expected_count)
                self.assertEqual(len({state_identity(state) for state in states}), expected_count)
                annotations = {add_shift_to_sequence("MMMMM", shifts, nterm) for _, nterm, shifts in states}
                self.assertEqual(len(annotations), expected_count)
                for sites, _, shifts in states:
                    self.assertLessEqual(len(sites), cap)
                    self.assertEqual(sum(shift != 0 for shift in shifts), len(sites))
                    self.assertEqual(len({position for position, _ in sites}), len(sites))

    def test_fixed_terminal_cysteines_do_not_consume_variable_budget(self):
        fixed = {"C": [CARBAMIDOMETHYL]}
        for cap, expected_count in ((0, 1), (1, 2), (2, 2)):
            with self.subTest(cap=cap):
                states = enumerate_states("CAMC", cap=cap, fixed=fixed)
                self.assertEqual(len(states), expected_count)
                for sites, nterm, shifts in states:
                    self.assertEqual(nterm, 0.0)
                    self.assertIn((0, CARBAMIDOMETHYL), sites)
                    self.assertIn((3, CARBAMIDOMETHYL), sites)
                    self.assertEqual(shifts[0], CARBAMIDOMETHYL)
                    self.assertEqual(shifts[3], CARBAMIDOMETHYL)
                    self.assertLessEqual(sum(position == 2 for position, _ in sites), cap)

    def test_explicit_nterm_choice_still_consumes_one_variable_slot(self):
        states = enumerate_states("MAM", cap=2, variable={"M": [OXIDATION], "NTERM": [42.011]})
        self.assertEqual(len(states), 7)
        self.assertEqual(len({state_identity(state) for state in states}), 7)
        nterm_states = [state for state in states if state[1] != 0]
        self.assertEqual(len(nterm_states), 3)
        for sites, nterm, shifts in states:
            self.assertLessEqual(len(sites), 2)
            if nterm:
                self.assertEqual(nterm, 42.011)
                self.assertIn((-1, 42.011), sites)
                self.assertLessEqual(sum(shift != 0 for shift in shifts), 1)
        self.assertTrue(any((-1, 42.011) in sites and (0, OXIDATION) in sites for sites, _, _ in states))
        self.assertFalse(any(nterm and shifts[0] and shifts[2] for _, nterm, shifts in states))

        # A fixed N-terminal mass does not spend the variable-modification cap.
        fixed_nterm_states = enumerate_states("MAM", cap=1, fixed={"NTERM": [42.011]})
        self.assertEqual(len(fixed_nterm_states), 3)
        self.assertTrue(all(nterm == 42.011 for _, nterm, _ in fixed_nterm_states))

    def test_sequences_without_terminal_methionine_keep_expected_states(self):
        cases = {
            "ACDEK": {()},
            "ACMDEK": {(), (2,)},
            "AMAMK": {(), (1,), (3,), (1, 3)},
            "AMMAMK": {(), (1,), (2,), (4,), (1, 2), (1, 4), (2, 4)},
        }
        for sequence, expected in cases.items():
            with self.subTest(sequence=sequence):
                states = enumerate_states(sequence, cap=2)
                actual = {tuple(position for position, _ in sites) for sites, _, _ in states}
                self.assertEqual(actual, expected)
                self.assertEqual(len(states), len(expected))

    def test_terminal_oxidation_flows_into_precursor_prefix_and_fragment_masses(self):
        sequence = "MAM"
        states = enumerate_states(sequence, cap=2)
        prefixes = []
        by_positions = {}
        for index, state in enumerate(states):
            sites, nterm, shifts = state
            annotation = add_shift_to_sequence(sequence, shifts, nterm)
            unmodified, prefix = build_prefix_masses(annotation, max_pep_len=6)
            self.assertEqual(unmodified, sequence)
            self.assertAlmostEqual(neutral_mass_from_prefix(prefix), compute_neutral_mass(sequence, nterm, shifts), delta=1e-4)
            self.assertAlmostEqual(float(prefix[len(sequence)] + H2O), compute_neutral_mass(sequence, nterm, shifts), delta=1e-4)
            prefixes.append(prefix)
            by_positions[tuple(position for position, _ in sites)] = index

        baseline = prefixes[by_positions[()]]
        np.testing.assert_allclose(prefixes[by_positions[(0,)]] - baseline,
                                   [0, OXIDATION, OXIDATION, OXIDATION, 0, 0, 0], atol=3e-5)
        np.testing.assert_allclose(prefixes[by_positions[(2,)]] - baseline,
                                   [0, 0, 0, OXIDATION, 0, 0, 0], atol=3e-5)

        torch.manual_seed(1)
        module = NLSearchModel(
            model_params={"dropout": 0.0},
            train_params={"lr": 0.00035, "n_epochs": 50},
            meta_params={"max_mz": 6000.0, "max_pep_len": 6, "max_npeaks": 2,
                         "fragment_tolerance_ppm": 20.0},
        )
        count = len(states)
        features = module.build_candidate_features(
            torch.tensor([[100.0, 200.0]]).expand(count, -1),
            torch.tensor([[0.5, 0.5]]).expand(count, -1),
            torch.ones(count, 2, dtype=torch.bool),
            torch.from_numpy(np.stack(prefixes)),
            torch.full((count,), len(sequence), dtype=torch.long),
            torch.full((count,), 3, dtype=torch.long),
        )
        theory = features["theoretical_mz"]
        for hypothesis_index, hypothesis in enumerate(module.hypotheses):
            for positions, sample_index in by_positions.items():
                with self.subTest(hypothesis=hypothesis.label, modified_positions=positions):
                    difference = theory[sample_index, hypothesis_index, :2] - theory[by_positions[()], hypothesis_index, :2]
                    contains_modified_residue = (0 in positions) if hypothesis.series == "b" else (2 in positions)
                    expected = OXIDATION / hypothesis.charge if contains_modified_residue else 0.0
                    torch.testing.assert_close(difference, torch.full_like(difference, expected), atol=4e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
