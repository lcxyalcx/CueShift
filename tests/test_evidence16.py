"""Synthetic tests for offline scoring, without model data or simulation."""

import unittest

import numpy as np

from cueshift.evidence16.evidence16 import FROZEN, RULES, margin, score


class ScoreTests(unittest.TestCase):
    def test_rubric(self):
        self.assertEqual(len({item[0] for item in RULES}), 16)
        self.assertEqual({item[0] for item in RULES if not item[-1]}, FROZEN)
        self.assertEqual(len({item[2] for item in RULES}), 5)

    def test_score(self):
        self.assertEqual(score(0, [1, 1]), 0)
        self.assertEqual(score(1, []), 100)
        self.assertEqual(score(1, [0, 0]), 50)
        self.assertEqual(score(1, [0, 1]), 75)
        self.assertEqual(score(1, [1, 1]), 100)

    def test_pixel_margin(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[2:7, 2:7] = True
        self.assertEqual(margin(mask, (4, 4)), 1)
        self.assertEqual(margin(mask, (0, 0)), 0)
        self.assertLess(margin(mask, (2, 4)), 1)


if __name__ == "__main__":
    unittest.main()
