"""Tests for checks: residual structure, stale flag and chosen k."""
import unittest

import numpy as np

from engine import checks


class TestChecks(unittest.TestCase):
    def test_t_e11_structure_label(self):
        """T-E11 (AC10): smooth residual is structured; iid noise is random."""
        x = np.linspace(0, 1, 100)
        smooth = np.outer(np.ones(80), np.sin(3 * x))
        self.assertEqual(checks.residual_summary(smooth)["label"], "structured")
        rng = np.random.default_rng(0)
        noise = rng.standard_normal((80, 150))
        self.assertEqual(checks.residual_summary(noise)["label"], "random")

    def test_is_stale(self):
        """AC11: no run is stale; changed settings are stale; identical are not."""
        self.assertTrue(checks.is_stale(None, (0.01, 0.06, 0.03, 30)))
        self.assertTrue(checks.is_stale((0.01, 0.06, 0.03, 30), (0.02, 0.06, 0.03, 30)))
        self.assertFalse(checks.is_stale((0.01, 0.06, 0.03, 30), (0.01, 0.06, 0.03, 30)))


if __name__ == "__main__":
    unittest.main()
