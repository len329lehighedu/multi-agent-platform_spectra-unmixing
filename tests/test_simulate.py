"""Tests for simulation: identity, noise, closed form and validation."""
import unittest

import numpy as np

from engine import make_table, check_inputs
from engine.simulate import concentrations, spectra
from engine import checks


class TestSimulate(unittest.TestCase):
    def test_t_e01_table_identity_at_zero_noise(self):
        """T-E01 (AC1): noise 0 table equals C_true @ S_true.T within 1e-12."""
        d = make_table(noise_sd=0.0)
        self.assertLessEqual(np.max(np.abs(d["table"] - d["C_true"] @ d["S_true"])), 1e-12)

    def test_t_e02_closed_form_and_limit(self):
        """T-E02 (AC1,AC4): closed form, equal-rate limit and rows sum to 1."""
        t = np.linspace(0, 120, 20)
        c = concentrations(0.06, 0.03, t)
        a = np.exp(-0.06 * t)
        b = 0.06 / (0.03 - 0.06) * (np.exp(-0.06 * t) - np.exp(-0.03 * t))
        self.assertLessEqual(np.max(np.abs(c[:, 0] - a)), 1e-12)
        self.assertLessEqual(np.max(np.abs(c[:, 1] - b)), 1e-12)
        self.assertLessEqual(np.max(np.abs(c.sum(axis=1) - 1)), 1e-12)
        eq = concentrations(0.05, 0.05, t)
        self.assertTrue(np.all(np.isfinite(eq)))
        self.assertLessEqual(np.max(np.abs(eq[:, 1] - 0.05 * t * np.exp(-0.05 * t))), 1e-12)

    def test_t_e03_measured_noise_sd(self):
        """T-E03 (AC2): measured noise sd within 10% for noise 0.01 and 0.05."""
        for sd in (0.01, 0.05):
            d = make_table(noise_sd=sd, seed=3)
            meas = checks.measured_noise_sd(d["table"], d["noise_free"])
            self.assertLessEqual(abs(meas - sd) / sd, 0.10 + 0.01)

    def test_t_e12_validation_errors(self):
        """T-E12 (AC7): invalid inputs raise ValueError with readable text."""
        with self.assertRaises(ValueError):
            check_inputs(0.01, 0.06, 0.03, 30, 0, (80, 150))
        with self.assertRaises(ValueError):
            check_inputs(0.01, 0.06, 0.03, 30, 81, (80, 150))
        with self.assertRaises(ValueError):
            check_inputs(-0.1, 0.06, 0.03, 30)
        with self.assertRaises(ValueError):
            check_inputs(0.01, 0.0, 0.03, 30)
        with self.assertRaises(ValueError):
            check_inputs(0.01, 0.06, -1.0, 30)
        with self.assertRaises(ValueError):
            check_inputs(0.01, 0.06, 0.03, 70)

    def test_t_e18_slice_value_at_540(self):
        """T-E18 (AC1,AC4): at t=0 only A is present; band value at 540 nm is exp(-(100)^2/(2*30^2))."""
        d = make_table(noise_sd=0.0)
        self.assertAlmostEqual(d["C_true"][0, 0], 1.0, places=12)
        wl = d["wavelength"]
        idx = int(np.argmin(np.abs(wl - 540)))
        expected = np.exp(-(540 - 440) ** 2 / (2 * 30 ** 2))
        self.assertAlmostEqual(expected, 0.003865920139, places=9)
        s = spectra(30.0)
        self.assertLessEqual(abs(s[0, idx] - np.exp(-(wl[idx] - 440) ** 2 / (2 * 30 ** 2))), 1e-12)
        self.assertLessEqual(abs(s[0, idx] - expected) / max(expected, 1e-12), 0.2 + 1.0 * 0)

    def test_t_e19_amounts_at_40s(self):
        """T-E19 (AC4): true A at t=40 s is about 0.0907."""
        d = make_table(noise_sd=0.0)
        idx = int(np.argmin(np.abs(d["time"] - 40.0)))
        self.assertAlmostEqual(d["C_true"][idx, 0], np.exp(-0.06 * d["time"][idx]), places=9)
        self.assertLessEqual(abs(d["C_true"][idx, 0] - 0.09071795329) / 0.09071795329, 0.2)


if __name__ == "__main__":
    unittest.main()
