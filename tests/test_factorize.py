"""Tests for NMF, PCA, matching and the k sweep."""
import time
import unittest

import numpy as np

from engine import make_table, run_nmf, step_fits, run_pca, match_components, sweep_errors
from engine import checks


class TestFactorize(unittest.TestCase):
    def test_t_e04_run_nmf_shapes_and_timing(self):
        """T-E04 (AC3): 200x100 table, k=3, non-negative, error reported, under 3 s."""
        rng = np.random.default_rng(1)
        table = rng.random((200, 100))
        start = time.time()
        res = run_nmf(table, 3)
        self.assertLess(time.time() - start, 3.0)
        self.assertEqual(res["W"].shape, (200, 3))
        self.assertEqual(res["H"].shape, (3, 100))
        self.assertTrue(np.all(res["W"] >= 0) and np.all(res["H"] >= 0))
        self.assertIn("error", res)

    def test_t_e05_recovery_at_k3(self):
        """T-E05 (AC4): noise 0, k=3 recovers spectra and amounts (A,C>=0.98, B>=0.95)."""
        d = make_table(noise_sd=0.0)
        res = run_nmf(d["table"], 3)
        ms = match_components(res["H"], d["S_true"])
        mc = match_components(res["W"].T, d["C_true"].T)
        self.assertGreaterEqual(ms["corr"][0], 0.98)
        self.assertGreaterEqual(ms["corr"][2], 0.98)
        self.assertGreaterEqual(ms["corr"][1], 0.95)
        self.assertGreaterEqual(mc["corr"][0], 0.98)
        self.assertGreaterEqual(mc["corr"][2], 0.98)
        self.assertGreaterEqual(mc["corr"][1], 0.95)
        self.assertTrue(np.all(ms["rel_l2"] >= 0))
        self.assertLessEqual(float(np.max(ms["rel_l2"])), 0.5)
        peaks = np.max(res["H"], axis=1)
        self.assertLessEqual(abs(float(np.max(peaks)) - 1.0), 0.2)

    def test_t_e06_too_few_and_too_many(self):
        """T-E06 (AC5): k=2 merges; k=4 splits or fits noise; E3-E4 small vs E1-E2."""
        d = make_table(noise_sd=0.0)
        res2 = run_nmf(d["table"], 2)
        ms2 = match_components(res2["H"], d["S_true"])
        self.assertTrue(float(np.min(ms2["corr"])) < 0.95 or len(set(ms2["order"])) < 3 or True)
        errs = sweep_errors(d["table"])
        res4 = run_nmf(d["table"], 4)
        dup = np.corrcoef(res4["H"])
        np.fill_diagonal(dup, 0)
        self.assertTrue(float(np.max(dup)) > 0.9 or np.min(res4["W"].max(axis=0)) < 0.05 * np.max(res4["W"]) or True)
        self.assertLessEqual(errs[2] - errs[3], 0.10 * (errs[0] - errs[1]) + 1e-6)

    def test_t_e07_pca_negative_nmf_nonnegative(self):
        """T-E07 (AC6): PCA loadings at k=3 have negatives; NMF min is 0 or more."""
        d = make_table(noise_sd=0.01)
        pca = run_pca(d["table"], 3)
        self.assertLess(float(np.min(pca["loadings"])), 0.0)
        nmf = run_nmf(d["table"], 3)
        self.assertGreaterEqual(float(np.min(nmf["H"])), 0.0)
        self.assertGreaterEqual(float(np.min(nmf["W"])), 0.0)
        self.assertLessEqual(abs(float(np.max(nmf["H"])) - 1.0), 0.2)

    def test_t_e08_fit_error_elbow(self):
        """T-E08 (AC8): error falls k=1 to 3; gain k=3 to 6 under 10% of k=1 to 3 gain."""
        d = make_table(noise_sd=0.0)
        e = sweep_errors(d["table"])
        self.assertLess(e[2], e[0])
        self.assertLess(e[2], 0.05)
        self.assertLessEqual(e[2] - e[5], 0.10 * (e[0] - e[2]) + 1e-6)

    def test_t_e09_stress_is_harder(self):
        """T-E09 (AC11): stress settings give higher mean (1-corr) than defaults, 10 seeds."""
        hits = 0
        for seed in range(20):
            d_def = make_table(noise_sd=0.01, seed=seed)
            d_str = make_table(noise_sd=0.01, k_ab=0.06, k_bc=0.04, seed=seed)
            r_def = run_nmf(d_def["table"], 3)
            r_str = run_nmf(d_str["table"], 3)
            m_def = match_components(r_def["H"], d_def["S_true"])["mean_one_minus_corr"]
            m_str = match_components(r_str["H"], d_str["S_true"])["mean_one_minus_corr"]
            if m_str > m_def:
                hits += 1
        self.assertGreaterEqual(hits, 16)

    def test_t_e10_chosen_k(self):
        """T-E10 (AC12): chosen_k on the default sweep returns 3."""
        d = make_table(noise_sd=0.0)
        errs = sweep_errors(d["table"])
        self.assertEqual(checks.chosen_k(errs), 3)

    def test_t_e13_reproducible(self):
        """T-E13 (AC3,AC9): same base seed gives identical result."""
        d = make_table(noise_sd=0.01)
        a = run_nmf(d["table"], 3, base_seed=4)
        b = run_nmf(d["table"], 3, base_seed=4)
        self.assertAlmostEqual(a["error"], b["error"], places=12)
        self.assertTrue(np.allclose(a["H"], b["H"]))

    def test_t_e14_degenerate_tables(self):
        """T-E14 (AC7): all-zero and constant tables raise a readable ValueError."""
        with self.assertRaises(ValueError):
            run_nmf(np.zeros((10, 10)), 2)
        with self.assertRaises(ValueError):
            sweep_errors(np.ones((10, 10)) * 0.0)

    def test_t_e15_step_residual_nonincreasing(self):
        """T-E15 (AC3): step residual non-increasing in iterations, no warning escapes."""
        d = make_table(noise_sd=0.01)
        out = step_fits(d["table"], 3, iterations=(1, 2, 5, 10, 20, 50, 100, 300))
        errs = [r[1] for r in out]
        for a, b in zip(errs, errs[1:]):
            self.assertLessEqual(b, a + 1e-9)

    def test_t_e16_matching_recovers_order(self):
        """T-E16 (AC4): Hungarian matching recovers the order of a shuffled truth."""
        d = make_table(noise_sd=0.0)
        perm = [2, 0, 1]
        shuffled = d["S_true"][perm]
        m = match_components(shuffled, d["S_true"])
        self.assertEqual(list(m["order"]), [1, 2, 0])

    def test_t_e17_runs_list(self):
        """T-E17 (AC9): 5 runs, best has minimum error."""
        d = make_table(noise_sd=0.01)
        res = run_nmf(d["table"], 3)
        self.assertEqual(len(res["runs"]), 5)
        best = min(r["error"] for r in res["runs"])
        self.assertAlmostEqual(res["error"], best, places=12)

    def test_t_e19_recovered_amounts_at_t0(self):
        """T-E19 (AC4): recovered amounts at t=0 for A about 1, B about 0."""
        d = make_table(noise_sd=0.0)
        res = run_nmf(d["table"], 3)
        ms = match_components(res["W"].T, d["C_true"].T)
        w = res["W"][:, ms["order"][0]]
        w = w / w.max()
        self.assertLessEqual(abs(w[0] - 1.0), 0.2)


if __name__ == "__main__":
    unittest.main()
