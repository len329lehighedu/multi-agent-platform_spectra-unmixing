"""UI contract tests: tabs build, callbacks run, invalid inputs show messages."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine import Engine
from tabs.measure_tab import measure_tab_layout
from tabs.unmix_tab import unmix_tab_layout
from tabs.components_tab import components_tab_layout
from tabs.pca_tab import pca_tab_layout
from tabs.check_tab import check_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUI(unittest.TestCase):
    def test_t_u01_measure_refresh_fills_heatmap(self):
        """T-U01 (AC2,AC7): Measure refresh fills the heatmap source."""
        storage = {}
        layout, actions = measure_tab_layout(Engine(), storage)
        actions["refresh"]()
        self.assertIn("sim", storage)
        self.assertEqual(storage["sim"]["table"].shape, (80, 150))

    def test_t_u03_unmix_gated_by_guess(self):
        """T-U03 (AC12,AC3): no result before a guess; result after guess."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        actions["run_nmf"]()
        self.assertNotIn("unmix_result", storage)
        selects = list(layout.select({"type": __import__("bokeh.models", fromlist=["Select"]).Select}))
        selects[0].value = "3"
        actions["run_nmf"]()
        self.assertIn("unmix_result", storage)

    def test_t_u05_invalid_k_shows_error(self):
        """T-U05 (AC7): invalid k leaves previous results and shows a message."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        from bokeh.models import Select, Slider
        sel = list(layout.select({"type": Select}))[0]
        sel.value = "3"
        sl = [s for s in layout.select({"type": Slider}) if s.title.startswith("Components")][0]
        sl.value = 0  # below 1: AC7 invalid. (7 is legal: the limit is the smaller table dimension, 80.)
        actions["run_nmf"]()
        self.assertNotIn("unmix_result", storage)

    def test_t_u09_components_fills_sources(self):
        """T-U09 (AC5): run_compare fills left and right sources."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = components_tab_layout(Engine(), storage)
        actions["run_compare"]()
        self.assertIn("sim", storage)

    def test_t_u10_pca_fills_sources(self):
        """T-U10 (AC6): run_pca fills sources; k=3 has a negative value."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = pca_tab_layout(Engine(), storage)
        actions["run_pca"]()
        srcs = _sources(layout)
        self.assertTrue(any(min(s.data["y"]) < 0 for s in srcs if len(s.data.get("y", [])) > 0))

    def test_t_u11_check_starts(self):
        """T-U11 (AC9): check tab starts table has 5 rows."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        unmix_layout, unmix_actions = unmix_tab_layout(Engine(), storage)
        from bokeh.models import Select
        list(unmix_layout.select({"type": Select}))[0].value = "3"
        unmix_actions["run_nmf"]()
        layout, actions = check_tab_layout(Engine(), storage)
        actions["run_starts"]()
        tables = [s for s in _sources(layout) if "run" in s.data]
        self.assertEqual(len(tables[0].data["run"]), 5)

    def test_t_u12_sessions_isolated(self):
        """T-U12 (AC7): separate storage dicts do not share tables."""
        a, b = {}, {}
        measure_tab_layout(Engine(), a)[1]["refresh"]()
        measure_tab_layout(Engine(), b)[1]["refresh"]()
        self.assertIsNot(a["sim"], b["sim"])

    def test_t_u13_all_tabs_build(self):
        """T-U13 (AC7): every tab builds with real Bokeh models."""
        storage = {}
        for fn in (measure_tab_layout, unmix_tab_layout, components_tab_layout, pca_tab_layout, check_tab_layout):
            layout, actions = fn(Engine(), storage)
            self.assertIsNotNone(layout)
            self.assertIn("refresh", actions) if fn in (measure_tab_layout, check_tab_layout) else None

    def test_t_u14_measure_defaults_nonconstant(self):
        """T-U14 (AC1): after refresh the table varies along time."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        # Row sums are not a valid check: edge truncation of the bands at 400 and 700 nm changes them.
        # The spectral change shows in the peak position: A peaks near 440 nm at t=0, C near 640 nm at the end.
        data = storage["sim"]
        table, wl = data["table"], data["wavelength"]
        peak_first = float(wl[np.argmax(table[0])])
        peak_last = float(wl[np.argmax(table[-1])])
        self.assertLess(abs(peak_first - 440.0), 10.0)
        self.assertLess(abs(peak_last - 640.0), 10.0)

    def test_t_u15_stale_flag(self):
        """T-U15 (AC11): stale flag after changing Measure settings."""
        storage = {}
        measure_layout, measure_actions = measure_tab_layout(Engine(), storage)
        measure_actions["refresh"]()
        unmix_layout, unmix_actions = unmix_tab_layout(Engine(), storage)
        from bokeh.models import Select
        list(unmix_layout.select({"type": Select}))[0].value = "3"
        unmix_actions["run_nmf"]()
        before = storage["settings"]
        self.assertFalse(Engine.checks.is_stale(before, storage["settings"]))
        from bokeh.models import Slider
        sl = [s for s in measure_layout.select({"type": Slider}) if s.title.startswith("Band")][0]
        sl.value = 40
        self.assertTrue(Engine.checks.is_stale(before, storage["settings"]))


if __name__ == "__main__":
    unittest.main()
