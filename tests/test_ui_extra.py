"""UI tests for the remaining plan cases: T-U02, T-U04, T-U06, T-U07, T-U08."""
import unittest

from bokeh.models import ColumnDataSource, Select, Slider

from engine import Engine
from tabs.measure_tab import measure_tab_layout
from tabs.unmix_tab import unmix_tab_layout
from tabs.check_tab import check_tab_layout


def _find(layout, model_type, title_prefix=None):
    items = list(layout.select({"type": model_type}))
    if title_prefix is not None:
        items = [i for i in items if i.title.startswith(title_prefix)]
    return items


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUIExtra(unittest.TestCase):
    def test_t_u02_measure_redraw_on_settings(self):
        """T-U02 (AC11): changing k_ab and band width redraws the heatmap and slice; Unmix result is not recomputed."""
        storage = {}
        layout, actions = measure_tab_layout(Engine(), storage)
        actions["refresh"]()
        before = storage["sim"]["table"].copy()
        k_ab = _find(layout, Slider, "Rate A to B")[0]
        width = _find(layout, Slider, "Band width")[0]
        k_ab.value = 0.2
        width.value = 45
        after = storage["sim"]["table"]
        self.assertFalse((before == after).all())
        self.assertNotIn("unmix_result", storage)
        heat = [s for s in _sources(layout) if "image" in s.data]
        self.assertTrue(heat)

    def test_t_u04_shown_iterations_updates_step_view(self):
        """T-U04 (AC7,AC3): changing shown_iterations updates the fit_by_step marker without error."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "3"
        actions["run_nmf"]()
        shown = [s for s in _find(layout, Slider) if s.title.startswith("Update step")][0]
        shown.value = 0
        marker_first = [s.data for s in _sources(layout) if len(s.data.get("x", [])) == 1]
        shown.value = len(Engine.STEP_ITERATIONS) - 1
        marker_last = [s.data for s in _sources(layout) if len(s.data.get("x", [])) == 1]
        self.assertTrue(marker_first)
        self.assertTrue(marker_last)
        self.assertNotEqual(marker_first[0]["x"], marker_last[0]["x"])

    def test_t_u06_double_click_run(self):
        """T-U06 (AC7): pressing run_nmf twice runs without exception and gives one consistent result."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "3"
        actions["run_nmf"]()
        first = storage["unmix_result"]["error"]
        actions["run_nmf"]()
        second = storage["unmix_result"]["error"]
        self.assertAlmostEqual(first, second, places=12)

    def test_t_u07_tabs_before_any_run(self):
        """T-U07 (AC7): Unmix and Check show a data-free state without error; Measure shows the default table."""
        storage = {}
        measure_layout, measure_actions = measure_tab_layout(Engine(), storage)
        measure_actions["refresh"]()
        self.assertEqual(storage["sim"]["table"].shape, (80, 150))
        unmix_layout, unmix_actions = unmix_tab_layout(Engine(), storage)
        unmix_actions["refresh"]()
        check_layout, check_actions = check_tab_layout(Engine(), storage)
        check_actions["refresh"]()
        self.assertNotIn("unmix_result", storage)

    def test_t_u08_defaults_work_in_unmix(self):
        """T-U08 (AC4,AC6): with defaults and a guess set, run fills curves labelled A, B, C; A decreases and C increases."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "3"
        actions["run_nmf"]()
        result = storage["unmix_result"]
        sim = storage["sim"]
        match = Engine.match_components(result["W"].T, sim["C_true"].T)
        amounts = result["W"][:, match["order"]]
        self.assertLess(amounts[-1, 0], amounts[0, 0])
        self.assertGreater(amounts[-1, 2], amounts[0, 2])
        spec_srcs = [s for s in _sources(layout) if len(s.data.get("y", [])) == 150]
        self.assertTrue(spec_srcs)


if __name__ == "__main__":
    unittest.main()
