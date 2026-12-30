"""UI tests for the two connections: Measure changes mark Unmix stale; each Check press uses new seeds."""
import unittest

from bokeh.models import Button, Div, Select, Slider

from engine import Engine
from tabs.measure_tab import measure_tab_layout
from tabs.unmix_tab import unmix_tab_layout
from tabs.check_tab import check_tab_layout


def _find(layout, model_type, title_prefix=None):
    items = list(layout.select({"type": model_type}))
    if title_prefix is not None:
        items = [i for i in items if i.title.startswith(title_prefix)]
    return items


def _all_text(layout):
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


class TestConnections(unittest.TestCase):
    def test_measure_change_marks_unmix_stale(self):
        """F11 (AC11): after a run, moving a Measure slider shows the Unmix stale line without pressing run."""
        storage = {}
        m_layout, m_actions = measure_tab_layout(Engine(), storage)
        m_actions["refresh"]()
        u_layout, u_actions = unmix_tab_layout(Engine(), storage)
        _find(u_layout, Select)[0].value = "3"
        u_actions["run_nmf"]()
        self.assertNotIn("Stale", _all_text(u_layout))
        rate = _find(m_layout, Slider, "Rate A to B")[0]
        rate.value = rate.value + 0.005
        self.assertIn("Stale", _all_text(u_layout))

    def test_each_press_uses_new_seeds(self):
        """AC9: pressing the starts button twice with the same base seed gives different seed blocks."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        u_layout, u_actions = unmix_tab_layout(Engine(), storage)
        _find(u_layout, Select)[0].value = "3"
        u_actions["run_nmf"]()
        c_layout, c_actions = check_tab_layout(Engine(), storage)
        c_actions["run_starts"]()
        first = _all_text(c_layout)
        c_actions["run_starts"]()
        second = _all_text(c_layout)
        self.assertIn("seed block 0 to 4", first)
        self.assertIn("seed block 100 to 104", second)


if __name__ == "__main__":
    unittest.main()
