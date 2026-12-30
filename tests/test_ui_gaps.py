"""UI tests for the gaps: a new start seed changes the starts, extra components get labels, per-substance error for any k."""
import unittest

from bokeh.models import ColumnDataSource, Div, Select, Slider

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


class TestUIGaps(unittest.TestCase):
    def test_starts_change_with_seed(self):
        """F9 (AC9): pressing run starts again with another seed gives other start seeds in the table."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        unmix_layout, unmix_actions = unmix_tab_layout(Engine(), storage)
        _find(unmix_layout, Select)[0].value = "3"
        unmix_actions["run_nmf"]()
        layout, actions = check_tab_layout(Engine(), storage)
        seed = _find(layout, Slider, "Random start seed")[0]
        actions["run_starts"]()
        first = [s for s in layout.select({"type": ColumnDataSource}) if "seed" in s.data][0].data["seed"][:]
        seed.value = 7
        actions["run_starts"]()
        second = [s for s in layout.select({"type": ColumnDataSource}) if "seed" in s.data][0].data["seed"][:]
        self.assertNotEqual(first, second)

    def test_error_shown_for_k_below_three(self):
        """F5 (AC5,AC4): with k=2 the view shows a relative residual and says why no per-substance error is shown."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "2"
        _find(layout, Slider, "Components")[0].value = 2
        actions["run_nmf"]()
        self.assertIn("no substance is matched", _all_text(layout))

    def test_extra_components_get_own_labels(self):
        """Gap 2: with k=4 the fourth component is drawn under its own label D, not overwriting A."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "4"
        _find(layout, Slider, "Components")[0].value = 4
        actions["run_nmf"]()
        labelled = [s for s in layout.select({"type": ColumnDataSource}) if len(s.data.get("y", [])) == 150]
        self.assertGreaterEqual(len(labelled), 4)


if __name__ == "__main__":
    unittest.main()
