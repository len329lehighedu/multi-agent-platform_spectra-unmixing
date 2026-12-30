"""UI test: the update-step slider redraws the recovered spectra at that step."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider

from engine import Engine
from tabs.measure_tab import measure_tab_layout
from tabs.unmix_tab import unmix_tab_layout


def _find(layout, model_type, title_prefix=None):
    items = list(layout.select({"type": model_type}))
    if title_prefix is not None:
        items = [i for i in items if i.title.startswith(title_prefix)]
    return items


class TestStepSpectra(unittest.TestCase):
    def test_step_slider_redraws_spectra(self):
        """AC9 (F9 step view): moving the update-step slider changes the spectra drawn for that step."""
        storage = {}
        measure_tab_layout(Engine(), storage)[1]["refresh"]()
        layout, actions = unmix_tab_layout(Engine(), storage)
        _find(layout, Select)[0].value = "3"
        actions["run_nmf"]()
        shown = [s for s in _find(layout, Slider) if s.title.startswith("Update step")][0]

        def step_curves():
            return [np.asarray(s.data["y"]) for s in layout.select({"type": ColumnDataSource})
                    if len(s.data.get("y", [])) == 150 and s.data.get("x") is not None]

        shown.value = 0
        early = step_curves()
        shown.value = len(Engine.STEP_ITERATIONS) - 1
        late = step_curves()
        self.assertTrue(early and late)
        self.assertEqual(len(early), len(late))
        # The step curves are among the drawn sources; the true and final curves stay fixed, so
        # some curve must differ between the two steps.
        changed = [not np.allclose(a, b) for a, b in zip(early, late)]
        self.assertTrue(any(changed))


if __name__ == "__main__":
    unittest.main()
