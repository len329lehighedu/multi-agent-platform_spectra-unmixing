"""Smoke test: the app builds and the tab titles appear."""
import unittest

from Spectra_Unmixing import build_app


class TestSmoke(unittest.TestCase):
    def test_t_s01_app_builds(self):
        """T-S01 (AC7): build_app returns a layout that mentions the tab titles."""
        app = build_app()
        self.assertIsNotNone(app)
        # repr() of a Bokeh model does not hold tab titles; read the panels instead.
        titles = [panel.title for panel in app.tabs]
        for title in ("Measure", "Unmix", "PCA vs NMF"):
            self.assertIn(title, titles)


if __name__ == "__main__":
    unittest.main()
