"""Entry point: build the Spectra Unmixing app with its tabs."""
from bokeh.io import curdoc

from engine import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the Bokeh layout with every tab found in tabs/."""
    return build_tabs(Engine(), {})


if __name__ == "__main__" or __name__.startswith("bokeh_app_"):
    curdoc().theme = THEME
    curdoc().add_root(build_app())
