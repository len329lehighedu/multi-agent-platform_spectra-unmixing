"""Too few or many tab: compare k=2 and k=4 with the fit-error curve."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Select, Button, Div
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error

TAB = {"id": "components", "title": "Too few or many", "order": 3}

KS = [str(k) for k in range(1, 7)]


def components_tab_layout(engine, storage):
    """Return (layout, actions) for the Too few or many tab."""
    k_low = Select(title="Left panel: k", value="2", options=KS)
    k_high = Select(title="Right panel: k", value="4", options=KS)
    run_btn = Button(label="Run comparison", button_type="primary")
    status = status_div()
    note = Div(text="")

    lsrc = [ColumnDataSource(dict(x=[], y=[])) for _ in range(6)]
    rsrc = [ColumnDataSource(dict(x=[], y=[])) for _ in range(6)]
    truth_l = [ColumnDataSource(dict(x=[], y=[])) for _ in range(3)]
    truth_r = [ColumnDataSource(dict(x=[], y=[])) for _ in range(3)]
    err_src = ColumnDataSource(dict(x=[], y=[]))

    left = figure(title="Too few: left panel", x_axis_label="wavelength (nm)",
                  y_axis_label="normalised absorbance (peak 1)", height=300, sizing_mode="stretch_width")
    right = figure(title="Too many: right panel", x_axis_label="wavelength (nm)",
                   y_axis_label="normalised absorbance (peak 1)", height=300, sizing_mode="stretch_width")
    fig_err = figure(title="Fit error against number of components", x_axis_label="number of components k",
                     y_axis_label="relative residual", y_axis_type="log", height=260,
                     sizing_mode="stretch_width")
    for j in range(3):
        left.line("x", "y", source=truth_l[j], line_dash="dashed", color="grey")
        right.line("x", "y", source=truth_r[j], line_dash="dashed", color="grey")
    for j in range(6):
        left.line("x", "y", source=lsrc[j], line_width=2)
        right.line("x", "y", source=rsrc[j], line_width=2)
    draw_points(fig_err, err_src, "x", "y", "relative residual")
    draw_model(fig_err, err_src, "x", "y", "relative residual")

    def _fill(fig_sources, sim, res):
        for src in fig_sources:
            src.data = dict(x=[], y=[])
        for i, row in enumerate(res["H"]):
            fig_sources[i].data = dict(x=sim["wavelength"], y=row)

    def refresh():
        sim = storage.get("sim")
        if sim is None:
            return
        for j in range(3):
            truth_l[j].data = dict(x=sim["wavelength"], y=sim["S_true"][j])
            truth_r[j].data = dict(x=sim["wavelength"], y=sim["S_true"][j])

    def run_compare():
        sim = storage.get("sim")
        if sim is None:
            status.text = error("Measure table not ready. Open the Measure tab first.")
            return
        try:
            res_l = engine.run_nmf(sim["table"], int(k_low.value))
            res_r = engine.run_nmf(sim["table"], int(k_high.value))
            sweep = engine.sweep_errors(sim["table"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        _fill(lsrc, sim, res_l)
        _fill(rsrc, sim, res_r)
        err_src.data = dict(x=list(range(1, 7)), y=sweep)
        chosen = engine.checks.chosen_k(sweep)
        note.text = (f"<p>The NMF-chosen count (heuristic, 10% gain rule) is {chosen}. "
                     f"The true count is 3.</p>")
        status.text = ok("Comparison updated.")

    run_btn.on_click(run_compare)
    refresh()
    panel = control_panel(("Compare", [k_low, k_high, run_btn, status]), ("Result", [note]))
    main = column(left, right, fig_err, sizing_mode="stretch_width")
    intro = ("Compare the same table with too few and too many components. "
             "Too few merges substances; too many splits one or fits noise.")
    layout = tab_layout(panel, main, intro=intro)
    return layout, {"run_compare": run_compare, "refresh": refresh}
