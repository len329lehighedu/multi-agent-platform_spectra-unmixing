"""Check tab: residual structure and agreement between random starts."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Div, DataTable, TableColumn, NumberFormatter, Slider, ColorBar, LinearColorMapper
from bokeh.palettes import RdBu11
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, status_div, ok, error

TAB = {"id": "check", "title": "Check", "order": 5}


def check_tab_layout(engine, storage):
    """Return (layout, actions) for the Check tab."""
    # Each press of the button uses the next block of seeds, so the starts change from run to run.
    start_seed = Slider(title="Random start seed (base; each press moves on)", start=0, end=20, value=0, step=1)
    run_btn = Button(label="New random starts (k from Unmix)", button_type="primary")
    status = status_div()
    k_text = Div(text="")
    summary = Div(text="")
    seed_used = Div(text="")
    press = {"count": 0}

    res_src = ColumnDataSource(dict(image=[np.zeros((1, 1))], x=[0], y=[0], dw=[1], dh=[1]))
    heat = figure(title="Residual at Unmix k: measured minus reconstruction",
                  x_axis_label="wavelength (nm)", y_axis_label="time (s)", height=340,
                  sizing_mode="stretch_width")
    # Symmetric scale around zero: a residual of +x and -x get equal and opposite colours.
    mapper = LinearColorMapper(palette=RdBu11, low=-1, high=1)
    heat.image(image="image", x="x", y="y", dw="dw", dh="dh", source=res_src, color_mapper=mapper)
    heat.add_layout(ColorBar(color_mapper=mapper, title="measured minus reconstruction (a.u.)",
                             location=(0, 0)), "right")

    table_src = ColumnDataSource(dict(run=[], seed=[], error=[], agree=[]))
    # Shown once a run has filled it; the starts table is always present so the tab layout is stable.
    table = DataTable(source=table_src, width=600, height=200, visible=True, columns=[
        TableColumn(field="run", title="run"),
        TableColumn(field="seed", title="seed"),
        TableColumn(field="error", title="reconstruction error", formatter=NumberFormatter(format="0.000")),
        TableColumn(field="agree", title="same minimum as best"),
    ])

    def _k():
        res = storage.get("unmix_result")
        return int(res["H"].shape[0]) if res is not None else None

    def _draw(sim, res, seed):
        """Fill the residual heatmap and the starts table from one NMF result."""
        W, H = res["W"], res["H"]
        residual = sim["table"] - W @ H
        limit = float(np.max(np.abs(residual))) or 1.0
        mapper.low, mapper.high = -limit, limit
        res_src.data = dict(image=[residual], x=[sim["wavelength"][0]], y=[sim["time"][0]],
                            dw=[sim["wavelength"][-1] - sim["wavelength"][0]],
                            dh=[sim["time"][-1] - sim["time"][0]])
        s = engine.checks.residual_summary(residual)
        summary.text = (f"<p>Residual looks <b>{s['label']}</b> (structure score "
                        f"{s['structure_score']:.2f}, threshold 0.3; a heuristic).</p>")
        runs = res["runs"]
        table_src.data = dict(
            run=[str(i + 1) for i in range(len(runs))],
            seed=[r["seed"] for r in runs],
            error=[r["error"] for r in runs],
            agree=["yes" if r["within_1pct"] else "no" for r in runs],
        )
        if seed is not None:
            seed_used.text = f"<p>Starts used seed block {seed} to {seed + 4}.</p>"

    def refresh():
        k = _k()
        sim = storage.get("sim")
        if k is None or sim is None:
            k_text.text = "<p>No Unmix run yet: a default NMF run at k = 3 is shown.</p>"
            if sim is not None:
                res = engine.run_nmf(sim["table"], 3, base_seed=int(start_seed.value))
                _draw(sim, res, None)
        else:
            k_text.text = f"<p>Starts and residual use k = {k} from the Unmix tab.</p>"
            _draw(sim, storage["unmix_result"], None)

    def run_starts():
        sim = storage.get("sim")
        k = _k()
        if sim is None or k is None:
            status.text = error("Run NMF on the Unmix tab first.")
            return
        base = int(start_seed.value)
        seed = base + 100 * press["count"]
        press["count"] += 1
        try:
            res = engine.run_nmf(sim["table"], k, base_seed=seed)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        _draw(sim, res, seed)
        runs = res["runs"]
        all_agree = all(r["within_1pct"] for r in runs)
        msg = ("All starts reach the same minimum; components agree up to order."
               if all_agree else "Some starts reached a poorer local minimum with higher error.")
        status.text = ok(msg)

    run_btn.on_click(run_starts)
    refresh()
    panel = control_panel(("Starts", [start_seed, run_btn, status]), ("Info", [k_text, seed_used, summary]))
    layout = tab_layout(panel, column(heat, table, sizing_mode="stretch_width"),
                        intro="Trust a result by looking at what is left over, and by running NMF again from different random starts.")
    return layout, {"run_starts": run_starts, "refresh": refresh}
