"""Measure tab: the raw flask table over time and wavelength."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Slider, Div, ColorBar, LinearColorMapper
from bokeh.palettes import Viridis256
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error

TAB = {"id": "measure", "title": "Measure", "order": 1}


def measure_tab_layout(engine, storage):
    """Return (layout, actions) for the Measure tab."""
    noise = Slider(title="Noise level (fraction of peak absorbance)", start=0.0, end=0.1, value=0.01, step=0.001)
    k_ab = Slider(title="Rate A to B (per second)", start=0.005, end=0.5, value=0.06, step=0.005)
    k_bc = Slider(title="Rate B to C (per second)", start=0.005, end=0.5, value=0.03, step=0.005)
    width = Slider(title="Band width (nm)", start=15, end=60, value=30, step=1)
    status = status_div()
    readout = Div(text="")

    heat_src = ColumnDataSource(dict(image=[np.zeros((1, 1))], x=[0], y=[0], dw=[1], dh=[1]))
    slice_src = ColumnDataSource(dict(x=[], y=[]))
    clean_src = ColumnDataSource(dict(x=[], y=[]))

    heat = figure(title="Absorbance of the whole flask", x_axis_label="wavelength (nm)",
                  y_axis_label="time (s)", height=360, sizing_mode="stretch_width")
    mapper = LinearColorMapper(palette=Viridis256, low=0, high=1)
    heat.image(image="image", x="x", y="y", dw="dw", dh="dh", source=heat_src, color_mapper=mapper)
    heat.add_layout(ColorBar(color_mapper=mapper, title="absorbance (a.u.)", location=(0, 0)), "right")
    heat.xaxis.axis_label = "wavelength (nm)"

    sl = figure(title="One measured spectrum (time point 40 s)", x_axis_label="wavelength (nm)",
                y_axis_label="absorbance (a.u.)", height=300, sizing_mode="stretch_width")
    pts = draw_points(sl, slice_src, "x", "y", "measured spectrum")
    line = draw_model(sl, clean_src, "x", "y", "noise-free spectrum")

    def refresh():
        try:
            data = engine.make_table(noise.value, k_ab.value, k_bc.value, width.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        t, wl, table = data["time"], data["wavelength"], data["table"]
        heat_src.data = dict(image=[table], x=[wl[0]], y=[t[0]],
                             dw=[wl[-1] - wl[0]], dh=[t[-1] - t[0]])
        mapper.low, mapper.high = float(np.min(table)), float(np.max(table))
        idx = int(np.argmin(np.abs(t - 40.0)))
        slice_src.data = dict(x=wl, y=table[idx])
        clean_src.data = dict(x=wl, y=data["noise_free"][idx])
        measured = engine.checks.measured_noise_sd(table, data["noise_free"])
        readout.text = f"<p>Measured noise sd: {measured:.4f} (chosen {noise.value:.4f})</p>"
        storage["settings"] = (noise.value, k_ab.value, k_bc.value, width.value)
        storage["sim"] = data
        status.text = ok("Measurement updated. NMF is not re-run by these sliders.")
        # Read at call time: Unmix is built after Measure, so its refresh is registered later.
        for unmix_refresh in storage.get("_unmix_refreshers_pending", []):
            unmix_refresh()

    for s in (noise, k_ab, k_bc, width):
        s.on_change("value", lambda attr, old, new: refresh())

    refresh()
    panel = control_panel(
        ("Data", [noise]),
        ("Reaction", [k_ab, k_bc, width]),
        ("Check", [readout, status]),
    )
    main = column(heat, sl, sizing_mode="stretch_width")
    intro = "The instrument records the whole flask every few seconds. Each row is one time, each column one wavelength. What you see is a sum of three hidden shapes, not three separate curves."
    layout = tab_layout(panel, main, intro=intro)
    return layout, {"refresh": refresh}
