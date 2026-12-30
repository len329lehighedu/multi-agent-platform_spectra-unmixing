"""PCA vs NMF tab: the same table and k with two methods."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Slider, Button
from bokeh.plotting import figure

from module_theme import PALETTE, control_panel, tab_layout, draw_model, status_div, ok, error

TAB = {"id": "pca", "title": "PCA vs NMF", "order": 4}


def pca_tab_layout(engine, storage):
    """Return (layout, actions) for the PCA vs NMF tab."""
    k_pca = Slider(title="Components k for both methods (this tab only)", start=1, end=6, value=3, step=1)
    run_btn = Button(label="Run both methods", button_type="primary")
    status = status_div()

    pca_src = [ColumnDataSource(dict(x=[], y=[])) for _ in range(6)]
    nmf_src = [ColumnDataSource(dict(x=[], y=[])) for _ in range(6)]
    zero_p = ColumnDataSource(dict(x=[], y=[]))
    zero_n = ColumnDataSource(dict(x=[], y=[]))

    pca_fig = figure(title="PCA loadings (can go negative)", x_axis_label="wavelength (nm)",
                     y_axis_label="loading value", height=300, sizing_mode="stretch_width")
    nmf_fig = figure(title="NMF spectra (never negative)", x_axis_label="wavelength (nm)",
                     y_axis_label="normalised absorbance (peak 1)", height=300, sizing_mode="stretch_width")
    for j in range(6):
        # One colour per component, so the curves of one plot can be told apart.
        draw_model(pca_fig, pca_src[j], "x", "y", f"PCA component {j + 1}", line_color=PALETTE[j])
        draw_model(nmf_fig, nmf_src[j], "x", "y", f"NMF spectrum {j + 1}", line_color=PALETTE[j])
    pca_fig.line("x", "y", source=zero_p, line_dash="dashed", color="grey")
    nmf_fig.line("x", "y", source=zero_n, line_dash="dashed", color="grey")

    def fill(k):
        """Draw both methods at k; shared by the button and by opening the tab."""
        sim = storage.get("sim")
        if sim is None:
            status.text = error("Measure table not ready. Open the Measure tab first.")
            return
        try:
            pca = engine.run_pca(sim["table"], k)
            nmf = engine.run_nmf(sim["table"], k)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        for j in range(6):
            pca_src[j].data = dict(x=[], y=[])
            nmf_src[j].data = dict(x=[], y=[])
        for j in range(k):
            pca_src[j].data = dict(x=sim["wavelength"], y=pca["loadings"][j])
            nmf_src[j].data = dict(x=sim["wavelength"], y=nmf["H"][j])
        zero_p.data = dict(x=[sim["wavelength"][0], sim["wavelength"][-1]], y=[0, 0])
        zero_n.data = dict(x=[sim["wavelength"][0], sim["wavelength"][-1]], y=[0, 0])
        status.text = ok(f"Both methods run at k={k}.")

    def run_both():
        fill(int(k_pca.value))

    def refresh():
        # Opening the tab draws the default result (k from the slider) so the plots are never empty.
        if storage.get("sim") is not None:
            fill(int(k_pca.value))

    run_btn.on_click(run_both)
    refresh()
    panel = control_panel(("Run", [k_pca, run_btn, status]))
    main = column(pca_fig, nmf_fig, sizing_mode="stretch_width")
    intro = "The same table, the same k, two methods. PCA gives curves with negative values; NMF cannot."
    layout = tab_layout(panel, main, intro=intro)
    return layout, {"run_pca": run_both, "refresh": refresh}
