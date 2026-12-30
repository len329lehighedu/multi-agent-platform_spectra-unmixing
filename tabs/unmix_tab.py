"""Unmix tab: guess the number of substances, run NMF, compare with truth."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div, NumberFormatter
from bokeh.plotting import figure

from module_theme import PALETTE, control_panel, tab_layout, draw_points, draw_model, status_div, ok, error

TAB = {"id": "unmix", "title": "Unmix", "order": 2}

LABELS = ("A", "B", "C")
TRUE_COLOURS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
# Labels for every component: the three substances, then extra components with their own names and colours.
ALL_LABELS = ["A", "B", "C", "D", "E", "F"]
COMPONENT_COLOURS = {l: PALETTE[i] for i, l in enumerate(ALL_LABELS)}


def unmix_tab_layout(engine, storage):
    """Return (layout, actions) for the Unmix tab."""
    guess = Select(title="Your guess: number of substances",
                   value="", options=[("", "choose"), ("1", "1"), ("2", "2"), ("3", "3"),
                                       ("4", "4"), ("5", "5"), ("6", "6")])
    k_slider = Slider(title="Components k (NMF)", start=1, end=6, value=3, step=1)
    steps = list(engine.STEP_ITERATIONS)
    shown = Slider(title="Update step shown (one fixed-seed fit)", start=0, end=len(steps) - 1,
                   value=steps.index(300) if 300 in steps else len(steps) - 1, step=1)
    run_btn = Button(label="Run NMF / new random starts", button_type="primary", disabled=True)
    status = status_div()
    stale_line = Div(text="")
    result_div = Div(text="")
    error_div = Div(text="")

    spec_src = {l: ColumnDataSource(dict(x=[], y=[])) for l in ALL_LABELS}
    amt_src = {l: ColumnDataSource(dict(x=[], y=[])) for l in ALL_LABELS}
    truth_spec_src = {l: ColumnDataSource(dict(x=[], y=[])) for l in LABELS}
    truth_amt_src = {l: ColumnDataSource(dict(x=[], y=[])) for l in LABELS}
    step_src = ColumnDataSource(dict(x=[], y=[]))
    step_marker_src = ColumnDataSource(dict(x=[], y=[]))
    # Recovered spectra at the chosen update step: drawn on the spectra plot next to the final result.
    step_spec_src = {l: ColumnDataSource(dict(x=[], y=[])) for l in ALL_LABELS}

    sp = figure(title="Recovered spectra (matched to A, B, C when k is 3 or more)", x_axis_label="wavelength (nm)",
                y_axis_label="normalised absorbance (peak 1)", height=300, sizing_mode="stretch_width")
    for l in ALL_LABELS:
        draw_model(sp, spec_src[l], "x", "y", f"recovered {l}", line_color=COMPONENT_COLOURS[l])
    # Dotted lines: the spectra the fit had at the shown update step, in the colour of their component (no legend entry).
    for l in ALL_LABELS:
        sp.line("x", "y", source=step_spec_src[l], line_color=COMPONENT_COLOURS[l], line_dash="dotted", line_width=1.5)
    for l in LABELS:
        sp.line("x", "y", source=truth_spec_src[l], line_color=TRUE_COLOURS[l], line_dash="dashed",
                legend_label=f"true {l}")

    am = figure(title="Recovered amounts over time", x_axis_label="time (s)",
                y_axis_label="relative amount", height=300, sizing_mode="stretch_width")
    for l in ALL_LABELS:
        draw_model(am, amt_src[l], "x", "y", f"recovered {l}", line_color=COMPONENT_COLOURS[l])
    for l in LABELS:
        am.line("x", "y", source=truth_amt_src[l], line_color=TRUE_COLOURS[l], line_dash="dashed",
                legend_label=f"true {l}")

    fit = figure(title="Fit by update step (fixed seed)", x_axis_label="update step",
                 y_axis_label="relative residual", y_axis_type="log", height=260,
                 sizing_mode="stretch_width")
    draw_points(fit, step_src, "x", "y", "relative residual")
    fit.scatter("x", "y", source=step_marker_src, size=14, marker="diamond", color="black",
                legend_label="current step")

    state = {}

    def _run_k():
        return int(k_slider.value)

    def _settings_now():
        return storage.get("settings")

    def refresh():
        stale = engine.checks.is_stale(state.get("settings"), _settings_now())
        stale_line.text = ("<p><b>Stale:</b> a Measure setting changed since the last run. "
                           "Press run to refresh.</p>") if (stale and state.get("settings")) else ""
        sim = storage.get("sim")
        if sim is not None:
            for j, l in enumerate(LABELS):
                truth_spec_src[l].data = dict(x=sim["wavelength"], y=sim["S_true"][j])
                truth_amt_src[l].data = dict(x=sim["time"], y=sim["C_true"][:, j])
        run_btn.disabled = guess.value == ""
        if guess.value == "":
            status.text = ok("Write your guess for the number of substances first (it is required before running).")
        # Opening the tab draws a default fixed-seed fit at k=3, so the step plot is never an empty box.
        if sim is not None and not state.get("steps"):
            state["steps"] = engine.step_fits(sim["table"], 3)
            update_steps()

    def run_nmf():
        if guess.value == "":
            status.text = error("Choose your guess for the number of substances first.")
            return
        sim = storage.get("sim")
        if sim is None:
            refresh()
            sim = storage.get("sim")
        try:
            k = _run_k()
            noise, k_ab, k_bc, width = storage["settings"]
            engine.check_inputs(noise, k_ab, k_bc, width, k, sim["table"].shape)
            res = engine.run_nmf(sim["table"], k)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        # Matching to the truth only makes sense with three substances; with other k nothing is matched.
        match = engine.match_components(res["H"], sim["S_true"]) if k >= 3 else None
        names = {}
        if match is not None:
            for j, l in enumerate(LABELS):
                names[match["order"][j]] = l
        used = set(names.values())
        spare = [l for l in ALL_LABELS if l not in used]
        for l in ALL_LABELS:
            spec_src[l].data = dict(x=[], y=[])
            amt_src[l].data = dict(x=[], y=[])
        labels = []
        for i in range(k):
            if i in names:
                l = names[i]
            else:
                l = spare.pop(0)  # each unmatched component gets its own label and colour
            labels.append(l)
            spec_src[l].data = dict(x=sim["wavelength"], y=res["H"][i])
            amt_src[l].data = dict(x=sim["time"], y=res["W"][:, i])
        state["labels"] = labels
        state["result"] = res
        state["settings"] = _settings_now()
        state["k"] = k
        sweep = engine.sweep_errors(sim["table"])
        chosen = engine.checks.chosen_k(sweep)
        state["chosen"] = chosen
        storage["unmix_result"] = res
        mismatch = "" if int(guess.value) == 3 else (" Your guess differs from the true count of 3.")
        result_div.text = (f"<p>Your guess: {guess.value}. True count: 3. "
                           f"NMF-chosen count (heuristic): {chosen}.{mismatch}</p>")
        # The per-substance error is shown for any k; it compares against the truth only when k is 3 or more.
        if match is not None:
            rows = [f"<li>{LABELS[j]}: correlation {match['corr'][j]:.3f}, "
                    f"relative L2 {match['rel_l2'][j]:.3f}, 1 minus correlation "
                    f"{1 - match['corr'][j]:.3f}</li>" for j in range(3)]
            error_div.text = "<p>Per substance (matched to the truth):</p><ul>" + "".join(rows) + "</ul>"
        else:
            error_div.text = ("<p>Fewer than 3 components: no substance is matched to the truth, "
                              "so there is no per-substance error. The overall relative residual is "
                              f"{res['error']:.4f}.</p>")
        step_list = engine.step_fits(sim["table"], k)
        state["steps"] = step_list
        update_steps()
        status.text = ok(f"NMF run with k={k}; error {res['error']:.4f}.")
        refresh()

    def update_steps():
        steps_list = state.get("steps")
        if not steps_list:
            return
        xs = list(range(len(steps_list)))
        ys = [r[1] for r in steps_list]
        step_src.data = dict(x=xs, y=ys)
        idx = min(int(shown.value), len(steps_list) - 1)
        step_marker_src.data = dict(x=[xs[idx]], y=[ys[idx]])
        draw_step_spectra(steps_list[idx][2])

    def draw_step_spectra(step_h):
        """Draw the spectra the fit had at the shown step, matched by shape to the final components."""
        if state.get("result") is None or storage.get("sim") is None:
            return
        wavelength = storage["sim"]["wavelength"]
        order = engine.match_components(step_h, state["result"]["H"])["order"]
        for j, l in enumerate(state["labels"]):
            step_spec_src[l].data = dict(x=wavelength, y=step_h[order[j]])

    def show_step():
        update_steps()

    guess.on_change("value", lambda attr, old, new: refresh())
    shown.on_change("value", lambda attr, old, new: show_step())
    k_slider.on_change("value", lambda attr, old, new: refresh())
    run_btn.on_click(run_nmf)

    # Measure calls this when a Measure setting changes, so the stale line follows the sliders.
    storage.setdefault("_unmix_refreshers_pending", []).append(refresh)

    refresh()
    panel = control_panel(
        ("Predict", [guess]),
        ("Run", [k_slider, shown, run_btn, status]),
        ("Result", [stale_line, result_div, error_div]),
    )
    main = column(sp, am, fit, sizing_mode="stretch_width")
    intro = ("Write your guess for the number of substances first, then choose k and run NMF. "
             "Each recovered component gets its own colour; with k of 3 or more, each is labelled "
             "with the true substance it matches and compared with the truth.")
    layout = tab_layout(panel, main, intro=intro)
    return layout, {"run_nmf": run_nmf, "refresh": refresh}
