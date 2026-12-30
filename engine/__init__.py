"""Engine for the spectra unmixing module: simulation, NMF, PCA and checks."""
from engine.simulate import make_table, check_inputs
from engine.factorize import run_nmf, step_fits, run_pca, match_components, sweep_errors, STEP_ITERATIONS
from engine import checks


class Engine:
    """Groups the science functions used by the tabs."""

    make_table = staticmethod(make_table)
    check_inputs = staticmethod(check_inputs)
    run_nmf = staticmethod(run_nmf)
    step_fits = staticmethod(step_fits)
    run_pca = staticmethod(run_pca)
    match_components = staticmethod(match_components)
    sweep_errors = staticmethod(sweep_errors)
    checks = checks
    STEP_ITERATIONS = STEP_ITERATIONS


__all__ = ["Engine", "make_table", "check_inputs", "run_nmf", "step_fits", "run_pca", "match_components", "sweep_errors", "STEP_ITERATIONS", "checks"]
