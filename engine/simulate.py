"""Simulated time-resolved absorbance of the first-order chain A -> B -> C.

The table is D = C_true @ S_true.T plus noise, clipped at 0. Concentrations
use the closed form of the chain; spectra are Gaussian bands.
"""
import numpy as np

WAVELENGTHS = np.linspace(400.0, 700.0, 150)
TIMES = np.linspace(0.0, 120.0, 80)
CENTRES = (440.0, 540.0, 640.0)
SEED_DEFAULT = 0

def concentrations(k_ab, k_bc, times=TIMES):
    """Return the (len(times), 3) relative amounts of A, B and C.

    A = exp(-k1 t); B = k1/(k2-k1)(exp(-k1 t)-exp(-k2 t)); C = 1-A-B.
    When the rates are equal, B uses the limit k t exp(-k t).
    """
    t = np.asarray(times, dtype=float)
    a = np.exp(-k_ab * t)
    if abs(k_bc - k_ab) < 1e-12:
        b = k_ab * t * np.exp(-k_ab * t)
    else:
        b = k_ab / (k_bc - k_ab) * (np.exp(-k_ab * t) - np.exp(-k_bc * t))
    c = 1.0 - a - b
    return np.column_stack([a, b, c])


def spectra(band_width_nm, wavelengths=WAVELENGTHS):
    """Return the (3, len(wavelengths)) Gaussian spectra with peak 1."""
    w = np.asarray(wavelengths, dtype=float)
    return np.vstack([np.exp(-((w - c) ** 2) / (2.0 * band_width_nm ** 2)) for c in CENTRES])


def check_inputs(noise_sd, k_ab, k_bc, band_width_nm, n_components=None, shape=None):
    """Raise ValueError with a readable message for invalid settings."""
    if noise_sd is None or not np.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("Noise level must be a number of zero or more.")
    if k_ab is None or not np.isfinite(k_ab) or k_ab <= 0:
        raise ValueError("Rate A to B must be greater than zero.")
    if k_bc is None or not np.isfinite(k_bc) or k_bc <= 0:
        raise ValueError("Rate B to C must be greater than zero.")
    if band_width_nm is None or not (15.0 <= band_width_nm <= 60.0):
        raise ValueError("Band width must be between 15 and 60 nm.")
    if n_components is not None:
        if shape is None:
            shape = (len(TIMES), len(WAVELENGTHS))
        limit = min(shape)
        if not (1 <= int(n_components) <= limit):
            raise ValueError(f"Components k must be between 1 and {limit}.")


def make_table(noise_sd=0.01, k_ab=0.06, k_bc=0.03, band_width_nm=30.0, seed=SEED_DEFAULT):
    """Return a dict with time, wavelength, table, noise_free, C_true and S_true.

    No module-level cache: one build takes well under a millisecond, and each
    caller (the tab's storage) owns its own copy.
    """
    check_inputs(noise_sd, k_ab, k_bc, band_width_nm)
    c_true = concentrations(k_ab, k_bc)
    s_true = spectra(band_width_nm)
    noise_free = c_true @ s_true
    rng = np.random.default_rng(seed)
    noisy = noise_free + noise_sd * rng.standard_normal(noise_free.shape)
    table = np.clip(noisy, 0.0, None)
    result = {
        "time": TIMES.copy(),
        "wavelength": WAVELENGTHS.copy(),
        "table": table,
        "noise_free": noise_free,
        "C_true": c_true,
        "S_true": s_true,
    }
    return result
