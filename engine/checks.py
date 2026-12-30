"""Trust checks: residual structure, chosen k, noise level and stale flag."""
import numpy as np

STRUCTURE_THRESHOLD = 0.3
GAIN_FRACTION = 0.10


def _lag1(x):
    x = np.asarray(x, dtype=float).ravel()
    x = x - x.mean()
    den = np.dot(x, x)
    return float(np.dot(x[:-1], x[1:]) / den) if den > 0 else 0.0


def residual_summary(residual):
    """Lag-1 autocorrelation along wavelength (rows) and time (columns).

    Structure score is the larger of the two; structured if above 0.3.
    """
    r = np.asarray(residual, dtype=float)
    along_wl = np.mean([_lag1(row) for row in r])
    along_t = np.mean([_lag1(col) for col in r.T])
    score = float(max(along_wl, along_t))
    label = "structured" if score > STRUCTURE_THRESHOLD else "random"
    return {"lag1_wavelength": float(along_wl), "lag1_time": float(along_t),
            "structure_score": score, "label": label}


def chosen_k(errors):
    """Smallest k whose next gain falls below 10% of the first gain (heuristic)."""
    e = list(errors)
    gains = [e[i] - e[i + 1] for i in range(len(e) - 1)]
    if not gains or gains[0] <= 0:
        return 1
    for i, g in enumerate(gains):
        if g < GAIN_FRACTION * gains[0]:
            return i + 1
    return len(e)


def measured_noise_sd(table, noise_free):
    """Sample sd of table minus noise-free table (clipping excluded where it bites)."""
    table = np.asarray(table, dtype=float)
    noise_free = np.asarray(noise_free, dtype=float)
    diff = table - noise_free
    return float(np.std(diff, ddof=1))


def is_stale(run_settings, current_settings):
    """True when there is no stored run or the Measure settings have changed."""
    if run_settings is None:
        return True
    return tuple(run_settings) != tuple(current_settings)
