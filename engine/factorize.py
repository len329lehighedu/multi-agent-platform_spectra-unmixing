"""Non-negative matrix factorization, PCA, matching and the k sweep."""
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning

STEP_ITERATIONS = (10, 30, 100, 300, 500)
N_STARTS = 5
BASE_SEED = 0


def _normalise(w, h):
    """Scale each spectrum (row of h) to peak 1 and move the scale into w."""
    scale = h.max(axis=1)
    scale = np.where(scale > 0, scale, 1.0)
    return w * scale[np.newaxis, :], h / scale[:, np.newaxis]


def _order_by_peak(w, h):
    """Order components by the wavelength index of their spectral peak."""
    order = np.argsort(np.argmax(h, axis=1), kind="stable")
    return w[:, order], h[order]


def _fit(table, k, seed, max_iter=500):
    model = NMF(n_components=k, init="random", solver="cd", tol=1e-5,
                max_iter=max_iter, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        w = model.fit_transform(table)
    h = model.components_
    return w, h, float(model.reconstruction_err_)


def run_nmf(table, k, base_seed=BASE_SEED):
    """Run N_STARTS seeded NMF fits and keep the lowest error.

    Returns dict: W (amounts, time x k), H (spectra, k x wavelength, peak 1),
    error (relative Frobenius residual), runs (list of dicts with seed, error,
    within_1pct, H).
    """
    table = np.asarray(table, dtype=float)
    if not np.isfinite(table).all() or table.max() <= 0:
        raise ValueError("The table is empty or constant; nothing to factorize.")
    norm = np.linalg.norm(table)
    runs = []
    for i in range(N_STARTS):
        seed = base_seed * 100 + i
        w, h, err = _fit(table, k, seed)
        w, h = _normalise(w, h)
        runs.append({"seed": seed, "error": err / norm, "W": w, "H": h})
    best_err = min(r["error"] for r in runs)
    for r in runs:
        r["within_1pct"] = r["error"] <= 1.01 * best_err
    best = min(runs, key=lambda r: r["error"])
    w, h = _order_by_peak(best["W"], best["H"])
    summary = [{"seed": r["seed"], "error": r["error"], "within_1pct": r["within_1pct"],
                "H": _order_by_peak(r["W"], r["H"])[1]} for r in runs]
    return {"W": w, "H": h, "error": best["error"], "runs": summary}


def step_fits(table, k, seed=BASE_SEED, iterations=STEP_ITERATIONS):
    """Refit with growing max_iter from one fixed seed.

    Returns list of (iterations, relative residual, H) with ConvergenceWarning suppressed.
    """
    table = np.asarray(table, dtype=float)
    norm = np.linalg.norm(table)
    out = []
    for it in iterations:
        w, h, err = _fit(table, k, seed, max_iter=int(it))
        w, h = _normalise(w, h)
        _, h = _order_by_peak(w, h)
        out.append((int(it), err / norm, h))
    return out


def run_pca(table, k):
    """Mean-centred PCA; returns loadings (k x wavelength) and scores (time x k)."""
    table = np.asarray(table, dtype=float)
    model = PCA(n_components=k)
    scores = model.fit_transform(table)
    return {"loadings": model.components_, "scores": scores}


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def match_components(recovered, truth):
    """Match recovered rows to truth rows by Hungarian assignment on correlation.

    Returns dict: order (index into recovered for each truth row), corr (per
    substance correlation), rel_l2 (per substance relative L2 error, after
    scaling the recovered row to the truth), mean_one_minus_corr.
    """
    recovered = np.asarray(recovered, dtype=float)
    truth = np.asarray(truth, dtype=float)
    n = truth.shape[0]
    sim = np.array([[_corr(recovered[i], truth[j]) for i in range(recovered.shape[0])]
                     for j in range(n)])
    rows, cols = linear_sum_assignment(-sim)
    order = np.empty(n, dtype=int)
    order[rows] = cols
    corr = np.array([sim[j, order[j]] for j in range(n)])
    rel = []
    for j in range(n):
        r = recovered[order[j]]
        t = truth[j]
        denom = np.dot(r, r)
        scale = np.dot(r, t) / denom if denom > 0 else 0.0
        rel.append(float(np.linalg.norm(scale * r - t) / max(np.linalg.norm(t), 1e-12)))
    return {"order": order, "corr": corr, "rel_l2": np.array(rel),
            "mean_one_minus_corr": float(np.mean(1.0 - corr))}


def sweep_errors(table, k_max=6, base_seed=BASE_SEED):
    """Relative Frobenius residual of the best of N_STARTS fits for k=1..k_max."""
    table = np.asarray(table, dtype=float)
    if table.max() <= 0:
        raise ValueError("The table is empty or constant; nothing to factorize.")
    errors = []
    for k in range(1, k_max + 1):
        errors.append(run_nmf(table, k, base_seed=base_seed)["error"])
    return errors
