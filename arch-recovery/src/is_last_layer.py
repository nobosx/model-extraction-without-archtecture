"""
Detect whether the current recovered layer is the last hidden layer.

Uses stability of the output coefficient vector c estimated at critical
points of a Phase-A cluster. Similarity is
median_{i<j} ||c_i - c_j||_2 / mean_k ||c_k||_2, which tolerates a few
off-neuron points and works for scalar (d_out=1) output.
"""
import numpy as np

from src.ec24_local import (
    EPS_C, EPS_IN, LINEARITY_TOL, find_corner,
    _as_1d, local_preact_jacobian, oracle,
)


TAU_IS_LAST = 1e-5
N_IS_LAST = 10
MEAN_NORM_FLOOR = 1e-6
Y_FLOOR = 1e-14
# Input-space half-step around a Phase-A critical point (already on the true
# ReLU). Recovered-preact eps is too small once ||J A_hat|| is large.
C_EPS_SCALES = (1.0, 10.0, 100.0, 1000.0)


def estimate_c_at_point(known_T, A_hat, x, neuron_id=0, eps=EPS_C, B_hat=None):
    """Estimate c at one critical point.

    Cluster points already lie on the true ReLU. Do not snap onto the
    recovered plane (signature error makes z_hat O(1) there, and the snap
    walks off the true kink). Probe symmetrically x±Δ in input space so the
    kink is between the two sides; recovered-preact eps gives ||Δ||~1e-12
    when ||J A_hat|| is large, which never crosses. Prefix Jacobian must
    stay constant on [x-Δ, x+Δ]. Reject only if the output second difference
    itself is near zero (missed kink); ||c|| can be tiny when ||J A_hat|| is
    huge because c = y / Δẑ.
    """
    x0 = _as_1d(x)
    M = local_preact_jacobian(known_T, A_hat, x0)
    col = M[:, neuron_id].copy()
    col_n = float(np.linalg.norm(col))
    if col_n < 1e-30:
        return None
    v = col / col_n
    for scale in C_EPS_SCALES:
        step = scale * EPS_IN
        delta = step * v
        xl, xr = x0 - delta, x0 + delta
        Ml = local_preact_jacobian(known_T, A_hat, xl)
        Mr = local_preact_jacobian(known_T, A_hat, xr)
        jac_diff = float(np.max(np.abs(Ml - Mr)))
        prefix_tol = max(LINEARITY_TOL, 1e-8 * float(np.max(np.abs(Ml)) if Ml.size else 0.0))
        if jac_diff > prefix_tol:
            continue

        y = (oracle(xr) - 2.0 * oracle(x0) + oracle(xl)).reshape(-1)
        dz_hat = abs(float(np.dot(col, delta)))
        if dz_hat < 1e-30:
            continue
        c = y / dz_hat
        if not np.all(np.isfinite(c)):
            continue
        if float(np.linalg.norm(y)) < Y_FLOOR:
            continue
        return c
    return None


def collect_output_coeffs(known_T, A_hat, B_hat, neuron_id, points,
                          n_crit=N_IS_LAST, eps=EPS_C, top_up=True):
    """Collect up to n_crit coefficient vectors, optionally topping up with find_corner."""
    coeffs = []
    A_hat = np.asarray(A_hat, dtype=np.float64)
    if A_hat.ndim == 1:
        A_hat = A_hat.reshape(-1, 1)
        neuron_id = 0
    B_hat = np.asarray(B_hat, dtype=np.float64).reshape(-1)

    for p in points:
        if len(coeffs) >= n_crit:
            break
        c = estimate_c_at_point(known_T, A_hat, p, neuron_id=neuron_id, eps=eps,
                                B_hat=B_hat)
        if c is not None:
            coeffs.append(c)

    attempts = 0
    max_attempts = max(30, n_crit * 15) if top_up else 0
    while top_up and len(coeffs) < n_crit and attempts < max_attempts:
        attempts += 1
        x = find_corner(known_T, A_hat, B_hat, neuron_id,
                        target_value=0.0)
        if x is None:
            continue
        c = estimate_c_at_point(known_T, A_hat, x, neuron_id=neuron_id, eps=eps,
                                B_hat=B_hat)
        if c is not None:
            coeffs.append(c)
    return coeffs


def pairwise_l2(coeffs):
    coeffs = np.asarray(coeffs, dtype=np.float64)
    dists = []
    n = coeffs.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(np.linalg.norm(coeffs[i] - coeffs[j]))
    return np.asarray(dists, dtype=np.float64)


def relative_c_distance(coeffs):
    """Relative stability: median pairwise ||c_i-c_j|| / mean ||c||.

    Median (instead of max) tolerates a few off-neuron points in a Phase-A
    cluster. Works for both vector and scalar (d_out=1) coefficients.
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    dists = pairwise_l2(coeffs)
    dmed = float(np.median(dists)) if dists.size else 0.0
    dmax = float(np.max(dists)) if dists.size else 0.0
    mean_norm = float(np.mean(np.linalg.norm(coeffs, axis=1)))
    relative = dmed / mean_norm if mean_norm > 0 else np.inf
    return relative, dmed, dmax, mean_norm


def is_last_hidden_layer(known_T, A_col, B_col, points,
                         n_crit=N_IS_LAST, threshold=TAU_IS_LAST, eps=EPS_C):
    """
    Decide from c-stability at critical points of one neuron.

    A_col: (d_in,) or (d_in, 1). B_col: scalar or shape (1,).
    Returns (is_last, relative, dmed, mean_norm, coeffs) or
            (None, ...) if not enough coefficients.
    """
    A_hat = np.asarray(A_col, dtype=np.float64)
    if A_hat.ndim == 1:
        A_hat = A_hat.reshape(-1, 1)
    B_hat = np.atleast_1d(np.asarray(B_col, dtype=np.float64))
    n_use = max(int(n_crit), len(points))
    coeffs = collect_output_coeffs(
        known_T, A_hat, B_hat, 0, points, n_crit=n_use, eps=eps, top_up=False)
    if len(coeffs) < 2:
        print(f"[is_last] only {len(coeffs)} coefficient vectors; cannot decide")
        return None, np.inf, 0.0, 0.0, coeffs
    relative, dmed, dmax, mean_norm = relative_c_distance(coeffs)
    print(f"[is_last] n={len(coeffs)}  med||c_i-c_j||={dmed:.3e}  "
          f"max={dmax:.3e}  mean||c||={mean_norm:.3e}  "
          f"relative={relative:.3e}  threshold={threshold}")
    if mean_norm < MEAN_NORM_FLOOR:
        print("[is_last] mean ||c|| near 0; neuron almost silent, do not trust")
        return None, relative, dmed, mean_norm, coeffs
    return relative <= threshold, relative, dmed, mean_norm, coeffs
