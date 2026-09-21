"""
Neuron Wiggle sign recovery (EC24), using KnownT + run().
"""
import numpy as np

from src.ec24_local import (
    EPS_LYR, EPS_ZERO, find_corner, input_wiggle_for_neuron,
    min_active_previous, oracle, snap_to_neuron, _as_1d,
)


N_WIGGLE = 200
SAMPLE_DIFF_ZERO = 1e-13
MAX_ATTEMPTS_FACTOR = 30
WIGGLE_T_MAX = 1e2
WIGGLE_T_EPS = 1e-8
# Binary search stops at the first L≠R crossing. Enlarge a bit: the estimated
# hyperplane is already offset from the true one, so t need not hug the kink.
WIGGLE_T_EXPAND = 4.0


def _vote_sign(n_left_smaller, n_exp):
    """EC24 signm4: more (L/R < 1) votes => negative sign."""
    if n_left_smaller == n_exp / 2:
        return 0.0
    return -2.0 * (n_left_smaller < n_exp / 2) + 1.0


def _summarize_norms(label, values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        print(f"[wiggle-stat] {label}: n=0")
        return
    print(
        f"[wiggle-stat] {label}: n={arr.size}  "
        f"min={arr.min():.6e}  max={arr.max():.6e}  "
        f"median={np.median(arr):.6e}  mean={arr.mean():.6e}"
    )


def _print_scale_stats(weight_col, crit_all, wig_all, crit_ok, wig_ok):
    w = np.asarray(weight_col, dtype=np.float64).reshape(-1)
    print(f"[wiggle-stat] unsigned-weight ||v|| = {np.linalg.norm(w):.6e}  (dim={w.size})")
    _summarize_norms("critical-point ||x|| ALL", crit_all)
    _summarize_norms("critical-point ||x|| VALID", crit_ok)
    _summarize_norms("input-wiggle ||dx|| ALL", wig_all)
    _summarize_norms("input-wiggle ||dx|| VALID", wig_ok)


def _lr_energy(x, v, t, fx):
    """sL = ||L(t)||, sR = ||R(t)|| with L=f(x)-f(x-tv), R=f(x+tv)-f(x)."""
    pts = np.stack([x - t * v, x + t * v], axis=0)
    out = oracle(pts)
    s_l = float(np.linalg.norm(fx - out[0]))
    s_r = float(np.linalg.norm(out[1] - fx))
    return s_l, s_r


def _lr_equal(s_l, s_r):
    return abs(s_l - s_r) < SAMPLE_DIFF_ZERO


def find_wiggle_norm(x, v, t_max=WIGGLE_T_MAX, eps=WIGGLE_T_EPS):
    """
    Binary-search a small t>0 with L(t)≠R(t) along unit direction v.

    t=0 has L=R; t=t_max is assumed (and checked) to have L≠R. After
    locating the first crossing (t_l, t_r) with |t_r-t_l|<eps, the vote
    uses t_m = min(t_r * WIGGLE_T_EXPAND, t_max) so the step sits a little
    past the kink rather than on it. None if even t_max still has L=R.
    """
    x = _as_1d(x)
    v = _as_1d(v)
    nrm = float(np.linalg.norm(v))
    if nrm < EPS_ZERO:
        return None
    v = v / nrm

    fx = oracle(x).reshape(-1)
    s_l_r, s_r_r = _lr_energy(x, v, t_max, fx)
    if _lr_equal(s_l_r, s_r_r):
        return None

    t_l = 0.0
    t_r = float(t_max)
    while t_r - t_l >= eps:
        t_mid = 0.5 * (t_l + t_r)
        s_l, s_r = _lr_energy(x, v, t_mid, fx)
        if _lr_equal(s_l, s_r):
            t_l = t_mid
        else:
            t_r = t_mid

    t_m = min(t_r * WIGGLE_T_EXPAND, t_max)
    s_l, s_r = _lr_energy(x, v, t_m, fx)
    if _lr_equal(s_l, s_r):
        t_m = t_r
        s_l, s_r = _lr_energy(x, v, t_m, fx)
        if _lr_equal(s_l, s_r):
            return None
    return t_m, s_l, s_r


def recover_one_sign(known_T, A_hat, B_hat, neuron_id, cluster_points=None,
                     n_exp=N_WIGGLE, eps_lyr=EPS_LYR):
    """
    Recover +/- 1 for neuron `neuron_id` by wiggle voting.

    cluster_points: Phase-A critical points already known to belong to this
    neuron; find_corner is used to top up.
    """
    A_hat = np.asarray(A_hat, dtype=np.float64)
    B_hat = np.asarray(B_hat, dtype=np.float64).reshape(-1)
    pool = []
    if cluster_points:
        pool.extend(_as_1d(p) for p in cluster_points)

    sample_l = []
    sample_r = []
    pool_i = 0
    attempts = 0
    max_attempts = max(n_exp * MAX_ATTEMPTS_FACTOR, 50)
    n_skip_snap = n_skip_wiggle = n_skip_t = 0
    crit_all, wig_all, crit_ok, wig_ok = [], [], [], []

    while len(sample_l) < n_exp and attempts < max_attempts:
        attempts += 1
        if pool_i < len(pool):
            xi = pool[pool_i]
            pool_i += 1
        else:
            xi = find_corner(known_T, A_hat, B_hat, neuron_id, target_value=0.0)
            if xi is None:
                continue
            xi = _as_1d(xi)

        xi = snap_to_neuron(known_T, A_hat, B_hat, xi, neuron_id, target_value=0.0)
        if xi is None:
            n_skip_snap += 1
            continue

        rank_cap = min_active_previous(known_T, xi)
        wiggle = input_wiggle_for_neuron(
            known_T, A_hat, xi, neuron_id, eps_lyr=eps_lyr, rank_cap=rank_cap)
        if wiggle is None or np.linalg.norm(wiggle) < EPS_ZERO:
            n_skip_wiggle += 1
            continue

        nrm_x = float(np.linalg.norm(xi))
        crit_all.append(nrm_x)

        found = find_wiggle_norm(xi, wiggle)
        if found is None:
            n_skip_t += 1
            continue
        t_m, s_l, s_r = found
        wig_all.append(t_m)

        sample_l.append(s_l)
        sample_r.append(s_r)
        crit_ok.append(nrm_x)
        wig_ok.append(t_m)

    n = len(sample_l)
    # _print_scale_stats(A_hat[:, neuron_id], crit_all, wig_all, crit_ok, wig_ok)
    if n < 10:
        raise ValueError(f"[wiggle] neuron {neuron_id}: insufficient samples; "
              f"(attempts={attempts} snap={n_skip_snap} wiggle={n_skip_wiggle} "
              f"t={n_skip_t})")
    sample_l = np.array(sample_l)
    sample_r = np.array(sample_r)
    n_left_smaller = int(np.sum((sample_l / sample_r) < 1.0))
    sign = _vote_sign(n_left_smaller, n)
    if sign == 0.0:
        sign = 1.0
    n_neg = n - n_left_smaller
    n_pos = n_left_smaller
    warn = "" if n >= n_exp else (
        f"  WARNING: only {n}/{n_exp} valid votes "
        f"(attempts={attempts} snap={n_skip_snap} wiggle={n_skip_wiggle} "
        f"t={n_skip_t})"
    )
    print(f"[wiggle] neuron {neuron_id}: n={n}  L<R:{n_left_smaller}  "
          f"L>R:{n - n_left_smaller}  sign={int(sign)}{warn}")
    return float(sign), n_neg, n_pos


def recover_layer_signs(known_T, A_hat, B_hat, cluster_points_by_neuron,
                        start_j=0, n_exp=N_WIGGLE):
    """Recover signs for columns start_j .. d'-1. Returns a list of +/-1."""
    d_prime = A_hat.shape[1]
    signs = []
    for j in range(start_j, d_prime):
        pts = cluster_points_by_neuron[j] if j < len(cluster_points_by_neuron) else []
        s, _, _ = recover_one_sign(
            known_T, A_hat, B_hat, j, cluster_points=pts, n_exp=n_exp)
        signs.append(s)
    return signs
