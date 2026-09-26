"""
Last-hidden-layer width + sign recovery.

Width (linear relation test, paper Sec. 7.2, data/attack_rationale_secondToLast.tex):
once c-stability has identified the current layer as the last hidden layer
(k = n), the network output is an affine function of the 2d' candidate
outputs of the guessed neurons:

    f(X) = A [y_{1,+}, y_{1,-}, ..., y_{d',+}, y_{d',-}]^T + b,
    y_{i,+-} = max(+-(A~_i Z^{n-1}(X) + b~_i), 0)

Fit (A, b) by least squares on random inputs. The residual collapses iff
d' >= d_n, so the first collapsing guess is d_n. The fit may be
rank-deficient when d_n > d_{n-1} (the design's column space is capped at
d_{n-1}+1+d' dimensions): rank deficiency only removes coefficient
identifiability, never enlarges the column space, so it cannot fake a
residual collapse — the width decision uses the residual alone.

Signs: EC24 Last Hidden Layer sign recovery, run once at the confirmed
width. Step 1: estimate each candidate neuron's output coefficient c_k by
second differences at its critical points. Step 2: least squares for the
signs s_k in {0,1} and the output bias. See EC24 Sec. 4.3.
"""
import os

import numpy as np

from src.ec24_local import EPS_C, current_preact, oracle
from src.global_vars import DIM
from src.is_last_layer import collect_output_coeffs


# Residual threshold for "the system has a solution" (width test). Must sit
# between the residual at d'=d_n (parameter-error floor of the unrefined
# candidates, measured 4.6e-14 .. 4.6e-11 on the test networks) and at
# d'=d_n-1 (the weakest neuron's output contribution, measured 2.9e-5
# (344_10-10-10-1) and 8.9e-4 (1_10-10-10-10)); 1e-4 is too loose for
# networks with a weak neuron. Override via the LHL_TAU_RES environment
# variable.
TAU_LHL_RES = float(os.environ.get("LHL_TAU_RES", 1e-5))
# Absolute threshold on the fitted A coefficients: below it a coefficient
# counts as "~0" (coefficient-pattern reporting; informational only).
TAU_LHL_COEF = float(os.environ.get("LHL_TAU_COEF", 1e-3))
# Sign-solve thresholds (EC24 Last Hidden Layer, restored 2026-09-15):
# residual gate and the near-0/1 tolerance for the relaxed sign variables.
TAU_LHL_SIGN_RES = 1e-4
TOL_SIGN_01 = 0.3


def linear_relation_width_test(known_T, A_hat, B_hat, output_dim,
                               n_samples=None, tau_res=TAU_LHL_RES,
                               tau_coef=TAU_LHL_COEF):
    """
    Width test: fit f(X) = A [y_{i,+}, y_{i,-}]_{i=1..d'} + b by least
    squares; ok iff residual < tau_res. Rank deficiency is reported
    (informationally, for callers that still gate on it) but does NOT enter
    ok: the residual depends only on the column space, so rank deficiency
    cannot fake a collapse.

    Returns dict with keys:
        ok, residual, rank, rank_deficient, plus, minus (per-neuron
        coefficient norms), status (per neuron: "one-zero" / "both-zero" /
        "both-nonzero"), signs (+1/-1 for one-zero pairs, 0 otherwise),
        A (dout x 2d'), b_out (dout,)

    NOTE: the coefficient pattern (plus/minus/status/signs) is informational
    only. Under rank deficiency (d_n > d_{n-1}) the least-squares solution
    is non-unique and the pattern is unreliable — signs must come from
    last_hidden_layer_solve instead.
    """
    A_hat = np.asarray(A_hat, dtype=np.float64)
    B_hat = np.asarray(B_hat, dtype=np.float64).reshape(-1)
    d_prime = A_hat.shape[1]

    # Normalize each candidate neuron to a unit-norm normal (positive
    # rescaling only): improves conditioning of the fit.
    scales = np.linalg.norm(A_hat, axis=0)
    scales = np.where(scales > 0, scales, 1.0)
    A_hat = A_hat / scales
    B_hat = B_hat / scales

    n_unknown = 2 * d_prime + 1
    if n_samples is None:
        n_samples = max(4 * n_unknown, 64)

    X = np.random.uniform(-1.0, 1.0, size=(n_samples, DIM))
    Y = oracle(X)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    E = np.asarray(known_T.forward(X, with_relu=True),
                   dtype=np.float64) @ A_hat + B_hat
    F = np.empty((n_samples, n_unknown), dtype=np.float64)
    F[:, 0:2 * d_prime:2] = np.maximum(E, 0.0)
    F[:, 1:2 * d_prime:2] = np.maximum(-E, 0.0)
    F[:, -1] = 1.0
    coef, _, rank, _ = np.linalg.lstsq(F, Y, rcond=None)
    rank_deficient = rank < min(n_unknown, n_samples)
    res = float(np.mean((F @ coef - Y) ** 2))
    ok = res < tau_res

    A_mat = np.asarray(coef[:2 * d_prime], dtype=np.float64).T  # (dout, 2d')
    b_out = np.asarray(coef[2 * d_prime], dtype=np.float64).reshape(-1)
    plus = np.linalg.norm(A_mat[:, 0::2], axis=0)
    minus = np.linalg.norm(A_mat[:, 1::2], axis=0)

    status = []
    signs = np.zeros(d_prime, dtype=np.float64)
    for j in range(d_prime):
        zp = plus[j] < tau_coef
        zm = minus[j] < tau_coef
        if zp and zm:
            status.append("both-zero")
        elif not zp and not zm:
            status.append("both-nonzero")
        else:
            status.append("one-zero")
            signs[j] = 1.0 if plus[j] >= minus[j] else -1.0

    print(f"[lhl-width] d'={d_prime}  res={res:.3e}  rank={rank}/{n_unknown}"
          f"  ok={ok}")
    if res < tau_res and not rank_deficient:
        print(f"[lhl-width] d'={d_prime} coefficient pattern "
              f"(tau_coef={tau_coef:.0e}):")
        for j in range(d_prime):
            extra = ""
            if status[j] == "one-zero":
                extra = f" sign={int(signs[j]):+d}"
            print(f"[lhl-width]   neuron {j}: |A_+|={plus[j]:.3e} "
                  f"|A_-|={minus[j]:.3e}  {status[j]}{extra}")

    return {
        "ok": bool(ok),
        "residual": res,
        "rank": int(rank),
        "rank_deficient": bool(rank_deficient),
        "plus": plus,
        "minus": minus,
        "status": status,
        "signs": signs,
        "A": A_mat,
        "b_out": b_out,
    }


def interpret_width_pattern(result, d_prime, layer_i=None):
    """
    Turn a feasible (residual-collapsed, full-rank) linear relation fit into
    a width decision. Returns (width, drop_idx, signs): drop_idx is None when
    all d' neurons are real (width = d'), else the index of the single pseudo
    neuron to remove (width = d'-1). Any other pattern violates the expected
    behavior of the linear relation criterion and raises RuntimeError.

    Only used by callers that still gate on rank deficiency; the residual-
    width callers recover signs via last_hidden_layer_solve instead.
    """
    tag = f"layer {layer_i}, " if layer_i is not None else ""
    status = result["status"]
    signs = np.asarray(result["signs"], dtype=np.float64)
    both_nonzero = [j for j, s in enumerate(status) if s == "both-nonzero"]
    if both_nonzero:
        raise RuntimeError(
            f"LHL linear-relation anomaly at {tag}d'={d_prime}: neuron(s) "
            f"{both_nonzero} have BOTH candidate-output coefficients "
            f"non-negligible (expected exactly one ~0 coefficient per "
            f"pair); aborting attack")
    both_zero = [j for j, s in enumerate(status) if s == "both-zero"]
    if not both_zero:
        return d_prime, None, signs
    if len(both_zero) == 1 and d_prime >= 2:
        p = both_zero[0]
        keep = [j for j in range(d_prime) if j != p]
        return d_prime - 1, p, signs[keep]
    raise RuntimeError(
        f"LHL linear-relation anomaly at {tag}d'={d_prime}: {len(both_zero)}"
        f" pseudo neurons (both coefficients ~0) in one fit; at most one "
        f"is possible (d' <= d_n+1 cap), aborting attack")


def estimate_c_k(known_T, A_hat, B_hat, neuron_id, cluster_points, eps=EPS_C):
    """Average a few c estimates for one neuron; fall back to find_corner."""
    coeffs = collect_output_coeffs(
        known_T, A_hat, B_hat, neuron_id, cluster_points,
        n_crit=3, eps=eps)
    if not coeffs:
        return None
    return np.mean(np.stack(coeffs, axis=0), axis=0)


def last_hidden_layer_solve(known_T, A_hat, B_hat, cluster_points_by_neuron,
                            output_dim, eps=EPS_C,
                            tau_res=TAU_LHL_SIGN_RES, tol_01=TOL_SIGN_01):
    """
    EC24 Last Hidden Layer sign recovery (restored from the previous
    protocol), run ONCE at the confirmed width d'.

    Step 1: estimate the per-neuron output coefficients c_k by second
    differences at neuron k's critical points (the sign ambiguity is
    absorbed by the absolute value in the second difference).

    Step 2: with c known, f(x) = sum_k c_k (s_k y_{k,+} + (1-s_k) y_{k,-})
    + b is linear in the unknowns (s_k in {0,1}, relaxed to R, and the
    per-output-dim bias): the s-columns are c_k^o e_k(x), e_k the candidate
    preactivation. Solve by least squares; round s to +/-1.

    Returns dict with keys:
        ok, residual, s_cont (in [~0,~1]), signs (+/-1 or None),
        c (d' x dout), b_out (dout,)
    """
    A_hat = np.asarray(A_hat, dtype=np.float64)
    B_hat = np.asarray(B_hat, dtype=np.float64).reshape(-1)
    d_prime = A_hat.shape[1]

    c_rows = []
    for j in range(d_prime):
        pts = cluster_points_by_neuron[j] if j < len(cluster_points_by_neuron) else []
        cj = estimate_c_k(known_T, A_hat, B_hat, j, pts, eps=eps)
        if cj is None:
            print(f"[lhl-sign] failed to estimate c for neuron {j}")
            return {
                "ok": False, "residual": np.inf, "s_cont": None,
                "signs": None, "c": None, "b_out": None,
            }
        c_rows.append(np.asarray(cj, dtype=np.float64).reshape(-1))
    c = np.stack(c_rows[:d_prime], axis=0)  # (d', dout)
    if c.shape[1] != output_dim:
        if c.shape[1] > output_dim:
            c = c[:, :output_dim]
        else:
            print(f"[lhl-sign] c has dout={c.shape[1]}, expected {output_dim}")
            return {
                "ok": False, "residual": np.inf, "s_cont": None,
                "signs": None, "c": c, "b_out": None,
            }

    n_unknown = d_prime + output_dim
    n_samples = max(4 * n_unknown, 32)
    X = np.random.uniform(-1.0, 1.0, size=(n_samples, DIM))
    Y = oracle(X)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    rows = []
    rhs = []
    for i in range(n_samples):
        e = current_preact(known_T, A_hat, B_hat, X[i])
        y_minus = np.maximum(-e, 0.0)
        for q in range(output_dim):
            coeff_s = c[:, q] * e
            bias_onehot = np.zeros(output_dim, dtype=np.float64)
            bias_onehot[q] = 1.0
            rows.append(np.concatenate([coeff_s, bias_onehot]))
            rhs.append(Y[i, q] - float(np.dot(c[:, q], y_minus)))

    M = np.asarray(rows, dtype=np.float64)
    bvec = np.asarray(rhs, dtype=np.float64)
    sol, residuals, rank, _ = np.linalg.lstsq(M, bvec, rcond=None)
    pred = M @ sol
    res = float(np.mean((pred - bvec) ** 2))

    s_cont = sol[:d_prime]
    b_out = sol[d_prime:]
    near01 = np.all((np.abs(s_cont) <= tol_01) | (np.abs(s_cont - 1.0) <= tol_01))
    ok = (res < tau_res) and near01 and (rank >= min(n_unknown, M.shape[0]))

    signs = None
    if near01:
        signs = np.where(np.abs(s_cont - 1.0) <= np.abs(s_cont), 1.0, -1.0)

    print(f"[lhl-sign] d'={d_prime}  res={res:.3e}  rank={rank}/{n_unknown}  "
          f"near01={near01}  ok={ok}")
    if signs is not None:
        print(f"[lhl-sign] s_cont={np.array2string(s_cont, precision=3)}")

    return {
        "ok": bool(ok),
        "residual": res,
        "s_cont": s_cont,
        "signs": None if signs is None else signs.astype(np.float64),
        "c": c,
        "b_out": b_out,
    }
