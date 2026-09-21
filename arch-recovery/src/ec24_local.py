"""
Local geometry helpers for the full end-to-end attack.

Ports EC24 black-box primitives (local Jacobian, findCorner, 1-D linearity,
control-space projection / wiggle) onto this repo's KnownT + run() oracle.
"""
import numpy as np

from src.global_vars import DIM
from src.utils import run


EPS_LYR = 1e-8
EPS_IN = 1e-6
EPS_C = 1e-8
EPS_ZERO = 1e-12
LINEARITY_EPS = 1e-4
LINEARITY_TOL = 1e-10
# Absolute 1e-10 matches EC24, but Phase A critical points live at scale
# PARAM_SEARCH_AT_LOCATION (~1e2) so |f| can be large and slope FD noise
# around 1e-10. Floor the tolerance the same way the rest of this repo does.
LINEARITY_REL = 1e-8


def oracle(x):
    """Black-box query; always returns shape (n, dout)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return np.asarray(run(x), dtype=np.float64)


def _as_1d(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x


def prefix_hidden(known_T, x, with_relu=True):
    """Post-ReLU (or pre-ReLU if with_relu=False) hidden state of the prefix."""
    x = _as_1d(x)
    if len(known_T.A) == 0:
        return x
    h = known_T.forward(x, with_relu=with_relu)
    return np.asarray(h, dtype=np.float64).reshape(-1)


def local_preact_jacobian(known_T, A_hat, x):
    """
    Jacobian M of current-layer pre-activations wrt the input, around x.

    dz = dx @ M, M shape (d0, d'). Empty prefix => M = A_hat.
    """
    x = _as_1d(x)
    d0 = x.shape[0]
    eye = np.eye(d0, dtype=np.float64)
    J = np.asarray(known_T.forward_at(x, eye), dtype=np.float64)
    A_hat = np.asarray(A_hat, dtype=np.float64)
    return J @ A_hat


def current_preact(known_T, A_hat, B_hat, x):
    h = prefix_hidden(known_T, x, with_relu=True)
    return h @ np.asarray(A_hat, dtype=np.float64) + np.asarray(B_hat, dtype=np.float64)


def neuron_input_delta(known_T, A_hat, x, neuron_id, eps=EPS_C):
    """Input displacement that changes current pre-activation j by eps."""
    M = local_preact_jacobian(known_T, A_hat, x)
    col = M[:, neuron_id].copy()
    scale = float(col @ col)
    if abs(scale) < 1e-30:
        return None
    return (eps / scale) * col


def _eff_linearity_tol(values, base_tol=LINEARITY_TOL, rel=LINEARITY_REL):
    mag = 0.0
    for v in values:
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if v.size:
            mag = max(mag, float(np.max(np.abs(v))))
    return max(base_tol, rel * mag)


def is_linear_1d(func, t_low, t_upp, eps=LINEARITY_EPS, tol=LINEARITY_TOL):
    """
    Vector-valued 1-D linearity test (EC24 neuronWiggle.isLinear, max-norm).

    func maps a scalar t to a 1-D ndarray (the network output).
    """
    if abs(t_upp - t_low) < tol:
        return None
    t_mid = 0.5 * (t_low + t_upp)
    y_low = np.asarray(func(t_low), dtype=np.float64).reshape(-1)
    y_upp = np.asarray(func(t_upp), dtype=np.float64).reshape(-1)
    y_mid = np.asarray(func(t_mid), dtype=np.float64).reshape(-1)
    y_mid_exp = 0.5 * (y_low + y_upp)
    eff = _eff_linearity_tol([y_low, y_upp, y_mid], base_tol=tol)
    if np.max(np.abs(y_mid - y_mid_exp)) > eff:
        return False
    m_low = (np.asarray(func(t_low + eps)).reshape(-1) - y_low) / eps
    m_upp = (y_upp - np.asarray(func(t_upp - eps)).reshape(-1)) / eps
    slope_tol = _eff_linearity_tol([m_low, m_upp], base_tol=tol)
    if np.max(np.abs(m_low - m_upp)) > slope_tol:
        return False
    m_mid_low = (y_mid - np.asarray(func(t_mid - eps)).reshape(-1)) / eps
    m_mid_upp = (np.asarray(func(t_mid + eps)).reshape(-1) - y_mid) / eps
    if np.max(np.abs(m_mid_low - m_low)) > slope_tol or np.max(np.abs(m_mid_upp - m_upp)) > slope_tol:
        return False
    return True


def prefix_jacobian(known_T, x):
    """J such that dh = dx @ J, J shape (d0, d_prev). Empty prefix => I."""
    x = _as_1d(x)
    d0 = x.shape[0]
    return np.asarray(known_T.forward_at(x, np.eye(d0, dtype=np.float64)), dtype=np.float64)


def project_onto_rowspace(v, J, rank_cap=None):
    """Orthogonal projection of v onto the row space of J."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    J = np.asarray(J, dtype=np.float64)
    if J.size == 0:
        return np.zeros_like(v)
    if rank_cap is not None and rank_cap < min(J.shape):
        u, s, vt = np.linalg.svd(J, full_matrices=False)
        k = max(1, min(int(rank_cap), int(np.sum(s > EPS_ZERO * (s[0] if s.size else 1)))))
        vt = vt[:k]
        return (v @ vt.T) @ vt
    coeff, _, _, _ = np.linalg.lstsq(J.T, v, rcond=None)
    return J.T @ coeff


def input_wiggle_for_neuron(known_T, A_hat, x, neuron_id,
                            eps_lyr=EPS_LYR, eps_in=EPS_IN, rank_cap=None):
    """
    Energy-maximising input wiggle for current-layer neuron `neuron_id`.

    Layer-space delta has magnitude eps_lyr along the signature projected onto
    the prefix control space. The input displacement is then scaled up to at
    least eps_in when the analytic Jacobian would otherwise yield a wiggle too
    small for a stable linearity test (empty prefix / layer 0).
    Returns a 1-D input vector, or None on failure.
    """
    J = prefix_jacobian(known_T, x)
    sig = np.asarray(A_hat, dtype=np.float64)[:, neuron_id]
    proj = project_onto_rowspace(sig, J, rank_cap=rank_cap)
    proj = proj * (np.abs(proj) > EPS_ZERO)
    nrm = np.linalg.norm(proj)
    if nrm < EPS_ZERO:
        return None
    delta = (eps_lyr / nrm) * proj
    try:
        wiggle, _, _, _ = np.linalg.lstsq(J.T, delta, rcond=None)
    except np.linalg.LinAlgError:
        return None
    wiggle = np.asarray(wiggle, dtype=np.float64).reshape(-1)
    nrm_in = np.linalg.norm(wiggle)
    if nrm_in < EPS_ZERO:
        return None
    if nrm_in < eps_in:
        wiggle = wiggle * (eps_in / nrm_in)
    return wiggle


def snap_to_neuron(known_T, A_hat, B_hat, x, neuron_id, target_value=0.0):
    """One Newton step onto the estimated critical hyperplane of `neuron_id`."""
    x = _as_1d(x)
    z = current_preact(known_T, A_hat, B_hat, x)
    M = local_preact_jacobian(known_T, A_hat, x)
    col = M[:, neuron_id]
    denom = float(col @ col)
    if abs(denom) < 1e-30:
        return None
    return x + ((target_value - z[neuron_id]) / denom) * col


def min_active_previous(known_T, x):
    """Minimum number of active neurons among recovered hidden layers; None if none."""
    if len(known_T.A) == 0:
        return None
    hids = known_T.get_hidden_layers(_as_1d(x))
    counts = []
    for i, h in enumerate(hids):
        h = np.asarray(h).reshape(-1)
        if i < len(hids) - 1:
            counts.append(int(np.sum(h > 0)))
        else:
            counts.append(int(np.sum(h > 0)))
    if not counts:
        return None
    return max(1, min(counts))


def find_corner(known_T, A_hat, B_hat, neuron_id, target_value=0.0,
                tol=1e-6, timeout=100, max_restarts=8):
    """
    Walk to an input where current-layer pre-activation `neuron_id` is near
    `target_value`. Numpy port of EC24 blackbox.findCorner.
    """
    A_hat = np.asarray(A_hat, dtype=np.float64)
    B_hat = np.asarray(B_hat, dtype=np.float64).reshape(-1)

    def once(timeout_local):
        x0 = np.random.uniform(-1.0, 1.0, size=DIM).astype(np.float64)
        for _ in range(timeout_local):
            z = current_preact(known_T, A_hat, B_hat, x0)
            M = local_preact_jacobian(known_T, A_hat, x0)
            col = M[:, neuron_id]
            denom = float(col @ col)
            if abs(denom) < 1e-30:
                x0 = np.random.uniform(-1.0, 1.0, size=DIM).astype(np.float64)
                continue
            dx = ((target_value - z[neuron_id]) / denom) * col
            x1 = x0 + dx
            z1 = current_preact(known_T, A_hat, B_hat, x1)
            err0 = (target_value - z[neuron_id]) ** 2
            err1 = (target_value - z1[neuron_id]) ** 2
            while err0 < err1:
                dx = 0.5 * dx
                x1 = x0 + dx
                z1 = current_preact(known_T, A_hat, B_hat, x1)
                err1 = (target_value - z1[neuron_id]) ** 2
                if np.linalg.norm(dx) < 1e-18:
                    break
            if err1 < tol ** 2:
                # Nudge slightly to the positive side of the target, as in EC24.
                gap = z1[neuron_id] - target_value
                if gap < 0:
                    M1 = local_preact_jacobian(known_T, A_hat, x1)
                    col1 = M1[:, neuron_id]
                    d1 = float(col1 @ col1)
                    if abs(d1) > 1e-30:
                        x1 = x1 + ((-2.0 * gap) / d1) * col1
                return x1
            x0 = x1
        return None

    t = timeout
    for _ in range(max_restarts):
        found = once(t)
        if found is not None:
            return found
        t *= 2
    return None


def second_difference_c(x, delta, eps):
    """
    Vector-valued second difference
        (f(x+2Δ) - 2 f(x+Δ) + f(x)) / eps
    matching EC24 getLastLayerOutputMatrixBlackbox / isLastLayer.
    """
    x = _as_1d(x)
    delta = _as_1d(delta)
    y = (oracle(x + 2.0 * delta) - 2.0 * oracle(x + delta) + oracle(x)).reshape(-1)
    return y / eps
