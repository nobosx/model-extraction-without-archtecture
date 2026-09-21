"""
Output-layer probe for the unknown-architecture attack.

Wraps the last-two-layers least-squares recovery: given a candidate prefix
whose last hidden layer already has correct signs, fit the output layer on
design rows [relu(h), 1] and report the residual. The residual collapses iff
the candidate prefix matches the true network up to the last hidden layer.

Also provides probe_as_hidden for the semi-end-to-end attack: treat the next
layer as hidden, collect its critical points under the candidate prefix and
report the cluster_sum used for the width judgment.
"""
import numpy as np

from src.global_vars import PARAM_SEARCH_AT_LOCATION
from src.find_witnesses import sweep_for_critical_points
from src.utils import AcceptableFailure
from src.robust_recovery_of_lastTwoLayers_guessed_d import recovery_of_last_two_layers
import src.layer_recovery_guessed_d as layer_recovery_guessed_d


def probe_as_output(known_T_try, layer_id, output_dim):
    """
    Assume the layer after known_T_try is the output layer; fit it by least
    squares and return (W_out, b_out, rss) with rss = max per-output residual.
    """
    W, b, errors = recovery_of_last_two_layers(known_T_try, layer_id, output_dim=output_dim)
    rss = max(errors) if len(errors) else float("inf")
    return W, b, rss


def probe_as_hidden(known_T_try, layer_next, count, critical_pool=None):
    """
    Assume the layer after known_T_try is a hidden layer; collect up to `count`
    of its critical points under known_T_try and cluster them.

    Mirrors the numeric core of observe_clustering_distribution
    (layer_recovery_guessed_d.py), without the experiment printouts.

    Returns:
        cluster_sum, reusable_state
        reusable_state = dict with keys:
            critical_points (list), ratio_points (list of (ratio, point)),
            clusters (list of component index sets), cluster_sum,
            full_rank_count, lack_of_rank_count
    """
    if critical_pool is None:
        critical_pool = []

    print(f"[probe_hidden] layer_next={layer_next}, collecting up to {count} critical points")
    fresh_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T_try)

    # Reuse pool points first, then fresh sweep points
    def point_stream():
        for p in critical_pool:
            yield p
        for p in fresh_points:
            yield p

    this_layer_critical_points, lack_of_rank_sum = layer_recovery_guessed_d.gather_ratios(
        point_stream(), known_T_try, layer_next, count)
    full_rank_count = len(this_layer_critical_points)
    rank_attempts = full_rank_count + lack_of_rank_sum
    full_rank_rate = full_rank_count / rank_attempts if rank_attempts else float("nan")
    print(f"[probe_hidden] ratio rank stats: full_rank={full_rank_count} "
          f"lack_of_rank={lack_of_rank_sum} full_rank_rate={full_rank_rate:.6f}")

    # Filter out duplicate points (same quantized-tuple dedup as Phase A;
    # the old O(n^2) Python loop was a bottleneck at large budgets)
    from src.layer_recovery_unknown_arch import _deduplicate_critical_points
    this_layer_critical_points = _deduplicate_critical_points(this_layer_critical_points)
    only_points = [x[1] for x in this_layer_critical_points]
    print(f"[probe_hidden] after dedup: {len(this_layer_critical_points)} points "
          f"(lack_of_rank={lack_of_rank_sum})")

    try:
        clusters = layer_recovery_guessed_d.graph_clustering(
            [x[0] for x in this_layer_critical_points],
            [x[1] for x in this_layer_critical_points])
    except AcceptableFailure:
        clusters = []
    cluster_sum = sum(len(cluster) for cluster in clusters)

    print(f"[probe_hidden] clusters={len(clusters)}, cluster_sum={cluster_sum}")
    reusable_state = {
        "critical_points": only_points,
        "cluster_sum": cluster_sum,
        "ratio_points": this_layer_critical_points,
        "clusters": clusters,
        "full_rank_count": full_rank_count,
        "lack_of_rank_count": lack_of_rank_sum,
    }
    return cluster_sum, reusable_state


def last_row_relative_norm(W):
    """
    ρ = ||W[-1, :]||_2 / mean_j ||W[:, j]||_2.

    Prefer NaN-free columns. If none exist, use finite last-row entries over
    the mean of finite-entry column norms. An all-NaN last row is inconclusive
    (the extra input was never observed), so ρ = inf and the width scan continues.
    """
    if W is None:
        return np.inf
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[1] == 0 or W.shape[0] == 0:
        return np.inf
    nan_free = [j for j in range(W.shape[1]) if np.all(np.isfinite(W[:, j]))]
    if nan_free:
        Wf = W[:, nan_free]
        last = Wf[-1, :]
        mean_col = float(np.mean(np.linalg.norm(Wf, axis=0)))
        if mean_col <= 1e-30:
            return np.inf
        return float(np.linalg.norm(last) / mean_col)
    finite_last = W[-1, :][np.isfinite(W[-1, :])]
    if finite_last.size == 0:
        return np.inf
    col_norms = []
    for j in range(W.shape[1]):
        v = W[:, j][np.isfinite(W[:, j])]
        if v.size:
            col_norms.append(float(np.linalg.norm(v)))
    if not col_norms:
        return np.inf
    return float(np.linalg.norm(finite_last) / max(float(np.mean(col_norms)), 1e-30))


def probe_next_layer_weights(known_T_try, layer_next, count, critical_pool=None):
    """
    Collect next-layer critical points under known_T_try, cluster them, and
    return a (d_in, n_valid) weight matrix of NaN-free synthesized ratios
    together with a reusable_state dict.
    """
    cluster_sum, reusable_state = probe_as_hidden(
        known_T_try, layer_next, count, critical_pool=critical_pool)
    ratio_points = reusable_state["ratio_points"]
    clusters = reusable_state["clusters"]
    cols = []
    last_abs_all = []
    for component in clusters:
        rows = np.array([ratio_points[i][0] for i in component])
        guessed_row, _, _ = layer_recovery_guessed_d.ratio_normalize(rows)
        guessed_row = np.array(guessed_row, dtype=np.float64)
        if guessed_row.size:
            if np.isfinite(guessed_row[-1]):
                last_abs_all.append(float(abs(guessed_row[-1])))
            cols.append(guessed_row)
    n_nan_free = sum(1 for c in cols if c.size and not np.any(np.isnan(c)))
    if cols:
        W = np.stack(cols, axis=1)
    else:
        d_in = known_T_try.A[-1].shape[1] if known_T_try.A else 0
        W = np.zeros((d_in, 0), dtype=np.float64)
    reusable_state["W"] = W
    reusable_state.pop("ratio_points", None)
    reusable_state.pop("clusters", None)
    reusable_state["cluster_sum"] = cluster_sum
    rho = last_row_relative_norm(W)
    print(f"[probe_weights] columns={W.shape[1]} nan-free={n_nan_free} "
          f"last-row finite n={len(last_abs_all)} ||.||={rho:.3e}")
    return W, reusable_state

