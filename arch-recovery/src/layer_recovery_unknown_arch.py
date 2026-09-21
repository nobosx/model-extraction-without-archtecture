"""
Phase-A helpers for the unknown-architecture end-to-end attack:
critical-point collection with ratio caching, clustering, and materialization
of the top-d' clusters into a candidate layer (normal matrix + bias).

Ratios are gathered with the guessed-d variant (rank-deficiency filtering),
clustered with the no-expected-neurons graph clustering, and synthesized with
ratio_normalize. NaN holes in a selected cluster ratio mean the cluster needs
more data and raise GatherMoreData.
"""
import numpy as np

from src.global_vars import *
from src.utils import AcceptableFailure, GatherMoreData, matmul
from src.layer_recovery_guessed_d import gather_ratios, graph_clustering, ratio_normalize


def _deduplicate_critical_points(this_layer_critical_points):
    """Remove duplicate points (same location toggles in/out).

    Quantize coordinates to the 1e-10 grid and keep the last occurrence of
    each key (matching the old O(n^2) loop's keep-last semantics), instead of
    comparing every pair in Python — that loop dominated reclustering time
    once the point budget grew into the thousands.
    """
    last_index = {}
    for i, (_, point) in enumerate(this_layer_critical_points):
        key = tuple(np.round(np.asarray(point, dtype=np.float64) * 1e10).astype(np.int64))
        last_index[key] = i
    keep = sorted(last_index.values())
    return [this_layer_critical_points[i] for i in keep]


def _per_point_agreement(rows, synth):
    """
    Per-point relative deviation of each ratio row from the synthesized column
    (per-point scale removed by the median ratio). A cluster of critical points
    from a single neuron agrees to ~1e-7; points merged in from a different
    neuron deviate by orders of magnitude more.
    """
    rows = np.asarray(rows, dtype=np.float64)
    synth = np.asarray(synth, dtype=np.float64)
    res = []
    for r in rows:
        mask = np.isfinite(r) & np.isfinite(synth) & (np.abs(synth) > 1e-30)
        if np.sum(mask) < 3:
            res.append(np.inf)
            continue
        m = np.median(r[mask] / synth[mask])
        dev = np.abs(r[mask] - m * synth[mask]) / (np.abs(m * synth[mask]) + 1e-30)
        res.append(float(np.median(dev)))
    return np.asarray(res)


CLUSTER_AGREE_TOL = 1e-4
CLUSTER_REPAIR_MAX_ITERS = 3


def repair_component(component, all_ratios, guessed_row):
    """
    Repair a merged cluster: drop points whose ratio row disagrees with the
    synthesized column (they belong to a different neuron), then re-synthesize
    from the remaining consistent subset. Returns (component, guessed_row).
    """
    component = list(component)
    synth = np.asarray(guessed_row, dtype=np.float64)
    for _ in range(CLUSTER_REPAIR_MAX_ITERS):
        rows = np.array([all_ratios[x] for x in component], dtype=np.float64)
        agree = _per_point_agreement(rows, synth)
        bad = agree > CLUSTER_AGREE_TOL
        if not np.any(bad):
            break
        n_keep = int(np.sum(~bad))
        if n_keep < 3:
            # Too few consistent points left; keep the original cluster.
            break
        component = [x for x, b in zip(component, bad) if not b]
        rows = np.array([all_ratios[x] for x in component], dtype=np.float64)
        synth, _, _ = ratio_normalize(rows)
        synth = np.asarray(synth, dtype=np.float64)
    return component, synth


def _cluster_ratio_points(this_layer_critical_points):
    """Deduplicate (ratio, point) pairs, cluster them, and return normalized cluster ratios."""
    this_layer_critical_points = _deduplicate_critical_points(this_layer_critical_points)
    print('after dedup:', len(this_layer_critical_points), 'points')

    all_ratios = [x[0] for x in this_layer_critical_points]
    all_criticals = [x[1] for x in this_layer_critical_points]

    try:
        sorted_components = graph_clustering(all_ratios, all_criticals)
    except AcceptableFailure:
        sorted_components = []
    print('collect_all_clusters: found', len(sorted_components), 'clusters')

    cluster_ratios = []
    repaired_components = []
    for component in sorted_components:
        possible_matrix_rows = np.array([all_ratios[x] for x in component])
        guessed_row, _, _ = ratio_normalize(possible_matrix_rows)
        n_before = len(component)
        component, guessed_row = repair_component(
            component, all_ratios, guessed_row)
        if len(component) < n_before:
            print(f"cluster repair: dropped {n_before - len(component)} "
                  f"disagreeing points (size {n_before} -> {len(component)})")
        repaired_components.append(component)
        cluster_ratios.append(np.array(guessed_row, dtype=np.float64))
    # Repair may shrink clusters; keep the list sorted by descending size.
    order = sorted(range(len(repaired_components)),
                   key=lambda i: -len(repaired_components[i]))
    sorted_components = [repaired_components[i] for i in order]
    cluster_ratios = [cluster_ratios[i] for i in order]

    return sorted_components, cluster_ratios, all_criticals, all_ratios, this_layer_critical_points


def collect_all_clusters_with_seed(critical_points, known_T, layer, seed_ratio_points, count=200):
    """
    Collect a fixed budget of critical points and cluster them once, reusing the
    supplied seed (ratio, point) pairs and only gathering count - len(seed) fresh
    points. NaNs in ratios are preserved and only checked when materializing.
    Returns sorted_components, cluster_ratios, all_criticals, all_ratios,
    this_layer_critical_points (the updated seed).
    """
    print('collect_all_clusters_with_seed: layer', layer, 'count', count,
          'seed', len(seed_ratio_points))
    needed = max(0, count - len(seed_ratio_points))
    if needed > 0:
        extra_points, _lack_of_rank_sum = gather_ratios(critical_points, known_T, layer, needed)
        this_layer_critical_points = list(seed_ratio_points) + list(extra_points)
    else:
        this_layer_critical_points = list(seed_ratio_points)
    return _cluster_ratio_points(this_layer_critical_points)


def is_valid_cluster(ratio, component):
    """Valid iff the synthesized ratio has no NaN and the cluster has >= 3
    points (tiny clusters are typically deeper-layer fragments)."""
    ratio = np.asarray(ratio)
    if ratio.size == 0 or np.any(np.isnan(ratio)):
        return False
    return len(component) >= 3


def valid_ratio_from_clustering(sorted_components, n_pts):
    clustered = sum(len(c) for c in sorted_components)
    return clustered / max(int(n_pts), 1)


def cluster_count_increment(t, valid_ratio):
    """Δ = ceil(10 * max(log2 t, 1) / clamp(valid_ratio, 1e-3, 1))."""
    t = max(int(t), 1)
    vr = float(np.clip(valid_ratio, 1e-3, 1.0))
    logt = max(np.log2(t), 1.0)
    return int(np.ceil(10.0 * logt / vr))


def top_k_all_valid(sorted_components, cluster_ratios, k):
    if k <= 0:
        return True
    if k > len(cluster_ratios) or k > len(sorted_components):
        return False
    return all(is_valid_cluster(cluster_ratios[i], sorted_components[i])
               for i in range(k))


def drop_invalid_after(sorted_components, cluster_ratios, prefix):
    """Keep the first `prefix` clusters; drop subsequent invalid ones."""
    head_c = list(sorted_components[:prefix])
    head_r = list(cluster_ratios[:prefix])
    tail_c, tail_r = [], []
    for comp, ratio in zip(sorted_components[prefix:], cluster_ratios[prefix:]):
        if is_valid_cluster(ratio, comp):
            tail_c.append(comp)
            tail_r.append(ratio)
    return head_c + tail_c, head_r + tail_r


def drop_all_invalid(sorted_components, cluster_ratios):
    """Drop every invalid cluster; remaining valid clusters keep relative order."""
    return drop_invalid_after(sorted_components, cluster_ratios, prefix=0)


def cluster_points(sorted_components, all_criticals, j):
    """Critical points belonging to cluster j."""
    if j >= len(sorted_components):
        return []
    return [all_criticals[idx] for idx in list(sorted_components[j])]


def materialize_top_d_clusters(sorted_components, cluster_ratios, all_criticals, all_ratios,
                               known_T, layer, d_prime):
    """
    Take the top d_prime clusters and turn them into a normal matrix (d_in, d_prime)
    and a 1-D bias (d_prime,). Raises GatherMoreData if any selected cluster is
    invalid (synthesized ratio contains NaN, or cluster size < 3). Callers should
    already have guaranteed the first d' clusters via ensure_top_k_valid.
    """
    if d_prime > len(sorted_components):
        raise GatherMoreData(data=None)

    selected_components = sorted_components[:d_prime]
    selected_ratios = cluster_ratios[:d_prime]

    for comp, ratio in zip(selected_components, selected_ratios):
        if not is_valid_cluster(ratio, comp):
            print(f'materialize_top_d_clusters: invalid top d_prime={d_prime} '
                  f'cluster (NaN in synthesized ratio or size={len(comp)}<3); need more data')
            raise GatherMoreData(data=[all_criticals[x] for x in comp])

    extracted_normals = np.array(selected_ratios).T

    # Compute the bias because we know w·h + b = 0 at every critical point of
    # the cluster, where h is the prefix hidden state (post-ReLU input to
    # this layer). Evaluate b = -h·w at ALL of the cluster's critical points
    # and take the median: the critical-point localization noise then
    # averages out instead of biasing the extracted bias (a single, possibly
    # noisy, point used to set the bias directly).
    extracted_bias = []
    for i, component in enumerate(selected_components):
        pts = np.array([all_criticals[x] for x in component], dtype=np.float64)
        h = np.asarray(known_T.forward(pts, with_relu=True), dtype=np.float64)
        vals = matmul(h, extracted_normals[:, i], c=None)
        extracted_bias.append(-float(np.median(vals)))

    extracted_bias = np.array(extracted_bias)

    # For the failed-to-identify (dead) neurons, set the bias to zero
    extracted_bias *= np.any(extracted_normals != 0, axis=0)

    return extracted_normals, extracted_bias
