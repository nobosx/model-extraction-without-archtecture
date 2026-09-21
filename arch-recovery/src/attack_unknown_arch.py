"""
Unknown-architecture end-to-end ReLU-FCN recovery attack (contractive networks).

Attacker knows only (d0, dout, ReLU). Recovers depth, widths, and parameters
layer by layer. Phase A (critical-point collection, clustering, valid-cluster
definition, Δ budget increments and the 20Δ cap, forced width on exhaustion)
is shared with the full end-to-end attack. Each layer is first classified by
c-stability of the output coefficient vector at Phase-A critical points
(decide_is_last, same as the full end-to-end attack). For an inner hidden
layer the candidate layer is refined (column-wise cached per Phase A
generation; materialize column j depends only on cluster j, so each column is
refined exactly once, at the width scan where it first appears) BEFORE the
width test, and the width is then validated by the simplified contractive
preimage sign recovery (one (x, x+, x-) tuple per neuron; d' is correct iff
every candidate neuron's blocked-side output delta collapses onto the refined
parameter-error floor). For the last hidden layer the width comes from the
linear relation test (linear_relation_width_test, paper Sec. 7.2,
residual-only decision, no rank gate) on the unrefined materialized
candidates, and the signs at the confirmed width come from the EC24 Last
Hidden Layer solve (last_hidden_layer_solve); the confirmed layer is then
refined and the signs transferred onto the refined columns. The output
layer is solved by least squares on the committed last-hidden prefix.
"""
import pickle
import time
import numpy as np

import src.utils as utils
from src.utils import KnownT, average_relative_error, GatherMoreData
from src.find_witnesses import sweep_for_critical_points
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
from src.sign_recovery import try_solve_contractive_sign
from src.probe_next_layer import probe_as_output
from src.layer_recovery_unknown_arch import (
    collect_all_clusters_with_seed, materialize_top_d_clusters,
    is_valid_cluster, valid_ratio_from_clustering, cluster_count_increment,
    top_k_all_valid, drop_all_invalid, cluster_points,
)
from src.refine_precision import improve_layer_precision
from src.is_last_layer import is_last_hidden_layer, N_IS_LAST, TAU_IS_LAST
from src.last_hidden_layer import (
    linear_relation_width_test, last_hidden_layer_solve, TAU_LHL_RES,
)


# Decision thresholds (see docs/relu-e2e-plan.md). TAU_RSS is only used by
# the semi / observing-rho attacks; this attack decides the last hidden layer
# by c-stability and confirms its width with the linear relation test.
TAU_RSS = 1e-4
# Width-scan cap. Must exceed the widest hidden layer by at least 1: the scan
# may need d' = d_i + 1 (next-layer probe / cs saturation / cluster boundary).
MAX_WIDTH = 150
MAX_DEPTH = 20

# Phase A: initial critical-point budget, first-cluster bootstrap, and the
# 20Δ extra-budget cap (same rules as the full end-to-end attack).
DEFAULT_CLUSTER_COUNT = 200
MIN_FIRST_CLUSTER_SIZE = 5
FIRST_VALID_BUDGET_STEP = 200
EXTRA_BUDGET_ROUNDS = 20


def _list_backed_critical_points(point_list, known_T, skip=0):
    """Yield cached points starting at index skip, then keep sweeping and appending."""
    def gen():
        idx = skip
        stream = None
        while True:
            while idx < len(point_list):
                yield point_list[idx]
                idx += 1
            if stream is None:
                stream = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
            try:
                p = next(stream)
            except StopIteration:
                stream = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
                p = next(stream)
            point_list.append(np.array(p, copy=True))
            yield point_list[-1]
            idx += 1
    return gen()


class PhaseAState:
    """
    Phase A state for unknown-architecture ReLU-FCN recovery.

    Manages critical-point collection, in-memory (ratio, point) caching, and
    clustering. Previously searched points (and their ratios) are reused; only
    the budget increment is newly gathered. Every Phase A call re-clusters the
    full set of cached points.
    """
    def __init__(self, layer_i, known_T, point_list):
        self.layer_i = layer_i
        self.known_T = known_T
        self.point_list = list(point_list)
        self.cluster_count = DEFAULT_CLUSTER_COUNT
        self.cached = []
        self.clusters = []
        self.ratios = []
        self.all_criticals = []
        self.all_ratios = []
        self.n_pts = 0
        self.generation = 0
        # Per-d' counter for the GatherMoreData handler's 20Δ cap (reset by
        # ensure_top_k_valid at each new width guess).
        self.gmd_added = 0

    def recluster(self):
        # Note: there is no global cluster-count ceiling. Budget growth is
        # bounded only by the 20Δ incremental rule enforced by the callers
        # (ensure_top_k_valid / collect_until_first_valid / GatherMoreData).
        skip = len(self.cached)
        crit = _list_backed_critical_points(
            self.point_list, self.known_T, skip=skip)
        (self.clusters, self.ratios, self.all_criticals, self.all_ratios,
         self.cached) = collect_all_clusters_with_seed(
            crit, self.known_T, self.layer_i, self.cached,
            count=self.cluster_count)
        self.point_list = self.all_criticals[:]
        self.n_pts = len(self.all_criticals)
        self.generation += 1
        clustered = sum(len(c) for c in self.clusters)
        print(f"[layer {self.layer_i}] Phase A: {self.n_pts} points, "
              f"{len(self.clusters)} clusters, clustered {clustered}, "
              f"budget={self.cluster_count}, valid_ratio={self.valid_ratio():.3f}")

    def valid_ratio(self):
        return valid_ratio_from_clustering(self.clusters, self.n_pts)

    def points_of(self, j):
        return cluster_points(self.clusters, self.all_criticals, j)


def collect_until_first_valid(state):
    """
    Cluster until the largest cluster is NaN-free and has size >= MIN_FIRST_CLUSTER_SIZE.
    Each failed round increases the Phase A budget by FIRST_VALID_BUDGET_STEP.
    Budget exhaustion is governed only by the 20-increment cap.
    """
    rounds = 0
    while True:
        state.recluster()
        first_size = len(state.clusters[0]) if state.clusters else 0
        nan_free = (
            bool(state.clusters)
            and is_valid_cluster(state.ratios[0], state.clusters[0])
        )
        if nan_free and first_size >= MIN_FIRST_CLUSTER_SIZE:
            return
        rounds += 1
        if rounds >= EXTRA_BUDGET_ROUNDS:
            raise RuntimeError(
                f"Failed to recover layer {state.layer_i}: no valid first "
                f"cluster (NaN-free and size>={MIN_FIRST_CLUSTER_SIZE}) "
                f"after {rounds} budget increments")
        delta = FIRST_VALID_BUDGET_STEP
        print(f"[layer {state.layer_i}] first cluster not ready "
              f"(size={first_size}, nan_free={nan_free}, "
              f"need size>={MIN_FIRST_CLUSTER_SIZE}); "
              f"increase budget by {delta} (round {rounds}/{EXTRA_BUDGET_ROUNDS})")
        state.cluster_count += delta


def ensure_top_k_valid(state, k, extra_rounds=EXTRA_BUDGET_ROUNDS, strict=True):
    """
    Guarantee the first k clusters are all valid (NaN-free and size >= 3).

    Re-clustering reshuffles the whole list, so the stopping condition is
    always "top k are all valid", never "only cluster k is valid".

    Returns (ok, forced_width). forced_width is the number of remaining valid
    clusters when extra budget is exhausted and fewer than k valid clusters exist.
    Callers scan k = d' = t+1 after d'=t already succeeded, so after dropping
    invalid clusters the remainder must be v = k-1; any other v is an error
    (raised when strict, otherwise returned as (False, v) so the caller can
    decide how to report it).
    """
    if top_k_all_valid(state.clusters, state.ratios, k):
        return True, None
    # Per-d' counter for the GatherMoreData handler's 20Δ cap.
    state.gmd_added = 0

    t_inc = max(k - 1, 1)
    vr = state.valid_ratio()
    delta = cluster_count_increment(t_inc, vr)
    delta_cap = max(delta, 1)
    added = 0
    print(f"[layer {state.layer_i}] need first {k} clusters all valid; Δ={delta}, "
          f"cap={extra_rounds}Δ={extra_rounds * delta_cap}")

    while added < extra_rounds * delta_cap:
        # No global cluster-count ceiling: exhaustion is governed only by the
        # 20Δ incremental rule.
        state.cluster_count += delta
        added += delta
        print(f"[layer {state.layer_i}] increasing budget to {state.cluster_count} "
              f"(added {added}/{extra_rounds * delta_cap})")
        state.recluster()
        if top_k_all_valid(state.clusters, state.ratios, k):
            return True, None
        vr = state.valid_ratio()
        delta = cluster_count_increment(t_inc, vr)

    # Running out of incremental budget: drop all invalid clusters.
    state.clusters, state.ratios = drop_all_invalid(state.clusters, state.ratios)
    print(f"[layer {state.layer_i}] dropped all invalid clusters; "
          f"now {len(state.clusters)} valid")
    if top_k_all_valid(state.clusters, state.ratios, k):
        return True, None
    v = len(state.clusters)
    if v >= 1:
        if v != k - 1:
            if not strict:
                print(f"[layer {state.layer_i}] valid-cluster count {v} != "
                      f"k-1={k - 1} at d'={k}; returning to caller")
                return False, v
            raise RuntimeError(
                f"Failed to recover layer {state.layer_i}: after dropping "
                f"invalid clusters expected v=k-1={k - 1} (d'={k - 1} already "
                f"succeeded), got v={v} while requesting k={k}")
        print(f"[layer {state.layer_i}] fewer than {k} valid clusters remain; "
              f"forced width d_r={v}")
        return True, v
    return False, None


def decide_is_last(state, known_T, n_try=3):
    """isLastLayer on the largest valid clusters; once per layer.

    A decisive True (c stable across critical points) is returned immediately:
    on a last hidden layer every real-neuron cluster has constant c. A decisive
    unstable result is NOT enough to conclude "not last": the cluster may be a
    merged/bad cluster whose c is unstable even on the last hidden layer. So
    unstable results move on to the next-largest cluster, and only after n_try
    unstable clusters do we conclude the layer is not last.
    """
    n_try = min(n_try, len(state.clusters))
    n_unstable = 0
    last_rel = np.inf
    for j in range(n_try):
        if not is_valid_cluster(state.ratios[j], state.clusters[j]):
            continue
        pts = state.points_of(j)
        if not pts:
            continue
        ratio = np.asarray(state.ratios[j], dtype=np.float64)
        A_col = ratio.reshape(-1, 1)
        h = known_T.forward(np.asarray(pts[0], dtype=np.float64).reshape(-1),
                            with_relu=True)
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        B_col = np.array([-float(np.dot(h, A_col[:, 0]))], dtype=np.float64)
        print(f"[layer {state.layer_i}] isLastLayer on cluster {j} "
              f"(size={len(list(state.clusters[j]))})")
        is_last, rel, dmax, mean_norm, _ = is_last_hidden_layer(
            known_T, A_col, B_col, pts, n_crit=N_IS_LAST, threshold=TAU_IS_LAST)
        if is_last is None:
            print(f"[layer {state.layer_i}] isLastLayer inconclusive on cluster {j}")
            continue
        if is_last:
            return True, rel
        n_unstable += 1
        last_rel = rel
        print(f"[layer {state.layer_i}] cluster {j} c unstable "
              f"(relative c={rel:.3e}); trying next cluster")
    if n_unstable:
        print(f"[layer {state.layer_i}] isLastLayer: {n_unstable} clusters "
              f"all unstable; assuming NOT last")
        return False, last_rel
    print(f"[layer {state.layer_i}] isLastLayer found no decisive cluster; "
          f"assuming NOT last")
    return False, np.inf


class RefinedColumnCache:
    """
    Column-wise cache of refined candidate-layer parameters.

    materialize_top_d_clusters column j depends only on cluster j (and the
    prefix known_T), so successive width guesses d' = 1, 2, ... share all
    columns but the last. Refining each column exactly once — at the scan
    where it first appears — costs the same total refinement work as the old
    refine-once-at-commit, but makes the refined parameters available to the
    width test.

    Entries are keyed by (layer, Phase A generation, column): every
    re-clustering bumps the generation and invalidates all cached columns of
    that layer.
    """
    def __init__(self):
        self.cache = {}

    def refine_into(self, layer_i, generation, known_T, normal, bias):
        """Return the refined (normal_ref, bias_ref) for `normal`/`bias`,
        refining (and caching) only columns not seen at this generation."""
        n = normal.shape[1]
        new_cols = [j for j in range(n)
                    if (layer_i, generation, j) not in self.cache]
        if new_cols:
            sub_A, sub_B = improve_layer_precision(
                layer_i, known_T, normal[:, new_cols], bias[new_cols])
            for k, j in enumerate(new_cols):
                self.cache[(layer_i, generation, j)] = (sub_A[:, k], sub_B[k])
        cols = [self.cache[(layer_i, generation, j)] for j in range(n)]
        normal_ref = np.column_stack([c[0] for c in cols])
        bias_ref = np.array([c[1] for c in cols])
        return normal_ref, bias_ref

    def invalidate(self, layer_i, generation):
        """Drop all cached columns of one (layer, generation). Needed when
        the column set changes without re-clustering (a pseudo column was
        removed after the LHL width test), because entries are keyed by
        column index."""
        self.cache = {k: v for k, v in self.cache.items()
                      if k[0] != layer_i or k[1] != generation}


def _check_quality_aligned(layer_i, extracted_normal, extracted_bias, aligned_A, aligned_B,
                           tag="", update_aligned=True):
    """
    Cheating quality check that accounts for the permutation/positive-scaling
    equivalence between the extracted prefix and the ground truth.

    Matching is extracted column i <-> aligned column j. If update_aligned,
    rewrite aligned so it stays in the extracted neuron order while computing
    the same function: permute+rescale columns of aligned_A[layer_i] (and
    aligned_B[layer_i]) into extracted order, and apply the same permutation
    to rows of aligned_A[layer_i+1] with the inverse scale.
    """
    n = extracted_normal.shape[1]
    true_n = aligned_A[layer_i].shape[1]
    tag_s = f" {tag}" if tag else ""
    print(f"\n[eval] check layer {layer_i} against aligned ground truth{tag_s}:")
    matches = []
    for i in range(n):
        best_j, best_err, best_ratio = None, np.inf, 0.0
        for j in range(true_n):
            ratio = np.median(aligned_A[layer_i][:, j] / extracted_normal[:, i])
            err = (np.sum((aligned_A[layer_i][:, j] - ratio * extracted_normal[:, i])**2)
                   / np.sum(aligned_A[layer_i][:, j]**2))
            if err < best_err:
                best_j, best_err, best_ratio = j, err, ratio
        bias_gap = aligned_B[layer_i][best_j] - extracted_bias[i] * best_ratio
        print(f"  neuron {i} -> aligned {best_j}: error {best_err**.5:.3e}, "
              f"ratio {best_ratio:.6f}, bias gap {bias_gap:.3e}")
        if best_err > 1e-2:
            print("  ERROR LAYER EXTRACTED INCORRECTLY")
        matches.append((best_j, best_ratio))

    js = [j for j, _ in matches]
    if not update_aligned:
        return
    if len(set(js)) != len(js) or n != true_n:
        print("  WARNING: non-bijective neuron mapping; aligned truth not updated")
        return

    old_A = np.array(aligned_A[layer_i], copy=True)
    old_B = np.array(aligned_B[layer_i], copy=True)
    new_A = np.zeros_like(old_A)
    new_B = np.zeros_like(old_B)
    for i, (j, ratio) in enumerate(matches):
        if ratio < 0:
            print(f"  WARNING: negative ratio for neuron {i}; sign may be wrong")
        r = abs(ratio)
        new_A[:, i] = old_A[:, j] / r
        new_B[i] = old_B[j] / r
    aligned_A[layer_i] = new_A
    aligned_B[layer_i] = new_B

    if layer_i + 1 < len(aligned_A):
        old_next = aligned_A[layer_i + 1]
        new_next = np.zeros_like(old_next)
        for i, (j, ratio) in enumerate(matches):
            new_next[i, :] = old_next[j, :] * abs(ratio)
        aligned_A[layer_i + 1] = new_next


def signs_after_refine(normal, signs, normal_ref):
    """
    Transfer pre-refine signs onto refined columns.

    For neuron i, take the majority of sign(normal_ref[:, i] / normal[:, i]).
    Majority +1 keeps signs[i]; majority -1 flips it.
    """
    signs = np.asarray(signs, dtype=np.float64).reshape(-1)
    signs_ref = np.array(signs, copy=True)
    for i in range(normal.shape[1]):
        denom = normal[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            flips = np.sign(normal_ref[:, i] / denom)
        valid = flips[np.isfinite(flips) & (flips != 0)]
        n_pos = int(np.sum(valid == 1))
        n_neg = int(np.sum(valid == -1))
        if n_neg > n_pos:
            signs_ref[i] = -signs[i]
    return signs_ref


def _commit_hidden_layer(extracted_A, extracted_B, recovered_widths,
                         layer_i, normal_ref, bias_ref, signs, d_prime,
                         aligned_A, aligned_B, do_quality_checks):
    """
    Commit the current layer as a hidden layer: append the refined, sign-corrected
    weights, run the (cheating) aligned quality check, and record the recovered width.
    Modifies extracted_A/B and recovered_widths in place.
    """
    print(f"[layer {layer_i}] DECISION: COMMIT_HIDDEN at d'={d_prime}")
    final_A = normal_ref * np.array(signs)[np.newaxis, :]
    final_B = bias_ref * np.array(signs)
    extracted_A.append(final_A)
    extracted_B.append(final_B)
    if do_quality_checks:
        _check_quality_aligned(layer_i, final_A, final_B, aligned_A, aligned_B)
    recovered_widths.append(d_prime)


def _finalize_output_layer(extracted_A, extracted_B, recovered_widths,
                           layer_i, normal_ref, bias_ref, signs,
                           output_dim, d_prime, rss,
                           aligned_A, aligned_B, do_quality_checks):
    """
    Commit the current layer as the last hidden layer, solve the output layer by
    least squares on the committed prefix, and return the full extraction.
    Modifies extracted_A/B and recovered_widths in place.
    """
    print(f"[layer {layer_i}] DECISION: FINALIZE_OUTPUT at d'={d_prime} (rss={rss})")
    final_A = normal_ref * np.array(signs)[np.newaxis, :]
    final_B = bias_ref * np.array(signs)
    extracted_A.append(final_A)
    extracted_B.append(final_B)
    if do_quality_checks:
        _check_quality_aligned(layer_i, final_A, final_B, aligned_A, aligned_B)

    # Solve the output layer on the committed last-hidden prefix
    known_last = KnownT(extracted_A, extracted_B)
    W_out, b_out, rss2 = probe_as_output(
        known_last, layer_id=layer_i + 1, output_dim=output_dim)
    print(f"[finalize] re-probed output rss={rss2}")
    extracted_A.append(W_out)
    extracted_B.append(np.squeeze(b_out))

    recovered_widths.append(d_prime)
    recovered_sizes = [DIM] + recovered_widths + [output_dim]
    print("Recovered sizes:", recovered_sizes)
    print("queries: 2**{}".format(np.log2(max(utils.query_count, 1))))
    if do_quality_checks:
        average_relative_error(extracted_A, extracted_B, num_samples=10000)
    return extracted_A, extracted_B, recovered_sizes


def run_unknown_arch_attack(output_dim=None,
                            max_width=MAX_WIDTH,
                            max_depth=MAX_DEPTH,
                            tau_lhl_res=TAU_LHL_RES,
                            do_quality_checks=True):
    """
    Run the unknown-architecture ReLU-FCN recovery attack (contractive).

    High-level flow:

    1. Outer loop over weight layers i = 0, 1, ... until the output layer is found.

    2. Phase A (per layer, ``PhaseAState``): collect critical points under the
       current KnownT prefix and cluster them. Previously searched (ratio, point)
       pairs stay in memory; only the budget increment is newly gathered, then
       *all* points are re-clustered. A cluster is valid iff its synthesized
       ratio has no NaN and its size is >= 3.

    3. Last-layer judgment (per layer, once, right after Phase A): c-stability
       of the output coefficient vector at the critical points of the largest
       valid clusters (``decide_is_last``, same as the full end-to-end attack).

    4. Phase B (per layer): iterate d' = 1, 2, ..., max_width. A guess d' is
       allowed to proceed to the width test only once the first d' clusters are
       all valid. If they are not, grow the Phase A budget by
       Δ = ceil(10 * max(log2 t, 1) / clamp(valid_ratio, 1e-3, 1)) and
       re-cluster. After 20 consecutive Δ increments still without the first d'
       valid clusters, drop every invalid cluster and take the remaining count
       as the forced width.

    5. Width test (per d', or once at a forced width). Inner hidden layer:
       refine the candidate columns (column-cached per Phase A generation)
       and run the simplified contractive preimage sign recovery on the
       refined layer. d' is correct iff every neuron's blocked-side delta
       collapses onto the refined parameter-error floor (m = min(delta+,
       delta-)/v <= SIGN_REJECT_TOL); otherwise reject this d' and continue.
       Last hidden layer: run the linear relation test
       (``linear_relation_width_test``, paper Sec. 7.2, residual-only
       decision, no rank gate) on the unrefined materialized candidates; the
       first d' whose least-squares residual collapses (< tau_lhl_res) is
       d_n, and the signs at the confirmed width come from the EC24 Last
       Hidden Layer solve (``last_hidden_layer_solve``).

    6. Winning d'. Inner hidden layer: the refined layer and signs are
       already final; commit and advance to layer i+1. Last hidden layer:
       refine the confirmed layer, transfer the signs onto the refined
       columns, then solve the output layer by least squares on the
       committed prefix and return the full extraction.

    Evaluation mode: output_dim defaults to sizes[-1]; cheating quality checks may
    use __cheat_*. Attack decisions must not use hidden widths / depth from sizes.
    """
    if output_dim is None:
        output_dim = sizes[-1]

    extracted_A, extracted_B = [], []
    recovered_widths = []  # d1, d2, ... (hidden widths only)
    layer_i = 0

    # Ground truth re-expressed in the extracted basis (permutation + positive
    # scaling tracked per committed layer); eval only, never used for decisions.
    aligned_A = [np.array(a, copy=True) for a in __cheat_A]
    aligned_B = [np.array(b, copy=True) for b in __cheat_B]

    print("=" * 60)
    print("Unknown-architecture ReLU-FCN end-to-end attack")
    print(f"Known: d0={DIM}, dout={output_dim}; tau_lhl_res={tau_lhl_res}")
    print("=" * 60)

    t_attack_start = time.time()

    refine_cache = RefinedColumnCache()

    while layer_i < max_depth:
        t_layer_start = time.time()
        q_layer_start = utils.query_count
        t_phase = {"phaseA": 0.0, "isLast": 0.0, "refine": 0.0, "sign": 0.0}
        known_T = KnownT(extracted_A, extracted_B)
        print("\n" + "#" * 60)
        print(f"# Recovering weight layer i={layer_i} (A_{layer_i}: -> d_{layer_i+1})")
        print("#" * 60)

        state = PhaseAState(layer_i, known_T, [])
        _t = time.time()
        collect_until_first_valid(state)
        t_phase["phaseA"] += time.time() - _t

        _t = time.time()
        decided_last, rel_c = decide_is_last(state, known_T)
        t_phase["isLast"] += time.time() - _t
        print(f"[layer {layer_i}] is_last={decided_last} (relative c={rel_c:.3e})")

        t_confirmed = None
        normal = bias = signs = None
        d_prime = 1

        while t_confirmed is None and d_prime <= max_width:
            print("\n" + "-" * 40)
            print(f"[layer {layer_i}] trying d' = {d_prime}")
            print("-" * 40)

            try:
                _t = time.time()
                ok, forced_width = ensure_top_k_valid(state, d_prime)
                t_phase["phaseA"] += time.time() - _t
                if forced_width is not None:
                    t_confirmed = forced_width
                    normal = bias = signs = None
                    print(f"[layer {layer_i}] using forced width d_r={t_confirmed}")
                    break
                if not ok:
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: could not obtain "
                        f"{d_prime} valid clusters")

                _t = time.time()
                normal, bias = materialize_top_d_clusters(
                    state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                    known_T, layer_i, d_prime)

                if not decided_last:
                    # Refine first (column-cached per Phase A generation): the
                    # width test's reject threshold then only has to separate
                    # the refined parameter-error floor from the missing-neuron
                    # drift, not the much larger unrefined error.
                    normal_ref, bias_ref = refine_cache.refine_into(
                        layer_i, state.generation, known_T, normal, bias)
                    t_phase["refine"] += time.time() - _t
                    _t = time.time()
                    signs = try_solve_contractive_sign(
                        known_T, normal_ref, bias_ref, layer_i,
                        cluster_points_list=[state.points_of(j) for j in range(d_prime)])
                    t_phase["sign"] += time.time() - _t
                    if signs is None:
                        print(f"[layer {layer_i}] d'={d_prime}: sign recovery failed, reject this d'")
                        d_prime += 1
                        continue
                    print(f"[layer {layer_i}] d'={d_prime}: sign recovery succeeded, width confirmed")
                    t_confirmed = d_prime
                    break

                # Last hidden layer: the width scan uses the linear relation
                # test's residual ONLY (paper Sec. 7.2): fit f(X) =
                # A [y_{i,+}, y_{i,-}] + b by least squares; the residual
                # collapses iff d' >= d_n, so the first collapsing guess is
                # d_n. No rank gate: the design's column space is capped at
                # d_{n-1}+1+d' dimensions (structurally rank-deficient for an
                # expanding last hidden layer, d_n > d_{n-1}), and rank
                # deficiency only removes coefficient identifiability — it
                # never enlarges the column space, so it cannot fake a
                # collapse.
                # Overshoot gate (eval-only): width guesses are capped at
                # d_n+1; beyond that the scan is hopeless.
                if (do_quality_checks and layer_i < len(aligned_A)
                        and d_prime > aligned_A[layer_i].shape[1] + 1):
                    raise RuntimeError(
                        f"LHL scan overshot at layer {layer_i}: d'={d_prime} "
                        f"> true width + 1 = "
                        f"{aligned_A[layer_i].shape[1] + 1}; beyond the "
                        f"d_n+1 cap, aborting attack")
                _t = time.time()
                result = linear_relation_width_test(
                    known_T, normal, bias, output_dim, tau_res=tau_lhl_res)
                t_phase["sign"] += time.time() - _t
                if not result["ok"]:
                    print(f"[layer {layer_i}] d'={d_prime}: LHL linear-relation"
                          f" fit infeasible (res={result['residual']:.3e}), "
                          f"reject this d'")
                    d_prime += 1
                    continue
                _t = time.time()
                solve = last_hidden_layer_solve(
                    known_T, normal, bias,
                    [state.points_of(j) for j in range(d_prime)], output_dim)
                t_phase["sign"] += time.time() - _t
                if not solve["ok"]:
                    raise RuntimeError(
                        f"EC24 LHL sign recovery failed at layer {layer_i}, "
                        f"d'={d_prime} (res={solve['residual']:.3e}); "
                        f"aborting attack")
                signs = solve["signs"]
                print(f"[layer {layer_i}] DECISION: last hidden d_r={d_prime} "
                      f"(lhl res={result['residual']:.3e} at d'={d_prime})")
                t_confirmed = d_prime
                break
            except GatherMoreData:
                delta = cluster_count_increment(
                    max(d_prime - 1, 1), state.valid_ratio())
                state.gmd_added = getattr(state, "gmd_added", 0) + delta
                print(f"[layer {layer_i}] GatherMoreData at d'={d_prime}; "
                      f"increase budget by {delta} "
                      f"(added {state.gmd_added}/{EXTRA_BUDGET_ROUNDS * max(delta, 1)})")
                if state.gmd_added > EXTRA_BUDGET_ROUNDS * max(delta, 1):
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: GatherMoreData "
                        f"exceeded {EXTRA_BUDGET_ROUNDS}Δ budget increments")
                state.cluster_count += delta
                _t = time.time()
                state.recluster()
                t_phase["phaseA"] += time.time() - _t

        if t_confirmed is None:
            raise RuntimeError(
                f"Failed to confirm width of layer {layer_i}")

        if normal is None or signs is None or normal.shape[1] != t_confirmed:
            # Forced width: redo the width-specific solve at t_confirmed.
            _t = time.time()
            normal, bias = materialize_top_d_clusters(
                state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                known_T, layer_i, t_confirmed)
            if decided_last:
                result = linear_relation_width_test(
                    known_T, normal, bias, output_dim, tau_res=tau_lhl_res)
                t_phase["sign"] += time.time() - _t
                if result["residual"] > 10 * tau_lhl_res:
                    # A forced width whose LHL residual is far above the
                    # tolerance is the wrong width (typically: Phase A
                    # never found all neurons). Finalizing here would
                    # silently produce a bad model; fail explicitly.
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: LHL residual "
                        f"{result['residual']:.3e} far above {tau_lhl_res} "
                        f"at forced width {t_confirmed}; width likely wrong")
                if not result["ok"]:
                    print(f"[layer {layer_i}] WARNING: LHL residual "
                          f"{result['residual']:.3e} not below {tau_lhl_res} "
                          f"at forced width {t_confirmed}; continuing")
                solve = last_hidden_layer_solve(
                    known_T, normal, bias,
                    [state.points_of(j) for j in range(t_confirmed)],
                    output_dim)
                if not solve["ok"]:
                    raise RuntimeError(
                        f"EC24 LHL sign recovery failed at layer {layer_i}, "
                        f"forced width {t_confirmed} "
                        f"(res={solve['residual']:.3e}); aborting attack")
                signs = solve["signs"]
            else:
                normal_ref, bias_ref = refine_cache.refine_into(
                    layer_i, state.generation, known_T, normal, bias)
                t_phase["refine"] += time.time() - _t
                _t = time.time()
                signs = try_solve_contractive_sign(
                    known_T, normal_ref, bias_ref, layer_i,
                    cluster_points_list=[state.points_of(j) for j in range(t_confirmed)])
                t_phase["sign"] += time.time() - _t
                if signs is None:
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: sign recovery failed "
                        f"at forced width {t_confirmed}")
                print(f"[layer {layer_i}] d'={t_confirmed}: sign recovery succeeded "
                      f"at forced width")

        if decided_last:
            # Width and signs came from the LHL solve on the unrefined
            # candidates; refine the confirmed layer and transfer the signs
            # onto the refined columns before committing.
            _t = time.time()
            normal_ref, bias_ref = refine_cache.refine_into(
                layer_i, state.generation, known_T, normal, bias)
            signs_ref = signs_after_refine(normal, signs, normal_ref)
            t_phase["refine"] += time.time() - _t
            print("[STATS-TIME] layer %d: phaseA=%.1fs isLast=%.1fs "
                  "materialize+refine=%.1fs sign/lhl=%.1fs"
                  % (layer_i, t_phase["phaseA"], t_phase["isLast"],
                     t_phase["refine"], t_phase["sign"]))
            print("[STATS] layer %d decided as LAST hidden (width=%d): "
                  "layer_total=%.1fs layer_queries=%d"
                  % (layer_i, t_confirmed, time.time() - t_layer_start,
                     utils.query_count - q_layer_start))
            print("[STATS] total_time=%.1fs total_queries=%d"
                  % (time.time() - t_attack_start, utils.query_count))
            return _finalize_output_layer(
                extracted_A, extracted_B, recovered_widths,
                layer_i, normal_ref, bias_ref, signs_ref,
                output_dim, t_confirmed, 0.0,
                aligned_A, aligned_B, do_quality_checks)

        # Winning d': the sign test already ran on the refined columns, so the
        # refined layer and signs are final (signs_after_refine would be the
        # identity here).
        signs_ref = np.array(signs)
        _commit_hidden_layer(
            extracted_A, extracted_B, recovered_widths,
            layer_i, normal_ref, bias_ref, signs_ref, t_confirmed,
            aligned_A, aligned_B, do_quality_checks)
        print("[STATS-TIME] layer %d: phaseA=%.1fs isLast=%.1fs "
              "materialize+refine=%.1fs sign=%.1fs"
              % (layer_i, t_phase["phaseA"], t_phase["isLast"],
                 t_phase["refine"], t_phase["sign"]))
        print("[STATS] layer %d committed as hidden (width=%d): "
              "layer_total=%.1fs layer_queries=%d"
              % (layer_i, t_confirmed, time.time() - t_layer_start,
                 utils.query_count - q_layer_start))
        layer_i += 1

    raise RuntimeError(f"Exceeded max_depth={max_depth} without finding output layer")


def save_extraction(extracted_A, extracted_B, recovered_sizes, out_dir="tmp",
                    flavor="e2e"):
    import os
    os.makedirs(out_dir, exist_ok=True)
    # Distinct artifact names per structure-recovery attack flavor
    # (semi / e2e / fe2e) so the three attacks never overwrite each other;
    # the model seed keeps different instances of the same shape apart.
    tag = "%s-%s_%s" % (flavor, seed, "-".join(map(str, sizes)))
    path = f"{out_dir}/extracted-{tag}.pkl"
    print("SAVING", path)
    pickle.dump([extracted_A, extracted_B], open(path, "wb"))
    pickle.dump([__cheat_A, __cheat_B], open(f"{out_dir}/real-{tag}.pkl", "wb"))

    # Archive the recovered network in the release layout:
    # models/recovered_models/{seed}_{sizes}-{flavor}.pkl
    rec_dir = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
        "models", "recovered_models"))
    os.makedirs(rec_dir, exist_ok=True)
    rec_path = os.path.join(
        rec_dir, "%s_%s-%s.pkl" % (seed, "-".join(map(str, sizes)), flavor))
    pickle.dump([extracted_A, extracted_B], open(rec_path, "wb"))
    print("SAVING", rec_path)
    return path
