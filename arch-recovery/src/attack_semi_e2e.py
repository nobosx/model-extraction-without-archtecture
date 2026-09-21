"""
Semi-end-to-end unknown-architecture ReLU-FCN recovery attack.

Layer-by-layer black-box recovery with the already-recovered, refined prefix.
Phase A (critical-point collection, clustering, valid-cluster definition,
budget increments Δ tied to d' and the 20Δ cap, forced width on budget
exhaustion) is shared with the contractive and full end-to-end attacks
(PhaseAState in attack_unknown_arch).
The semi attack differs only in:

1. Signs: inner hidden layers take them from the aligned ground truth
   (match_signs_from_aligned); the last hidden layer recovers them black-box
   via the EC24 Last Hidden Layer solve (no sign cheat on that layer).

2. Last-hidden-layer judgment: c-stability (decide_is_last from the full
   end-to-end attack), once per layer right after Phase A — the output
   coefficient vector c of one neuron, estimated by second differences at
   several of its critical points, is identical across critical points iff
   the layer is the last hidden layer. Width judgment: exactly one probe
   per d' — linear_relation_width_test (paper Sec. 7.2: least-squares fit
   of the network output on the 2d' candidate outputs, on the unrefined
   materialized candidates; the first d' whose residual collapses —
   residual < tau_lhl_res — is d_n; the residual depends only on the
   design's column space, so a structurally rank-deficient fit
   (d_n > d_{n-1}) cannot fake a collapse and no rank gate is applied)
   when decided last — else probe_next_layer_weights (next-layer recovered
   weights; same width rule as the full end-to-end attack — the last row,
   corresponding to the extra guessed input, collapses to near zero once
   d' exceeds the true width, confirming d_i = d' - 1). At the accepted
   d' the last hidden layer's signs are recovered by the EC24 Last Hidden
   Layer solve (last_hidden_layer_solve: c_k by second differences, then
   least squares for the shared signs and the output bias).

3. Eval-only deep-cluster early abort (cheat): after every (re-)clustering
   each cluster is attributed to the true layer/neuron of its points. A
   deeper-layer cluster is legitimate only at the boundary d' = d_i + 1 as
   the last of the top d'; a deep cluster at any earlier rank means the
   attack cannot succeed, so it aborts early (do_quality_checks mode only).
   This is a god's-eye time saver ONLY: the deep-cluster information never
   feeds any attack decision (the attacker cheats on signs only).

Because d' = d_i + 1 may materialize a pseudo neuron that cannot be refined,
the scan phase does NOT refine candidates. Once the width t is confirmed, the
top-t candidate is re-materialized from the current clustering, refined, and
the signs are updated on the refined weights: re-derived from the aligned
ground truth for inner hidden layers, transferred from the LHL-solve signs
(signs_after_refine) for the last hidden layer (refinement re-normalizes the
orientation).
"""
import numpy as np
import gc
import time

import src.utils as utils
from src.utils import KnownT, clear_saved_queries, GatherMoreData
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
from src.probe_next_layer import (
    probe_next_layer_weights, last_row_relative_norm)
from src.layer_recovery_unknown_arch import materialize_top_d_clusters
from src.refine_precision import improve_layer_precision
from src.last_hidden_layer import (
    linear_relation_width_test, last_hidden_layer_solve, TAU_LHL_RES,
)
from src.attack_unknown_arch import (
    MAX_WIDTH, MAX_DEPTH,
    PhaseAState, collect_until_first_valid, ensure_top_k_valid,
    signs_after_refine, _commit_hidden_layer, _finalize_output_layer)
from src.attack_full_e2e import TAU_ZERO_ROW, decide_is_last
from src.phaseA_cache import load_phaseA, save_phaseA


def _release_temps_before_refine():
    """
    Free scan-phase caches that refine does not need.
    Callers should also assign Phase-A locals to None after calling this.
    """
    clear_saved_queries()
    gc.collect()
    try:
        import jax
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()
    except Exception:
        pass

# Critical-point budget per next-layer clustering probe.
PROBE_COUNT = 200


def _cluster_owner_tag(state, rank):
    """Eval-only: attribute a cluster to its true (layer, neuron) owners via
    the ground-truth model (logging only, never used for decisions)."""
    import src.utils as utils
    from collections import Counter
    cnt = Counter()
    for idx in list(state.clusters[rank])[:6]:
        x = np.asarray(state.all_criticals[idx], dtype=np.float64).reshape(1, -1)
        layers = utils._cheat_get_inner_layers(x)
        best = (None, None, np.inf)
        for li, z in enumerate(layers):
            j = int(np.argmin(np.abs(z)))
            if abs(z[0, j]) < best[2]:
                best = (li, j, abs(z[0, j]))
        cnt[(best[0], best[1])] += 1
    return ",".join(f"L{li}n{j}x{n}" for (li, j), n in cnt.most_common(3))


def report_cluster_owners(state, layer_i):
    """
    Eval-only (cheat): print the true (layer, neuron) owners of every cluster
    after a (re-)clustering, and return deep_flags: deep_flags[j] is True iff
    the majority of cluster j's sampled points belong to a layer deeper than
    layer_i. A deep cluster is only legitimate at the cluster boundary
    d' = d_i + 1 as the last of the top d'; anywhere earlier it makes the
    attack hopeless (the caller aborts early in eval mode).
    """
    import src.utils as utils
    from collections import Counter
    deep_flags = []
    print(f"[eval] layer {layer_i} cluster owners (gen {state.generation}):")
    for rank in range(len(state.clusters)):
        cnt = Counter()
        for idx in list(state.clusters[rank])[:6]:
            x = np.asarray(state.all_criticals[idx], dtype=np.float64).reshape(1, -1)
            layers = utils._cheat_get_inner_layers(x)
            best = (None, None, np.inf)
            for li, z in enumerate(layers):
                j = int(np.argmin(np.abs(z)))
                if abs(z[0, j]) < best[2]:
                    best = (li, j, abs(z[0, j]))
            cnt[best[0]] += 1
        n_sampled = sum(cnt.values())
        deep_layer, deep_n = -1, 0
        for li, n in cnt.items():
            if li > layer_i and n > deep_n:
                deep_layer, deep_n = li, n
        is_deep = deep_n > n_sampled / 2
        deep_flags.append(is_deep)
        if is_deep:
            tag = _cluster_owner_tag(state, rank)
            print(f"  DEEP cluster rank {rank} size={len(state.clusters[rank])} "
                  f"[{tag}]")
    n_deep = sum(deep_flags)
    print(f"[eval] layer {layer_i}: {n_deep} deep clusters of "
          f"{len(state.clusters)}")
    return deep_flags


def match_signs_from_aligned(extracted_normal, aligned_A_layer):
    """
    Take one sign per candidate column from the aligned ground truth: match
    each extracted column to its best aligned-truth column (same matching as
    _check_quality_aligned) and return sign(ratio). Columns with no good match
    (pseudo neurons when d' > d_i) get an arbitrary sign; they do not affect
    the next-layer last-row width judgment.
    """
    signs = []
    if extracted_normal.shape[0] != aligned_A_layer.shape[0]:
        raise RuntimeError(
            f"match_signs_from_aligned: shape mismatch "
            f"({extracted_normal.shape} vs aligned {aligned_A_layer.shape}); "
            f"the committed width of an earlier layer is wrong")
    for i in range(extracted_normal.shape[1]):
        best_err, best_ratio = np.inf, 1.0
        for j in range(aligned_A_layer.shape[1]):
            ratio = np.median(aligned_A_layer[:, j] / extracted_normal[:, i])
            err = (np.sum((aligned_A_layer[:, j] - ratio * extracted_normal[:, i]) ** 2)
                   / np.sum(aligned_A_layer[:, j] ** 2))
            if err < best_err:
                best_err, best_ratio = err, ratio
        signs.append(1 if best_ratio >= 0 else -1)
    return signs


def run_semi_e2e_attack(output_dim=None,
                        max_width=MAX_WIDTH,
                        max_depth=MAX_DEPTH,
                        tau_lhl_res=TAU_LHL_RES,
                        tau_zero_row=TAU_ZERO_ROW,
                        do_quality_checks=True):
    """
    Run the semi-end-to-end unknown-architecture ReLU-FCN recovery attack.

    Per layer: Phase A (shared with the full end-to-end attack) collects and
    clusters critical points of the current layer under the recovered prefix;
    decide_is_last (c-stability, once per layer) then decides whether the
    layer is the last hidden layer, and the scan tries d' = 1, 2, .... For
    each d' the top-d' clusters are materialized (no refinement). On the last
    hidden layer the width comes from the linear relation test's residual
    (linear_relation_width_test, paper Sec. 7.2, same black-box criterion as
    the full end-to-end attack — no sign cheat on this layer): the first d'
    whose least-squares residual collapses (< tau_lhl_res) is d_n; no rank
    gate (a structurally rank-deficient fit on an expanding last hidden layer
    cannot fake a collapse). At the accepted d' the signs come from the EC24
    Last Hidden Layer solve (last_hidden_layer_solve), also fully black-box.
    On an
    inner hidden layer the
    candidate is signed from the aligned ground truth into known_T_try and
    the next-layer recovered weights judge the width (same rule as the full
    end-to-end attack): the last row of W_next collapses once d' exceeds the
    true width, confirming d_i = d' - 1. If the Phase A budget is exhausted
    before d' can be materialized, the remaining valid-cluster count v = d'-1
    is forced as the width (same rule as the full end-to-end attack). The
    confirmed candidate is then refined and re-signed (from the aligned
    ground truth for inner layers; transferred from the LHL-solve signs via
    signs_after_refine for the last hidden layer) and committed (or, for the
    last hidden layer, the output layer is fitted and the attack returns).

    Evaluation mode: output_dim defaults to sizes[-1]; the aligned ground truth
    is used both for sign-taking on inner hidden layers (by design,
    semi-black-box) and quality checks. Widths/depth decisions never read
    sizes[1:-1].
    """
    if output_dim is None:
        output_dim = sizes[-1]

    extracted_A, extracted_B = [], []
    recovered_widths = []  # d1, d2, ... (hidden widths only)
    layer_i = 0

    # Ground truth re-expressed in the extracted basis (permutation + positive
    # scaling tracked per committed layer). Used for sign-taking and eval.
    aligned_A = [np.array(a, copy=True) for a in __cheat_A]
    aligned_B = [np.array(b, copy=True) for b in __cheat_B]

    print("=" * 60)
    print("Unknown-architecture ReLU-FCN semi-end-to-end attack")
    print(f"Known: d0={DIM}, dout={output_dim}; tau_lhl_res={tau_lhl_res}, "
          f"tau_zero_row={tau_zero_row}")
    print("=" * 60)

    reusable_points = []  # warm start for the next layer's Phase A (probe points)

    while layer_i < max_depth:
        layer_t0 = time.time()
        layer_q0 = utils.query_count
        known_T = KnownT(extracted_A, extracted_B)
        print("\n" + "#" * 60)
        print(f"# Recovering weight layer i={layer_i} (A_{layer_i}: -> d_{layer_i+1})")
        print("#" * 60)

        # Phase A (shared PhaseAState): collect critical points and cluster
        # until the first cluster is valid, then guarantee the top-d' clusters
        # valid on demand (budget increments tied to d', 20Δ cap, forced
        # width on exhaustion).
        state = PhaseAState(layer_i, known_T, reusable_points)
        # Warm start from the persistent Phase A cache (same network only):
        # layer 0 reuses points AND ratios (empty prefix); deeper layers reuse
        # ratios only when the recovered prefix is bit-identical, otherwise
        # only the critical-point stream is replayed (ratios recomputed).
        cached_points, cached_ratio_points = load_phaseA(layer_i, known_T)
        if cached_points:
            state.point_list = list(cached_points) + state.point_list
            state.cached = list(cached_ratio_points)
        collect_until_first_valid(state)
        t_phaseA = time.time()
        print(f"[STATS] layer {layer_i}: Phase A (critical points + first "
              f"valid cluster) took {t_phaseA-layer_t0:.1f}s")

        # Last-hidden-layer decision, once per layer (same mechanism as the
        # full end-to-end attack): c-stability on the largest valid clusters.
        decided_last, rel_c = decide_is_last(state, known_T)
        t_decide = time.time()
        print(f"[STATS] layer {layer_i}: is_last decision (c-stability) took "
              f"{t_decide-t_phaseA:.1f}s -> is_last={decided_last} "
              f"(relative c={rel_c:.3e})")
        # Eval-only (cheat): attribute every cluster to the true layer/neuron
        # of its points and mark deeper-layer clusters. Recomputed whenever
        # the clustering changes. A deep cluster is only legitimate at the
        # cluster boundary d'=d_i+1 as the LAST of the top d'; a deep cluster
        # anywhere earlier means the attack cannot succeed -> abort early.
        deep_flags = []
        tracked_generation = -1

        probe_pool = []  # next-layer critical points reused across d' guesses
        next_layer_full_rank_count = 0
        next_layer_lack_of_rank_count = 0
        t_confirmed = None
        normal_t = bias_t = None
        signs_lhl = None   # LHL-solve signs at the confirmed width (last layer)
        d_prime = 1

        while t_confirmed is None and d_prime <= max_width:
            print("\n" + "-" * 40)
            print(f"[layer {layer_i}] trying d' = {d_prime}")
            print("-" * 40)

            # Original scheme: clusters still containing NaN once the 20Δ
            # incremental budget is exhausted are dropped by
            # ensure_top_k_valid; no NaN repair is attempted.
            ok, forced_width = ensure_top_k_valid(state, d_prime,
                                                  strict=False)
            if not ok and forced_width is not None:
                # The exhausted valid count does not match the ascending-scan
                # invariant.
                raise RuntimeError(
                    f"Failed to recover layer {layer_i}: after dropping "
                    f"invalid clusters expected v=d'-1={d_prime - 1}, "
                    f"got v={forced_width} while requesting d'={d_prime}")
            if not ok:
                raise RuntimeError(
                    f"Failed to recover layer {layer_i}: could not obtain "
                    f"{d_prime} valid clusters")
            if do_quality_checks and state.generation != tracked_generation:
                deep_flags = report_cluster_owners(state, layer_i)
                tracked_generation = state.generation
            if do_quality_checks and not forced_width:
                # Eval-only early abort (cheat): a deep cluster inside the top
                # d' is legitimate only at the boundary, i.e. at the LAST rank
                # when d' = d_true + 1. Anything else means the attack cannot
                # succeed (wrong width would be committed), so abort early.
                d_true = aligned_A[layer_i].shape[1]
                for r in range(min(d_prime, len(deep_flags))):
                    if deep_flags[r] and not (r == d_prime - 1
                                              and d_prime == d_true + 1):
                        raise RuntimeError(
                            f"[eval] layer {layer_i}: deep cluster at rank {r} "
                            f"inside top d'={d_prime} (legitimate only at rank "
                            f"{d_true} of d'={d_true + 1}); attack hopeless, "
                            f"abort early")
            if forced_width is not None:
                # Phase A budget exhausted: only v = d'-1 valid clusters
                # remain; force the width to v (same rule as the full
                # end-to-end attack).
                t_confirmed = forced_width
                break

            try:
                normal, bias = materialize_top_d_clusters(
                    state.clusters, state.ratios, state.all_criticals,
                    state.all_ratios, known_T, layer_i, d_prime)
            except GatherMoreData:
                if layer_i == 0 and d_prime > len(state.clusters):
                    # Cluster boundary: fewer clusters than d' remain (the
                    # ascending scan guarantees the count is d'-1 when the
                    # width is exactly the number of available clusters;
                    # anything else means missing neurons).
                    v = len(state.clusters)
                    if v != d_prime - 1:
                        raise RuntimeError(
                            f"Failed to recover layer {layer_i}: "
                            f"cluster ranking has {v} clusters at "
                            f"d'={d_prime}, expected {d_prime - 1}")
                    t_confirmed = v
                    print(f"[layer {layer_i}] DECISION: width d_r={v} "
                          f"(cluster boundary at d'={d_prime})")
                    break
                raise

            if decided_last:
                # Decided last hidden (c-stability): the width scan uses the
                # linear relation test's residual ONLY (no rank gate — on an
                # expanding last hidden layer the fit is structurally
                # rank-deficient, which never fakes a collapse since the
                # residual depends only on the design's column space). At
                # the accepted d' the signs come from the EC24 Last Hidden
                # Layer solve (c_k by second differences at the cluster
                # critical points, then least squares for the shared signs
                # and the output bias).
                # Overshoot gate (eval-only): width guesses are capped at
                # d_n+1 (reaching d_n+1 only rescues a borderline rejection
                # at d_n); beyond that the scan is hopeless.
                if (do_quality_checks and layer_i < len(aligned_A)
                        and d_prime > aligned_A[layer_i].shape[1] + 1):
                    raise RuntimeError(
                        f"LHL scan overshot at layer {layer_i}: d'={d_prime} "
                        f"> true width + 1 = "
                        f"{aligned_A[layer_i].shape[1] + 1}; beyond the "
                        f"d_n+1 cap, aborting attack")
                result = linear_relation_width_test(
                    known_T, normal, bias, output_dim, tau_res=tau_lhl_res)
                if not result["ok"]:
                    print(f"[layer {layer_i}] d'={d_prime}: LHL linear-relation"
                          f" fit infeasible (res={result['residual']:.3e}), "
                          f"reject this d'")
                    d_prime += 1
                    continue
                solve = last_hidden_layer_solve(
                    known_T, normal, bias,
                    [state.points_of(j) for j in range(d_prime)], output_dim)
                if not solve["ok"]:
                    raise RuntimeError(
                        f"EC24 LHL sign recovery failed at layer {layer_i}, "
                        f"d'={d_prime} (res={solve['residual']:.3e}); "
                        f"aborting attack")
                signs_lhl = solve["signs"]
                print(f"[layer {layer_i}] DECISION: last hidden d_r={d_prime} "
                      f"(lhl res={result['residual']:.3e} at d'={d_prime})")
                t_confirmed = d_prime
                normal_t, bias_t = normal, bias
                break

            # Inner hidden layer: signs from the aligned ground truth (no
            # sign recovery), then width judgment via the next-layer
            # recovered weights — the same rule as the full end-to-end
            # attack. The last row of W_next corresponds to the extra guessed
            # input: once d' exceeds the true width, that input is a pseudo
            # neuron with no contribution to the next layer, so its relative
            # norm collapses and d_i = d' - 1 is confirmed.
            signs = np.array(match_signs_from_aligned(normal, aligned_A[layer_i]))
            known_T_try = known_T.extend_by(normal * signs[np.newaxis, :],
                                            bias * signs)
            W_next, reusable_state = probe_next_layer_weights(
                known_T_try, layer_i + 1, PROBE_COUNT,
                critical_pool=probe_pool)
            probe_pool = reusable_state["critical_points"]
            next_layer_full_rank_count += reusable_state["full_rank_count"]
            next_layer_lack_of_rank_count += reusable_state["lack_of_rank_count"]
            rho = last_row_relative_norm(W_next)
            print(f"[layer {layer_i}] d'={d_prime} next-layer last-row "
                  f"rho={rho:.3e}")

            if d_prime >= 2 and rho <= tau_zero_row:
                # Same width rule as the full end-to-end attack: rho collapse
                # confirms d_i = d' - 1 immediately. (Known limitation: a real
                # neuron that is nearly inactive at the next layer's critical
                # points also yields a near-zero last row, i.e. a spurious
                # collapse before the true boundary is possible.)
                t = d_prime - 1
                print(f"[layer {layer_i}] DECISION: width confirmed d_i={t} "
                      f"(rho at d'={d_prime} <= {tau_zero_row})")
                t_confirmed = t
                # Re-materialize only the t real neurons (the pseudo neuron
                # at d'=t+1 cannot be refined).
                normal_t, bias_t = materialize_top_d_clusters(
                    state.clusters, state.ratios, state.all_criticals,
                    state.all_ratios, known_T, layer_i, t)
                break

            d_prime += 1

        if t_confirmed is None:
            raise RuntimeError(
                f"Failed to confirm width of layer {layer_i} "
                f"(scanned d' up to {max_width})")

        t_scan = time.time()
        print(f"[STATS] layer {layer_i}: width scan (d' probes) took "
              f"{t_scan-t_decide:.1f}s")
        next_layer_rank_attempts = (next_layer_full_rank_count +
                                    next_layer_lack_of_rank_count)
        if next_layer_rank_attempts:
            next_layer_full_rank_rate = (next_layer_full_rank_count /
                                         next_layer_rank_attempts)
            print(f"[RANK-STATS] layer {layer_i}: next-layer ratio "
                  f"full_rank={next_layer_full_rank_count} "
                  f"lack_of_rank={next_layer_lack_of_rank_count} "
                  f"full_rank_rate={next_layer_full_rank_rate:.6f} "
                  f"(summed across d' guesses)")

        # Persist this layer's Phase A for fast reruns on the same network.
        save_phaseA(layer_i, known_T, state)

        # Refine the confirmed candidate, then update the signs on the refined
        # weights (refinement re-normalizes the orientation, so the
        # pre-refinement signs cannot be reused).
        if normal_t is None or normal_t.shape[1] != t_confirmed:
            normal_t, bias_t = materialize_top_d_clusters(
                state.clusters, state.ratios, state.all_criticals,
                state.all_ratios, known_T, layer_i, t_confirmed)
        if decided_last and signs_lhl is None:
            # Forced / cluster-boundary width on a decided-last layer: the
            # width scan has not confirmed d' here. Sanity-check the forced
            # width with the residual, then recover the signs via the EC24
            # Last Hidden Layer solve.
            result = linear_relation_width_test(
                known_T, normal_t, bias_t, output_dim, tau_res=tau_lhl_res)
            if result["residual"] > 10 * tau_lhl_res:
                # A forced width whose LHL residual is far above the
                # tolerance is the wrong width (typically: Phase A never
                # found all neurons). Finalizing here would silently
                # produce a bad model; fail explicitly.
                raise RuntimeError(
                    f"Failed to recover layer {layer_i}: LHL residual "
                    f"{result['residual']:.3e} far above {tau_lhl_res} "
                    f"at forced width {t_confirmed}; width likely wrong")
            if not result["ok"]:
                print(f"[layer {layer_i}] WARNING: LHL residual "
                      f"{result['residual']:.3e} not below {tau_lhl_res} "
                      f"at forced width {t_confirmed}; continuing")
            solve = last_hidden_layer_solve(
                known_T, normal_t, bias_t,
                [state.points_of(j) for j in range(t_confirmed)], output_dim)
            if not solve["ok"]:
                raise RuntimeError(
                    f"EC24 LHL sign recovery failed at layer {layer_i}, "
                    f"forced width {t_confirmed} "
                    f"(res={solve['residual']:.3e}); aborting attack")
            signs_lhl = solve["signs"]
        state = None
        _release_temps_before_refine()
        print(f"[layer {layer_i}] refine at d_r={t_confirmed}")
        normal_ref, bias_ref = improve_layer_precision(
            layer_i, known_T, normal_t, bias_t)
        t_refine = time.time()
        print(f"[STATS] layer {layer_i}: precision refinement took "
              f"{t_refine-t_scan:.1f}s")
        if decided_last:
            # Signs came from the LHL solve on the unrefined candidate;
            # transfer them onto the refined columns.
            signs_ref = signs_after_refine(normal_t, signs_lhl, normal_ref)
        else:
            signs_ref = np.array(
                match_signs_from_aligned(normal_ref, aligned_A[layer_i]))

        if decided_last:
            print(f"[STATS] layer {layer_i}: total {time.time()-layer_t0:.1f}s, "
                  f"queries in layer {utils.query_count-layer_q0} "
                  f"(cumulative {utils.query_count})")
            return _finalize_output_layer(
                extracted_A, extracted_B, recovered_widths,
                layer_i, normal_ref, bias_ref, signs_ref,
                output_dim, t_confirmed, 0.0,
                aligned_A, aligned_B, do_quality_checks)

        # Inner hidden layer (rho-confirmed or forced width): commit and
        # continue. The layer is known not to be the last hidden layer
        # (c-stability decision), so no output probe is needed.
        _commit_hidden_layer(
            extracted_A, extracted_B, recovered_widths,
            layer_i, normal_ref, bias_ref, signs_ref, t_confirmed,
            aligned_A, aligned_B, do_quality_checks)
        print(f"[STATS] layer {layer_i}: total {time.time()-layer_t0:.1f}s, "
              f"queries in layer {utils.query_count-layer_q0} "
              f"(cumulative {utils.query_count})")

        # Warm start the next layer's Phase A with the probe points (collected
        # under the d' candidate prefixes; ratios are recomputed anyway).
        reusable_points = probe_pool
        layer_i += 1

    raise RuntimeError(f"Exceeded max_depth={max_depth} without finding output layer")
