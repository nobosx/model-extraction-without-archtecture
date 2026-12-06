"""
Apply a toggleable width-search acceleration patch (SEARCH_MODE=linear|accel)
to a copied repository workspace without modifying the baseline files.

This is a practical search speedup that leaves our width-recovery criteria
and 1e-5 decision thresholds unchanged.

When SEARCH_MODE=linear (default):
  - Executes the EXACT original linear scan (d' = 1, 2, ...) for both
    Signature-based (-fe2e) and Sign-based (-e2e) routes, adding only
    passive [SEARCH-STATS] logging.

When SEARCH_MODE=accel:
  - Signature-based route (attack_full_e2e.py + probe_next_layer.py):
      * Internal hidden layer: initialize from Phase-A valid cluster count
        v_cur, compute per-row relative norms row_relative_norms(W_next),
        apply single-step zero-suffix deduction (d_hat = d' - ell) on
        over-guesses, jump to updated v_cur on under-guesses (growing Phase A
        only via ensure_top_k_valid(state, lo+1) so zero Phase-A queries are
        wasted), and binary-search down on rank saturation or non-contiguous
        zero rows.
      * Last hidden layer: initialize from v_cur and binary-search the
        monotone linear_relation_width_test.
  - Sign-based route (attack_unknown_arch.py + sign_recovery.py):
      * Internal hidden layer: initialize from min(v_cur, d_prev), enable
        early exit in try_solve_contractive_sign on the first failing neuron
        (m > tol, mathematically equivalent to M_k(d') > tol), detect
        over-guesses via the paper's equality pattern (both-zero pseudo
        neurons or LP infeasibility) and jump/binary-search directly to the
        exact width.
      * Last hidden layer: initialize from v_cur and binary-search the
        monotone linear_relation_width_test.

Also supports OUTPUT_FLAVOR_SUFFIX env var in save_extraction so linear and
accel artifacts never overwrite each other.
"""
import os
import sys

if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
    print("Usage: python apply_search_patch.py <target_workspace_copy>")
    sys.exit(0 if len(sys.argv) == 2 else 1)

ROOT = os.path.abspath(sys.argv[1])
SRC = os.path.join(ROOT, "arch-recovery", "src")
if not os.path.isdir(SRC):
    raise FileNotFoundError(f"Expected arch-recovery/src inside target workspace: {SRC}")


# =====================================================================
# 1. probe_next_layer.py: add row_relative_norms(W)
# =====================================================================
pnl_path = os.path.join(SRC, "probe_next_layer.py")
pnl_src = open(pnl_path, "r").read()

old_pnl = """    if not col_norms:
        return np.inf
    return float(np.linalg.norm(finite_last) / max(float(np.mean(col_norms)), 1e-30))


def probe_next_layer_weights("""

new_pnl = """    if not col_norms:
        return np.inf
    return float(np.linalg.norm(finite_last) / max(float(np.mean(col_norms)), 1e-30))


def row_relative_norms(W):
    \"\"\"
    Per-row relative norm rho[r] = ||W[r, :]||_2 / mean_j ||W[:, j]||_2
    using the exact same NaN-free column priority as last_row_relative_norm(W).

    Returns (rhos, n_nan_free) with rhos[-1] == last_row_relative_norm(W).
    \"\"\"
    if W is None:
        return np.array([], dtype=np.float64), 0
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[0] == 0:
        return np.array([], dtype=np.float64), 0
    d_in = W.shape[0]
    if W.shape[1] == 0:
        return np.full(d_in, np.inf, dtype=np.float64), 0
    nan_free = [j for j in range(W.shape[1]) if np.all(np.isfinite(W[:, j]))]
    if nan_free:
        Wf = W[:, nan_free]
        mean_col = float(np.mean(np.linalg.norm(Wf, axis=0)))
        if mean_col <= 1e-30:
            return np.full(d_in, np.inf, dtype=np.float64), len(nan_free)
        rhos = np.linalg.norm(Wf, axis=1) / mean_col
        return rhos.astype(np.float64), len(nan_free)
    col_norms = []
    for j in range(W.shape[1]):
        v = W[:, j][np.isfinite(W[:, j])]
        if v.size:
            col_norms.append(float(np.linalg.norm(v)))
    if not col_norms:
        return np.full(d_in, np.inf, dtype=np.float64), 0
    denom = max(float(np.mean(col_norms)), 1e-30)
    rhos = np.full(d_in, np.inf, dtype=np.float64)
    for r in range(d_in):
        fr = W[r, :][np.isfinite(W[r, :])]
        if fr.size > 0:
            rhos[r] = float(np.linalg.norm(fr) / denom)
    return rhos, 0


def probe_next_layer_weights("""

assert old_pnl in pnl_src, "Target block not found in probe_next_layer.py"
open(pnl_path, "w").write(pnl_src.replace(old_pnl, new_pnl, 1))
print("[OK] Patched probe_next_layer.py")


# =====================================================================
# 2. sign_recovery.py: optional early_exit & return_detail in
#    try_solve_contractive_sign (100% backward compatible when False)
# =====================================================================
sr_path = os.path.join(SRC, "sign_recovery.py")
sr_src = open(sr_path, "r").read()

old_sr_sig = """def try_solve_contractive_sign(known_T, weight, bias, LAYER,
                               cluster_points_list=None):"""

new_sr_sig = """def try_solve_contractive_sign(known_T, weight, bias, LAYER,
                               cluster_points_list=None,
                               early_exit=False,
                               return_detail=False):"""

assert old_sr_sig in sr_src, "Signature not found in sign_recovery.py"
sr_src = sr_src.replace(old_sr_sig, new_sr_sig, 1)

old_sr_body = """    signs = []
    M = 0.0        # max m over all neurons of this width guess
    n_over = 0     # neurons with m > SIGN_REJECT_TOL

    for axis in range(neuron_num):"""

new_sr_body = """    signs = []
    M = 0.0        # max m over all neurons of this width guess
    n_over = 0     # neurons with m > SIGN_REJECT_TOL
    both_zero_indices = []
    n_tested = 0

    for axis in range(neuron_num):"""

assert old_sr_body in sr_src, "Loop header not found in sign_recovery.py"
sr_src = sr_src.replace(old_sr_body, new_sr_body, 1)

old_sr_tail = """        if got is None:
            print(f"try_solve_contractive_sign: neuron {axis} has no feasible "
                  f"(x, x+, x-) construction; rejecting guessed width "
                  f"{neuron_num}")
            return None
        x_ref, x_plus, x_minus, v = got

        # --- single three-query test (no early reject: every neuron of the
        # guess is tested, so M_k(d') = max m over all d' neurons is always
        # observable; the width verdict is taken after the full sweep) ---
        standard_out = run(x_ref)
        out_plus = run(x_plus)
        out_minus = run(x_minus)
        delta_plus = np.sum(np.abs(out_plus - standard_out))
        delta_minus = np.sum(np.abs(out_minus - standard_out))
        if delta_plus < delta_minus:
            metric, sign = delta_plus / v, -1
        else:
            metric, sign = delta_minus / v, 1
        verdict = "sign %+d" % sign if metric <= SIGN_REJECT_TOL \\
            else "m > tol"
        print(f"try_solve_contractive_sign: neuron {axis} [{method} v={v}] "
              f"|f(x+)-f(x)|={delta_plus:.3e} |f(x-)-f(x)|={delta_minus:.3e} "
              f"m={metric:.3e} -> {verdict}")
        M = max(M, metric)
        if metric > SIGN_REJECT_TOL:
            n_over += 1
        signs.append(sign)
    print(f"try_solve_contractive_sign: d'={neuron_num}: tested all "
          f"{neuron_num} neurons, M = {M:.3e} "
          f"({n_over} above tol {SIGN_REJECT_TOL:g})")
    if n_over > 0:
        print(f"try_solve_contractive_sign: rejecting guessed width "
              f"{neuron_num} (M > {SIGN_REJECT_TOL:g})")
        return None
    return signs"""

new_sr_tail = """        if got is None:
            print(f"try_solve_contractive_sign: neuron {axis} has no feasible "
                  f"(x, x+, x-) construction; rejecting guessed width "
                  f"{neuron_num}")
            if return_detail:
                return {
                    "status": "infeasible",
                    "signs": None,
                    "n_tested": n_tested,
                    "fail_axis": axis,
                    "n_both_zero": len(both_zero_indices),
                    "both_zero_indices": both_zero_indices,
                    "M": M,
                }
            return None
        x_ref, x_plus, x_minus, v = got

        # --- single three-query test ---
        standard_out = run(x_ref)
        out_plus = run(x_plus)
        out_minus = run(x_minus)
        delta_plus = np.sum(np.abs(out_plus - standard_out))
        delta_minus = np.sum(np.abs(out_minus - standard_out))
        if delta_plus < delta_minus:
            metric, max_metric, sign = delta_plus / v, delta_minus / v, -1
        else:
            metric, max_metric, sign = delta_minus / v, delta_plus / v, 1
        n_tested = axis + 1
        is_both_zero = (metric <= SIGN_REJECT_TOL and max_metric <= SIGN_REJECT_TOL)
        if is_both_zero:
            both_zero_indices.append(axis)
        verdict = ("both-zero" if is_both_zero
                   else ("sign %+d" % sign if metric <= SIGN_REJECT_TOL else "m > tol"))
        print(f"try_solve_contractive_sign: neuron {axis} [{method} v={v}] "
              f"|f(x+)-f(x)|={delta_plus:.3e} |f(x-)-f(x)|={delta_minus:.3e} "
              f"m={metric:.3e} -> {verdict}")
        M = max(M, metric)
        if metric > SIGN_REJECT_TOL:
            n_over += 1
            if early_exit:
                print(f"try_solve_contractive_sign: [early-exit] d'={neuron_num} "
                      f"rejected at neuron {axis} (m={metric:.3e} > {SIGN_REJECT_TOL:g})")
                if return_detail:
                    return {
                        "status": "under",
                        "signs": None,
                        "n_tested": n_tested,
                        "fail_axis": axis,
                        "n_both_zero": len(both_zero_indices),
                        "both_zero_indices": both_zero_indices,
                        "M": M,
                    }
                return None
        signs.append(sign)
    print(f"try_solve_contractive_sign: d'={neuron_num}: tested all "
          f"{neuron_num} neurons, M = {M:.3e} "
          f"({n_over} above tol {SIGN_REJECT_TOL:g}, both_zero={len(both_zero_indices)})")
    if n_over > 0:
        print(f"try_solve_contractive_sign: rejecting guessed width "
              f"{neuron_num} (M > {SIGN_REJECT_TOL:g})")
        if return_detail:
            return {
                "status": "under",
                "signs": None,
                "n_tested": n_tested,
                "fail_axis": None,
                "n_both_zero": len(both_zero_indices),
                "both_zero_indices": both_zero_indices,
                "M": M,
            }
        return None
    if return_detail:
        status = "over_both_zero" if len(both_zero_indices) > 0 else "exact"
        return {
            "status": status,
            "signs": signs,
            "n_tested": n_tested,
            "fail_axis": None,
            "n_both_zero": len(both_zero_indices),
            "both_zero_indices": both_zero_indices,
            "M": M,
        }
    return signs"""

assert old_sr_tail in sr_src, "Tail block not found in sign_recovery.py"
sr_src = sr_src.replace(old_sr_tail, new_sr_tail, 1)
open(sr_path, "w").write(sr_src)
print("[OK] Patched sign_recovery.py")


# =====================================================================
# 3. attack_unknown_arch.py: count_leading_valid, SEARCH_MODE=linear|accel,
#    OUTPUT_FLAVOR_SUFFIX, and [SEARCH-STATS]
# =====================================================================
aua_path = os.path.join(SRC, "attack_unknown_arch.py")
aua_src = open(aua_path, "r").read()

old_aua_imp = """import pickle
import time
import numpy as np"""

new_aua_imp = """import os
import pickle
import time
import numpy as np"""

assert old_aua_imp in aua_src, "Imports not found in attack_unknown_arch.py"
aua_src = aua_src.replace(old_aua_imp, new_aua_imp, 1)

old_aua_helper = """def collect_until_first_valid(state):"""

new_aua_helper = """def count_leading_valid(state):
    \"\"\"Largest k >= 0 such that the first k clusters in state are all valid.\"\"\"
    k = 0
    for comp, ratio in zip(state.clusters, state.ratios):
        if is_valid_cluster(ratio, comp):
            k += 1
        else:
            break
    return k


def collect_until_first_valid(state):"""

assert old_aua_helper in aua_src, "collect_until_first_valid not found in attack_unknown_arch.py"
aua_src = aua_src.replace(old_aua_helper, new_aua_helper, 1)

old_aua_loop = """        t_confirmed = None
        normal = bias = signs = None
        d_prime = 1

        while t_confirmed is None and d_prime <= max_width:
            print("\\n" + "-" * 40)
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
                t_phase["phaseA"] += time.time() - _t"""

new_aua_loop = """        search_mode = os.environ.get("SEARCH_MODE", "linear").strip().lower()
        t_confirmed = None
        normal = bias = signs = None
        normal_ref = bias_ref = None
        guesses_tried = []
        total_neurons_tested = 0

        if search_mode == "linear":
            d_prime = 1
            while t_confirmed is None and d_prime <= max_width:
                print("\\n" + "-" * 40)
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
                        normal_ref, bias_ref = refine_cache.refine_into(
                            layer_i, state.generation, known_T, normal, bias)
                        t_phase["refine"] += time.time() - _t
                        _t = time.time()
                        guesses_tried.append(d_prime)
                        total_neurons_tested += d_prime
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

                    if (do_quality_checks and layer_i < len(aligned_A)
                            and d_prime > aligned_A[layer_i].shape[1] + 1):
                        raise RuntimeError(
                            f"LHL scan overshot at layer {layer_i}: d'={d_prime} "
                            f"> true width + 1 = "
                            f"{aligned_A[layer_i].shape[1] + 1}; beyond the "
                            f"d_n+1 cap, aborting attack")
                    _t = time.time()
                    guesses_tried.append(d_prime)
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
        else:
            # SEARCH_MODE=accel: clustering-based initialization + binary search
            # (+ early-exit & equality-pattern over-guess detection for inner layers)
            d_prev = DIM if layer_i == 0 else extracted_A[layer_i - 1].shape[1]
            d_cap = max_width if decided_last else min(max_width, d_prev)
            lo = 0
            hi = None
            hi_signs = None
            req_k = 1
            cap_grow_rounds = 0
            lhl_extra_retries = 0
            v_init = count_leading_valid(state)
            d_prime = min(d_cap, max(1, v_init))
            print(f"[layer {layer_i}] [accel] init v_cur={v_init}, d_cap={d_cap}, start d'={d_prime}")

            while t_confirmed is None and 1 <= d_prime <= d_cap:
                print("\\n" + "-" * 40)
                print(f"[layer {layer_i}] [accel] trying d' = {d_prime} (lo={lo}, hi={hi})")
                print("-" * 40)

                try:
                    gen_before = state.generation
                    _t = time.time()
                    if hi is None and d_prime > count_leading_valid(state):
                        if decided_last:
                            n_big = sum(1 for c in state.clusters if len(c) >= 3)
                            ask_k = max(1, lo + 1, req_k)
                            if n_big > ask_k:
                                ask_k = min(d_cap, n_big, max(ask_k, 2 * max(lo, 1)))
                            ok, forced_width = ensure_top_k_valid(state, ask_k, strict=False)
                            t_phase["phaseA"] += time.time() - _t
                            if forced_width is not None:
                                if forced_width > lo:
                                    # Still made progress (e.g. dropped 1 invalid cluster leaving v > lo)
                                    d_prime = min(d_cap, forced_width)
                                    print(f"[layer {layer_i}] [accel] LHL partial valid v={forced_width} > lo={lo} -> try d'={d_prime}")
                                elif lhl_extra_retries < 2:
                                    lhl_extra_retries += 1
                                    delta = cluster_count_increment(max(ask_k, 1), state.valid_ratio())
                                    state.cluster_count += delta
                                    _t2 = time.time()
                                    state.recluster()
                                    t_phase["phaseA"] += time.time() - _t2
                                    d_prime = min(d_cap, max(ask_k, count_leading_valid(state)))
                                    print(f"[layer {layer_i}] [accel] LHL extra budget retry {lhl_extra_retries}/2 (budget={state.cluster_count}, next d'={d_prime})")
                                    continue
                                else:
                                    t_confirmed = forced_width
                                    normal = bias = signs = None
                                    print(f"[layer {layer_i}] [accel] using forced width d_r={t_confirmed}")
                                    break
                            elif not ok:
                                raise RuntimeError(
                                    f"Failed to recover layer {layer_i}: could not obtain "
                                    f"{ask_k} valid clusters")
                            if state.generation != gen_before and forced_width is None:
                                lo = 0
                                hi = None
                                hi_signs = None
                                v_new = count_leading_valid(state)
                                d_prime = min(d_cap, max(ask_k, v_new))
                                print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")
                        else:
                            ask_k = max(1, lo + 1, req_k)
                            if ask_k > d_cap:
                                break
                            ok, forced_width = ensure_top_k_valid(state, ask_k)
                            t_phase["phaseA"] += time.time() - _t
                            if forced_width is not None:
                                t_confirmed = forced_width
                                normal = bias = signs = None
                                print(f"[layer {layer_i}] [accel] using forced width d_r={t_confirmed}")
                                break
                            if not ok:
                                raise RuntimeError(
                                    f"Failed to recover layer {layer_i}: could not obtain "
                                    f"{d_prime} valid clusters")
                            if state.generation != gen_before:
                                lo = 0
                                hi = None
                                hi_signs = None
                                v_new = count_leading_valid(state)
                                d_prime = min(d_cap, max(req_k, v_new))
                                print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")
                    else:
                        ok, forced_width = ensure_top_k_valid(state, d_prime)
                        t_phase["phaseA"] += time.time() - _t
                        if forced_width is not None:
                            t_confirmed = forced_width
                            normal = bias = signs = None
                            print(f"[layer {layer_i}] [accel] using forced width d_r={t_confirmed}")
                            break
                        if not ok:
                            raise RuntimeError(
                                f"Failed to recover layer {layer_i}: could not obtain "
                                f"{d_prime} valid clusters")
                        if state.generation != gen_before:
                            lo = 0
                            hi = None
                            hi_signs = None
                            v_new = count_leading_valid(state)
                            d_prime = min(d_cap, max(req_k, v_new))
                            print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")

                    _t = time.time()
                    normal, bias = materialize_top_d_clusters(
                        state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                        known_T, layer_i, d_prime)

                    if not decided_last:
                        normal_ref, bias_ref = refine_cache.refine_into(
                            layer_i, state.generation, known_T, normal, bias)
                        t_phase["refine"] += time.time() - _t
                        _t = time.time()
                        detail = try_solve_contractive_sign(
                            known_T, normal_ref, bias_ref, layer_i,
                            cluster_points_list=[state.points_of(j) for j in range(d_prime)],
                            early_exit=True, return_detail=True)
                        t_phase["sign"] += time.time() - _t
                        guesses_tried.append(d_prime)
                        total_neurons_tested += int(detail["n_tested"])
                        st = detail["status"]

                        if st == "exact":
                            signs = detail["signs"]
                            t_confirmed = d_prime
                            print(f"[layer {layer_i}] [accel] d'={d_prime}: exact sign match, width confirmed")
                            break

                        if st == "over_both_zero":
                            if lo + 1 == d_prime:
                                signs = detail["signs"]
                                t_confirmed = d_prime
                                print(f"[layer {layer_i}] [accel] d'={d_prime}: confirmed at lo+1 boundary")
                                break
                            hi = d_prime
                            hi_signs = detail["signs"]
                            d_jump = d_prime - int(detail["n_both_zero"])
                            if lo < d_jump < hi:
                                d_prime = d_jump
                            else:
                                d_prime = (lo + hi) // 2
                            print(f"[layer {layer_i}] [accel] over_both_zero (n_bz={detail['n_both_zero']}) -> next d'={d_prime}")
                            continue

                        if st == "infeasible":
                            fail_ax = detail["fail_axis"]
                            if d_prime > lo + 1:
                                hi = d_prime if hi is None else min(hi, d_prime)
                                hi_signs = None
                                if fail_ax is not None and lo < fail_ax < hi:
                                    d_prime = fail_ax
                                else:
                                    d_prime = (lo + hi) // 2
                                print(f"[layer {layer_i}] [accel] infeasible at axis={fail_ax} -> bisect d'={d_prime}")
                                continue
                            # d_prime == lo + 1: advance like linear scan
                            lo = max(lo, d_prime)
                            if hi is not None:
                                if lo + 1 >= hi:
                                    if hi_signs is not None:
                                        _t2 = time.time()
                                        normal, bias = materialize_top_d_clusters(
                                            state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                                            known_T, layer_i, hi)
                                        normal_ref, bias_ref = refine_cache.refine_into(
                                            layer_i, state.generation, known_T, normal, bias)
                                        t_phase["refine"] += time.time() - _t2
                                        signs = hi_signs
                                        t_confirmed = hi
                                        break
                                    hi = None
                                    req_k = max(req_k, lo + 1)
                                    d_prime = lo + 1
                                else:
                                    d_prime = (lo + hi) // 2
                            else:
                                v_cur = min(d_cap, count_leading_valid(state))
                                if v_cur > lo:
                                    d_prime = v_cur
                                else:
                                    req_k = max(req_k, lo + 1)
                                    d_prime = lo + 1
                            continue

                        # st == "under"
                        lo = max(lo, d_prime)
                        if hi is not None:
                            if lo + 1 >= hi:
                                if hi_signs is not None:
                                    _t2 = time.time()
                                    normal, bias = materialize_top_d_clusters(
                                        state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                                        known_T, layer_i, hi)
                                    normal_ref, bias_ref = refine_cache.refine_into(
                                        layer_i, state.generation, known_T, normal, bias)
                                    t_phase["refine"] += time.time() - _t2
                                    signs = hi_signs
                                    t_confirmed = hi
                                    print(f"[layer {layer_i}] [accel] binary search converged: d_r={t_confirmed}")
                                    break
                                hi = None
                                req_k = max(req_k, lo + 1)
                                d_prime = lo + 1
                            else:
                                d_prime = (lo + hi) // 2
                        else:
                            v_cur = min(d_cap, count_leading_valid(state))
                            if v_cur > lo:
                                d_prime = v_cur
                            elif lo >= d_cap:
                                cap_grow_rounds += 1
                                if cap_grow_rounds > EXTRA_BUDGET_ROUNDS:
                                    break
                                delta = cluster_count_increment(d_cap, state.valid_ratio())
                                state.cluster_count += delta
                                _t2 = time.time()
                                state.recluster()
                                t_phase["phaseA"] += time.time() - _t2
                                lo = 0
                                hi = None
                                hi_signs = None
                                d_prime = min(d_cap, max(1, count_leading_valid(state)))
                            else:
                                req_k = max(req_k, lo + 1)
                                d_prime = lo + 1
                        continue

                    # Last hidden layer (monotone binary search on linear_relation_width_test)
                    _t = time.time()
                    guesses_tried.append(d_prime)
                    result = linear_relation_width_test(
                        known_T, normal, bias, output_dim, tau_res=tau_lhl_res)
                    t_phase["sign"] += time.time() - _t
                    if result["ok"]:
                        hi = d_prime
                        if lo + 1 >= hi:
                            _t = time.time()
                            solve = last_hidden_layer_solve(
                                known_T, normal, bias,
                                [state.points_of(j) for j in range(hi)], output_dim)
                            t_phase["sign"] += time.time() - _t
                            if not solve["ok"]:
                                raise RuntimeError(
                                    f"EC24 LHL sign recovery failed at layer {layer_i}, "
                                    f"d'={hi} (res={solve['residual']:.3e}); aborting attack")
                            signs = solve["signs"]
                            t_confirmed = hi
                            print(f"[layer {layer_i}] [accel] DECISION: last hidden d_r={hi} "
                                  f"(lhl res={result['residual']:.3e})")
                            break
                        d_prime = (lo + hi) // 2
                        continue
                    else:
                        lo = max(lo, d_prime)
                        if hi is not None:
                            if lo + 1 >= hi:
                                _t = time.time()
                                normal, bias = materialize_top_d_clusters(
                                    state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                                    known_T, layer_i, hi)
                                solve = last_hidden_layer_solve(
                                    known_T, normal, bias,
                                    [state.points_of(j) for j in range(hi)], output_dim)
                                t_phase["sign"] += time.time() - _t
                                if not solve["ok"]:
                                    raise RuntimeError(
                                        f"EC24 LHL sign recovery failed at layer {layer_i}, "
                                        f"d'={hi} (res={solve['residual']:.3e}); aborting attack")
                                signs = solve["signs"]
                                t_confirmed = hi
                                print(f"[layer {layer_i}] [accel] DECISION: last hidden d_r={hi}")
                                break
                            d_prime = (lo + hi) // 2
                        else:
                            v_cur = count_leading_valid(state)
                            if v_cur > lo:
                                d_prime = min(d_cap, v_cur)
                            else:
                                req_k = max(req_k, lo + 1)
                                d_prime = lo + 1
                        continue
                except GatherMoreData:
                    delta = cluster_count_increment(
                        max(d_prime - 1, 1), state.valid_ratio())
                    state.gmd_added = getattr(state, "gmd_added", 0) + delta
                    print(f"[layer {layer_i}] [accel] GatherMoreData at d'={d_prime}; "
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
                    lo = 0
                    hi = None
                    hi_signs = None
                    d_prime = min(d_cap, max(1, count_leading_valid(state)))

        print(f"[SEARCH-STATS] layer {layer_i} ({'last' if decided_last else 'hidden'}, "
              f"mode={search_mode}): width={t_confirmed} n_guesses={len(guesses_tried)} "
              f"neurons_tested={total_neurons_tested} guesses={guesses_tried}")"""

assert old_aua_loop in aua_src, "Main loop not found in attack_unknown_arch.py"
aua_src = aua_src.replace(old_aua_loop, new_aua_loop, 1)

old_aua_save = """    tag = "%s-%s_%s" % (flavor, seed, "-".join(map(str, sizes)))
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
        rec_dir, "%s_%s-%s.pkl" % (seed, "-".join(map(str, sizes)), flavor))"""

new_aua_save = """    flavor_full = flavor + os.environ.get("OUTPUT_FLAVOR_SUFFIX", "")
    tag = "%s-%s_%s" % (flavor_full, seed, "-".join(map(str, sizes)))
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
        rec_dir, "%s_%s-%s.pkl" % (seed, "-".join(map(str, sizes)), flavor_full))"""

assert old_aua_save in aua_src, "save_extraction block not found in attack_unknown_arch.py"
aua_src = aua_src.replace(old_aua_save, new_aua_save, 1)
open(aua_path, "w").write(aua_src)
print("[OK] Patched attack_unknown_arch.py")


# =====================================================================
# 4. attack_full_e2e.py: SEARCH_MODE=linear|accel + [SEARCH-STATS]
# =====================================================================
afe_path = os.path.join(SRC, "attack_full_e2e.py")
afe_src = open(afe_path, "r").read()

old_afe_imp = """import time

import numpy as np

import src.utils as utils
from src.utils import KnownT, GatherMoreData
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
from src.layer_recovery_unknown_arch import (
    materialize_top_d_clusters, cluster_count_increment,
)
from src.refine_precision import improve_layer_precision
from src.probe_next_layer import probe_next_layer_weights, last_row_relative_norm
from src.neuron_wiggle import recover_one_sign, N_WIGGLE
from src.last_hidden_layer import (
    linear_relation_width_test, last_hidden_layer_solve, TAU_LHL_RES,
)
from src.attack_unknown_arch import (
    MAX_WIDTH, MAX_DEPTH, EXTRA_BUDGET_ROUNDS,
    PhaseAState, collect_until_first_valid, ensure_top_k_valid,
    decide_is_last,
    _check_quality_aligned, _commit_hidden_layer, _finalize_output_layer,
)"""

new_afe_imp = """import os
import time

import numpy as np

import src.utils as utils
from src.utils import KnownT, GatherMoreData
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
from src.layer_recovery_unknown_arch import (
    materialize_top_d_clusters, cluster_count_increment,
)
from src.refine_precision import improve_layer_precision
from src.probe_next_layer import (
    probe_next_layer_weights, last_row_relative_norm, row_relative_norms,
)
from src.neuron_wiggle import recover_one_sign, N_WIGGLE
from src.last_hidden_layer import (
    linear_relation_width_test, last_hidden_layer_solve, TAU_LHL_RES,
)
from src.attack_unknown_arch import (
    MAX_WIDTH, MAX_DEPTH, EXTRA_BUDGET_ROUNDS,
    PhaseAState, collect_until_first_valid, ensure_top_k_valid,
    count_leading_valid, decide_is_last,
    _check_quality_aligned, _commit_hidden_layer, _finalize_output_layer,
)"""

assert old_afe_imp in afe_src, "Imports not found in attack_full_e2e.py"
afe_src = afe_src.replace(old_afe_imp, new_afe_imp, 1)

old_afe_loop = """        signs_cache = []
        t_confirmed = None
        A_hat = B_hat = signs = None
        d_prime = 1
        probe_pool = []

        while t_confirmed is None and d_prime <= max_width:
            print("=" * 60)
            print(f"[layer {layer_i}] d'={d_prime}")
            try:
                gen_before = state.generation
                ok, forced_width = ensure_top_k_valid(state, d_prime)
                if state.generation != gen_before:
                    signs_cache = []
                if forced_width is not None:
                    t_confirmed = forced_width
                    A_hat = B_hat = signs = None
                    break
                if not ok:
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: could not obtain "
                        f"{d_prime} valid clusters")

                A_hat, B_hat = materialize_top_d_clusters(
                    state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                    known_T, layer_i, d_prime)
                pts_by_j = _points_by_neuron(state, d_prime)

                if not decided_last:
                    # Not the last hidden layer
                    if len(signs_cache) > d_prime:
                        signs_cache = signs_cache[:d_prime]
                    for j in range(len(signs_cache), d_prime):
                        s, _, _ = recover_one_sign(
                            known_T, A_hat, B_hat, j,
                            cluster_points=pts_by_j[j], n_exp=n_wiggle)
                        signs_cache.append(s)
                    signs = np.array(signs_cache, dtype=np.float64)
                    known_T_try = known_T.extend_by(
                        A_hat * signs[np.newaxis, :], B_hat * signs)
                    # Sign-quality gate (eval-only): Neuron Wiggle sign
                    # recovery is unstable (non-negligible failure rate for
                    # dout=1 networks), and probe_next_layer_weights only
                    # behaves as expected when the signs of the real neurons
                    # are correct. So whenever d' >= d (true width, known
                    # here only via the aligned ground truth), check the
                    # signs against the aligned truth before entering
                    # probe_next_layer_weights. At d' = d+1 the LAST cluster
                    # is the pseudo (deep) neuron by convention — it has no
                    # aligned ground truth and is excluded from the check.
                    # Any wrong sign or any checked neuron failing to match
                    # means this (network, attack seed) is not a valid
                    # success case: abort the attack at once.
                    if (do_quality_checks and layer_i < len(aligned_A)
                            and d_prime >= aligned_A[layer_i].shape[1]):
                        d_true = aligned_A[layer_i].shape[1]
                        n_check = d_prime if d_prime == d_true else d_prime - 1
                        rep = report_sign_accuracy(
                            layer_i, A_hat[:, :n_check], signs[:n_check],
                            aligned_A[layer_i],
                            tag=f"pre-probe d'={d_prime}")
                        if rep["matched"] < rep["extracted"] or \\
                                rep["correct"] < rep["extracted"]:
                            raise RuntimeError(
                                f"Neuron Wiggle sign-quality gate failed at "
                                f"layer {layer_i}, d'={d_prime}: "
                                f"{rep['correct']}/{rep['matched']}/"
                                f"{rep['extracted']} correct/matched/extracted "
                                f"(checked first {n_check} of {d_prime}); "
                                f"this network+attack seed is not a valid "
                                f"success case")
                    if DEBUG_PROBE_FROM_D and d_prime < DEBUG_PROBE_FROM_D:
                        print(f"[layer {layer_i}] d'={d_prime} skip next-layer probe "
                              f"(DEBUG_PROBE_FROM_D={DEBUG_PROBE_FROM_D})")
                        d_prime += 1
                        continue
                    W_next, reusable_state = probe_next_layer_weights(
                        known_T_try, layer_i + 1, n_next_probe,
                        critical_pool=probe_pool)
                    probe_pool = reusable_state["critical_points"]
                    rho = last_row_relative_norm(W_next)
                    print(f"[layer {layer_i}] d'={d_prime} next-layer last-row rho={rho:.3e}")
                    if d_prime >= 2 and rho <= tau_zero_row:
                        t_confirmed = d_prime - 1
                        # Width-judgment gate (eval-only): rho collapsing at
                        # d' <= d settles the scan on a wrong width; grinding
                        # on with a wrong prefix is wasted time. Abort
                        # immediately so the caller can retry with another
                        # (network, attack seed).
                        if (do_quality_checks and layer_i < len(aligned_A)
                                and t_confirmed
                                != aligned_A[layer_i].shape[1]):
                            raise RuntimeError(
                                f"rho collapsed early at layer {layer_i}, "
                                f"d'={d_prime} (t={t_confirmed} != true "
                                f"width {aligned_A[layer_i].shape[1]}); "
                                f"wrong width judgment, aborting attack")
                        A_hat, B_hat = materialize_top_d_clusters(
                            state.clusters, state.ratios, state.all_criticals,
                            state.all_ratios, known_T, layer_i, t_confirmed)
                        signs = np.array(signs_cache[:t_confirmed], dtype=np.float64)
                        print(f"[layer {layer_i}] DECISION: d_r={t_confirmed} "
                              f"(rho at d'={d_prime} <= {tau_zero_row})")
                        reusable_points = probe_pool
                        break
                    d_prime += 1
                    reusable_points = probe_pool
                else:
                    # Last hidden layer: the width scan uses the linear
                    # relation test's residual ONLY (paper Sec. 7.2): fit
                    # f(X) = A [y_{i,+}, y_{i,-}] + b by least squares; the
                    # residual collapses iff d' >= d_n, so the first
                    # collapsing guess is d_n. No rank gate: the design's
                    # column space is capped at d_{n-1}+1+d' dimensions
                    # (structurally rank-deficient for an expanding last
                    # hidden layer), and rank deficiency only removes
                    # coefficient identifiability — it never enlarges the
                    # column space, so it cannot fake a collapse.
                    # Overshoot gate (eval-only): width guesses are capped
                    # at d_n+1; beyond that the scan is hopeless. Abort so
                    # the caller can retry with another (network, seed).
                    if (do_quality_checks and layer_i < len(aligned_A)
                            and d_prime > aligned_A[layer_i].shape[1] + 1):
                        raise RuntimeError(
                            f"LHL scan overshot at layer {layer_i}: "
                            f"d'={d_prime} > true width + 1 = "
                            f"{aligned_A[layer_i].shape[1] + 1}; beyond the "
                            f"d_n+1 cap, aborting attack")
                    result = linear_relation_width_test(
                        known_T, A_hat, B_hat, output_dim,
                        tau_res=tau_lhl_res)
                    if not result["ok"]:
                        print(f"[layer {layer_i}] d'={d_prime}: LHL "
                              f"linear-relation fit infeasible "
                              f"(res={result['residual']:.3e}), reject this d'")
                        d_prime += 1
                        continue
                    solve = last_hidden_layer_solve(
                        known_T, A_hat, B_hat, pts_by_j, output_dim)
                    if not solve["ok"]:
                        raise RuntimeError(
                            f"EC24 LHL sign recovery failed at layer "
                            f"{layer_i}, d'={d_prime} "
                            f"(res={solve['residual']:.3e}); aborting attack")
                    signs = solve["signs"]
                    t_confirmed = d_prime
                    print(f"[layer {layer_i}] DECISION: last hidden "
                          f"d_r={t_confirmed} "
                          f"(lhl res={result['residual']:.3e} at "
                          f"d'={d_prime})")
                    break
            except GatherMoreData:
                # Defense in depth: materialize / clustering asked for more
                # points. Increase the Phase A budget and retry the same d'.
                # Budget growth is capped only by the 20Δ incremental rule
                # (no global cluster-count ceiling).
                delta = cluster_count_increment(max(d_prime - 1, 1), state.valid_ratio())
                state.gmd_added = getattr(state, "gmd_added", 0) + delta
                print(f"[layer {layer_i}] GatherMoreData at d'={d_prime}; "
                      f"increase budget by {delta} "
                      f"(added {state.gmd_added}/{EXTRA_BUDGET_ROUNDS * max(delta, 1)})")
                if state.gmd_added > EXTRA_BUDGET_ROUNDS * max(delta, 1):
                    raise RuntimeError(
                        f"Failed to recover layer {layer_i}: GatherMoreData "
                        f"exceeded {EXTRA_BUDGET_ROUNDS}Δ budget increments")
                state.cluster_count += delta
                state.recluster()
                signs_cache = []
            finally:
                print("=" * 60)
                print()"""

new_afe_loop = """        search_mode = os.environ.get("SEARCH_MODE", "linear").strip().lower()
        signs_cache = []
        t_confirmed = None
        A_hat = B_hat = signs = None
        probe_pool = []
        guesses_tried = []

        if search_mode == "linear":
            d_prime = 1
            while t_confirmed is None and d_prime <= max_width:
                print("=" * 60)
                print(f"[layer {layer_i}] d'={d_prime}")
                try:
                    gen_before = state.generation
                    ok, forced_width = ensure_top_k_valid(state, d_prime)
                    if state.generation != gen_before:
                        signs_cache = []
                    if forced_width is not None:
                        t_confirmed = forced_width
                        A_hat = B_hat = signs = None
                        break
                    if not ok:
                        raise RuntimeError(
                            f"Failed to recover layer {layer_i}: could not obtain "
                            f"{d_prime} valid clusters")

                    A_hat, B_hat = materialize_top_d_clusters(
                        state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                        known_T, layer_i, d_prime)
                    pts_by_j = _points_by_neuron(state, d_prime)

                    if not decided_last:
                        if len(signs_cache) > d_prime:
                            signs_cache = signs_cache[:d_prime]
                        for j in range(len(signs_cache), d_prime):
                            s, _, _ = recover_one_sign(
                                known_T, A_hat, B_hat, j,
                                cluster_points=pts_by_j[j], n_exp=n_wiggle)
                            signs_cache.append(s)
                        signs = np.array(signs_cache, dtype=np.float64)
                        known_T_try = known_T.extend_by(
                            A_hat * signs[np.newaxis, :], B_hat * signs)
                        if (do_quality_checks and layer_i < len(aligned_A)
                                and d_prime >= aligned_A[layer_i].shape[1]):
                            d_true = aligned_A[layer_i].shape[1]
                            n_check = d_prime if d_prime == d_true else d_prime - 1
                            rep = report_sign_accuracy(
                                layer_i, A_hat[:, :n_check], signs[:n_check],
                                aligned_A[layer_i],
                                tag=f"pre-probe d'={d_prime}")
                            if rep["matched"] < rep["extracted"] or \\
                                    rep["correct"] < rep["extracted"]:
                                raise RuntimeError(
                                    f"Neuron Wiggle sign-quality gate failed at "
                                    f"layer {layer_i}, d'={d_prime}: "
                                    f"{rep['correct']}/{rep['matched']}/"
                                    f"{rep['extracted']} correct/matched/extracted "
                                    f"(checked first {n_check} of {d_prime}); "
                                    f"this network+attack seed is not a valid "
                                    f"success case")
                        if DEBUG_PROBE_FROM_D and d_prime < DEBUG_PROBE_FROM_D:
                            print(f"[layer {layer_i}] d'={d_prime} skip next-layer probe "
                                  f"(DEBUG_PROBE_FROM_D={DEBUG_PROBE_FROM_D})")
                            d_prime += 1
                            continue
                        guesses_tried.append(d_prime)
                        W_next, reusable_state = probe_next_layer_weights(
                            known_T_try, layer_i + 1, n_next_probe,
                            critical_pool=probe_pool)
                        probe_pool = reusable_state["critical_points"]
                        rho = last_row_relative_norm(W_next)
                        print(f"[layer {layer_i}] d'={d_prime} next-layer last-row rho={rho:.3e}")
                        if d_prime >= 2 and rho <= tau_zero_row:
                            t_confirmed = d_prime - 1
                            if (do_quality_checks and layer_i < len(aligned_A)
                                    and t_confirmed
                                    != aligned_A[layer_i].shape[1]):
                                raise RuntimeError(
                                    f"rho collapsed early at layer {layer_i}, "
                                    f"d'={d_prime} (t={t_confirmed} != true "
                                    f"width {aligned_A[layer_i].shape[1]}); "
                                    f"wrong width judgment, aborting attack")
                            A_hat, B_hat = materialize_top_d_clusters(
                                state.clusters, state.ratios, state.all_criticals,
                                state.all_ratios, known_T, layer_i, t_confirmed)
                            signs = np.array(signs_cache[:t_confirmed], dtype=np.float64)
                            print(f"[layer {layer_i}] DECISION: d_r={t_confirmed} "
                                  f"(rho at d'={d_prime} <= {tau_zero_row})")
                            reusable_points = probe_pool
                            break
                        d_prime += 1
                        reusable_points = probe_pool
                    else:
                        if (do_quality_checks and layer_i < len(aligned_A)
                                and d_prime > aligned_A[layer_i].shape[1] + 1):
                            raise RuntimeError(
                                f"LHL scan overshot at layer {layer_i}: "
                                f"d'={d_prime} > true width + 1 = "
                                f"{aligned_A[layer_i].shape[1] + 1}; beyond the "
                                f"d_n+1 cap, aborting attack")
                        guesses_tried.append(d_prime)
                        result = linear_relation_width_test(
                            known_T, A_hat, B_hat, output_dim,
                            tau_res=tau_lhl_res)
                        if not result["ok"]:
                            print(f"[layer {layer_i}] d'={d_prime}: LHL "
                                  f"linear-relation fit infeasible "
                                  f"(res={result['residual']:.3e}), reject this d'")
                            d_prime += 1
                            continue
                        solve = last_hidden_layer_solve(
                            known_T, A_hat, B_hat, pts_by_j, output_dim)
                        if not solve["ok"]:
                            raise RuntimeError(
                                f"EC24 LHL sign recovery failed at layer "
                                f"{layer_i}, d'={d_prime} "
                                f"(res={solve['residual']:.3e}); aborting attack")
                        signs = solve["signs"]
                        t_confirmed = d_prime
                        print(f"[layer {layer_i}] DECISION: last hidden "
                              f"d_r={t_confirmed} "
                              f"(lhl res={result['residual']:.3e} at "
                              f"d'={d_prime})")
                        break
                except GatherMoreData:
                    delta = cluster_count_increment(max(d_prime - 1, 1), state.valid_ratio())
                    state.gmd_added = getattr(state, "gmd_added", 0) + delta
                    print(f"[layer {layer_i}] GatherMoreData at d'={d_prime}; "
                          f"increase budget by {delta} "
                          f"(added {state.gmd_added}/{EXTRA_BUDGET_ROUNDS * max(delta, 1)})")
                    if state.gmd_added > EXTRA_BUDGET_ROUNDS * max(delta, 1):
                        raise RuntimeError(
                            f"Failed to recover layer {layer_i}: GatherMoreData "
                            f"exceeded {EXTRA_BUDGET_ROUNDS}Δ budget increments")
                    state.cluster_count += delta
                    state.recluster()
                    signs_cache = []
                finally:
                    print("=" * 60)
                    print()
        else:
            # SEARCH_MODE=accel: clustering-based initialization + single-step
            # zero-suffix deduction (inner hidden layers) / binary search (LHL
            # and rank-saturated overshoots)
            lo = 0
            hi = None
            req_k = 1 if decided_last else 2
            lhl_extra_retries = 0
            v_init = count_leading_valid(state)
            d_prime = min(max_width, max(req_k, v_init))
            print(f"[layer {layer_i}] [accel] init v_cur={v_init}, start d'={d_prime}")

            while t_confirmed is None and 1 <= d_prime <= max_width:
                print("=" * 60)
                print(f"[layer {layer_i}] [accel] d'={d_prime} (lo={lo}, hi={hi})")
                try:
                    gen_before = state.generation
                    if hi is None and d_prime > count_leading_valid(state):
                        if decided_last:
                            n_big = sum(1 for c in state.clusters if len(c) >= 3)
                            ask_k = max(req_k, lo + 1)
                            if n_big > ask_k:
                                ask_k = min(max_width, n_big, max(ask_k, 2 * max(lo, 1)))
                            ok, forced_width = ensure_top_k_valid(state, ask_k, strict=False)
                            if forced_width is not None:
                                if forced_width > lo:
                                    d_prime = min(max_width, forced_width)
                                    print(f"[layer {layer_i}] [accel] LHL partial valid v={forced_width} > lo={lo} -> try d'={d_prime}")
                                elif lhl_extra_retries < 2:
                                    lhl_extra_retries += 1
                                    delta = cluster_count_increment(max(ask_k, 1), state.valid_ratio())
                                    state.cluster_count += delta
                                    state.recluster()
                                    d_prime = min(max_width, max(ask_k, count_leading_valid(state)))
                                    print(f"[layer {layer_i}] [accel] LHL extra budget retry {lhl_extra_retries}/2 (budget={state.cluster_count}, next d'={d_prime})")
                                    continue
                                else:
                                    t_confirmed = forced_width
                                    A_hat = B_hat = signs = None
                                    break
                            elif not ok:
                                raise RuntimeError(
                                    f"Failed to recover layer {layer_i}: could not obtain "
                                    f"{ask_k} valid clusters")
                            if state.generation != gen_before and forced_width is None:
                                signs_cache = []
                                lo = 0
                                hi = None
                                v_new = count_leading_valid(state)
                                d_prime = min(max_width, max(ask_k, v_new))
                                print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")
                        else:
                            ask_k = max(req_k, lo + 1)
                            ok, forced_width = ensure_top_k_valid(state, ask_k)
                            if state.generation != gen_before:
                                signs_cache = []
                                lo = 0
                                hi = None
                                v_new = count_leading_valid(state)
                                d_prime = min(max_width, max(req_k, v_new))
                                print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")
                            if forced_width is not None:
                                t_confirmed = forced_width
                                A_hat = B_hat = signs = None
                                break
                            if not ok:
                                raise RuntimeError(
                                    f"Failed to recover layer {layer_i}: could not obtain "
                                    f"{d_prime} valid clusters")
                    else:
                        ok, forced_width = ensure_top_k_valid(state, d_prime)
                        if state.generation != gen_before:
                            signs_cache = []
                            lo = 0
                            hi = None
                            v_new = count_leading_valid(state)
                            d_prime = min(max_width, max(req_k, v_new))
                            print(f"[layer {layer_i}] [accel] post-recluster v_new={v_new} -> d'={d_prime}")
                        if forced_width is not None:
                            t_confirmed = forced_width
                            A_hat = B_hat = signs = None
                            break
                        if not ok:
                            raise RuntimeError(
                                f"Failed to recover layer {layer_i}: could not obtain "
                                f"{d_prime} valid clusters")

                    A_hat, B_hat = materialize_top_d_clusters(
                        state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                        known_T, layer_i, d_prime)
                    pts_by_j = _points_by_neuron(state, d_prime)

                    if not decided_last:
                        if len(signs_cache) > d_prime:
                            signs_cache_use = signs_cache[:d_prime]
                        else:
                            for j in range(len(signs_cache), d_prime):
                                s, _, _ = recover_one_sign(
                                    known_T, A_hat, B_hat, j,
                                    cluster_points=pts_by_j[j], n_exp=n_wiggle)
                                signs_cache.append(s)
                            signs_cache_use = signs_cache[:d_prime]
                        signs = np.array(signs_cache_use, dtype=np.float64)
                        known_T_try = known_T.extend_by(
                            A_hat * signs[np.newaxis, :], B_hat * signs)
                        if (do_quality_checks and layer_i < len(aligned_A)
                                and d_prime >= aligned_A[layer_i].shape[1]):
                            d_true = aligned_A[layer_i].shape[1]
                            n_check = min(d_prime, d_true)
                            rep = report_sign_accuracy(
                                layer_i, A_hat[:, :n_check], signs[:n_check],
                                aligned_A[layer_i],
                                tag=f"pre-probe d'={d_prime}")
                            if rep["matched"] < rep["extracted"] or \\
                                    rep["correct"] < rep["extracted"]:
                                raise RuntimeError(
                                    f"Neuron Wiggle sign-quality gate failed at "
                                    f"layer {layer_i}, d'={d_prime}: "
                                    f"{rep['correct']}/{rep['matched']}/"
                                    f"{rep['extracted']} correct/matched/extracted "
                                    f"(checked first {n_check} of {d_prime}); "
                                    f"this network+attack seed is not a valid "
                                    f"success case")

                        guesses_tried.append(d_prime)
                        W_next, reusable_state = probe_next_layer_weights(
                            known_T_try, layer_i + 1, n_next_probe,
                            critical_pool=probe_pool)
                        probe_pool = reusable_state["critical_points"]
                        reusable_points = probe_pool
                        rhos, n_nan_free = row_relative_norms(W_next)
                        full_rank_cnt = reusable_state.get("full_rank_count", 0)
                        lor_cnt = reusable_state.get("lack_of_rank_count", 0)
                        zero_mask = (rhos <= tau_zero_row)
                        n_zero = int(np.sum(zero_mask))
                        ell = 0
                        for r in range(d_prime - 1, -1, -1):
                            if zero_mask[r]:
                                ell += 1
                            else:
                                break
                        tail_str = ", ".join(f"{x:.2e}" for x in rhos[-min(6, len(rhos)):])
                        print(f"[layer {layer_i}] [accel] d'={d_prime} "
                              f"cols={W_next.shape[1]} nan_free={n_nan_free} "
                              f"full_rank={full_rank_cnt} lor={lor_cnt} "
                              f"n_zero={n_zero} ell={ell} tail=[{tail_str}]")

                        # Branch 1: trailing zero suffix (last row(s) <= tau) -> one-step deduction!
                        if ell >= 1 and d_prime - ell >= 1:
                            d_cand = d_prime - ell
                            if d_cand >= lo:
                                t_confirmed = d_cand
                                if (do_quality_checks and layer_i < len(aligned_A)
                                        and t_confirmed != aligned_A[layer_i].shape[1]):
                                    raise RuntimeError(
                                        f"rho zero-suffix collapsed early at layer {layer_i}, "
                                        f"d'={d_prime} (t={t_confirmed} != true "
                                        f"width {aligned_A[layer_i].shape[1]}); aborting attack")
                                A_hat, B_hat = materialize_top_d_clusters(
                                    state.clusters, state.ratios, state.all_criticals,
                                    state.all_ratios, known_T, layer_i, t_confirmed)
                                signs = np.array(signs_cache[:t_confirmed], dtype=np.float64)
                                print(f"[layer {layer_i}] [accel] DECISION (zero-suffix): "
                                      f"d_r={t_confirmed} (at d'={d_prime}, ell={ell})")
                                break
                            else:
                                hi = d_prime if hi is None else min(hi, d_prime)
                                d_prime = max(lo + 1, (lo + hi) // 2)
                                continue

                        # Branch 2: rank-saturated overshoot -> binary search down
                        if (W_next.shape[1] == 0 and full_rank_cnt < 10
                                and lor_cnt >= 50 and d_prime > max(2, lo + 1)):
                            hi = d_prime if hi is None else min(hi, d_prime)
                            d_prime = max(2, (lo + hi) // 2)
                            print(f"[layer {layer_i}] [accel] rank saturation at d'={hi} -> bisect d'={d_prime}")
                            continue

                        # Branch 4: under-guess (or exact d'=d_k without extra row)
                        lo = max(lo, d_prime)
                        if hi is not None:
                            if lo + 1 < hi:
                                d_prime = (lo + hi) // 2
                            else:
                                hi = None
                                req_k = max(req_k, lo + 1)
                                d_prime = lo + 1
                        else:
                            v_cur = count_leading_valid(state)
                            if v_cur > lo:
                                d_prime = min(max_width, v_cur)
                            else:
                                req_k = max(req_k, lo + 1)
                                d_prime = lo + 1
                    else:
                        # Last hidden layer: monotone binary search on linear_relation_width_test
                        guesses_tried.append(d_prime)
                        result = linear_relation_width_test(
                            known_T, A_hat, B_hat, output_dim,
                            tau_res=tau_lhl_res)
                        if result["ok"]:
                            hi = d_prime
                            if lo + 1 >= hi:
                                solve = last_hidden_layer_solve(
                                    known_T, A_hat, B_hat, pts_by_j, output_dim)
                                if not solve["ok"]:
                                    raise RuntimeError(
                                        f"EC24 LHL sign recovery failed at layer "
                                        f"{layer_i}, d'={hi} "
                                        f"(res={solve['residual']:.3e}); aborting attack")
                                signs = solve["signs"]
                                t_confirmed = hi
                                print(f"[layer {layer_i}] [accel] DECISION: last hidden "
                                      f"d_r={t_confirmed} (lhl res={result['residual']:.3e})")
                                break
                            d_prime = (lo + hi) // 2
                        else:
                            lo = max(lo, d_prime)
                            if hi is not None:
                                if lo + 1 >= hi:
                                    A_hat, B_hat = materialize_top_d_clusters(
                                        state.clusters, state.ratios, state.all_criticals,
                                        state.all_ratios, known_T, layer_i, hi)
                                    pts_by_j = _points_by_neuron(state, hi)
                                    solve = last_hidden_layer_solve(
                                        known_T, A_hat, B_hat, pts_by_j, output_dim)
                                    if not solve["ok"]:
                                        raise RuntimeError(
                                            f"EC24 LHL sign recovery failed at layer "
                                            f"{layer_i}, d'={hi} "
                                            f"(res={solve['residual']:.3e}); aborting attack")
                                    signs = solve["signs"]
                                    t_confirmed = hi
                                    print(f"[layer {layer_i}] [accel] DECISION: last hidden "
                                          f"d_r={t_confirmed}")
                                    break
                                d_prime = (lo + hi) // 2
                            else:
                                v_cur = count_leading_valid(state)
                                if v_cur > lo:
                                    d_prime = min(max_width, v_cur)
                                else:
                                    req_k = max(req_k, lo + 1)
                                    d_prime = lo + 1
                except GatherMoreData:
                    delta = cluster_count_increment(max(d_prime - 1, 1), state.valid_ratio())
                    state.gmd_added = getattr(state, "gmd_added", 0) + delta
                    print(f"[layer {layer_i}] [accel] GatherMoreData at d'={d_prime}; "
                          f"increase budget by {delta} "
                          f"(added {state.gmd_added}/{EXTRA_BUDGET_ROUNDS * max(delta, 1)})")
                    if state.gmd_added > EXTRA_BUDGET_ROUNDS * max(delta, 1):
                        raise RuntimeError(
                            f"Failed to recover layer {layer_i}: GatherMoreData "
                            f"exceeded {EXTRA_BUDGET_ROUNDS}Δ budget increments")
                    state.cluster_count += delta
                    state.recluster()
                    signs_cache = []
                    lo = 0
                    hi = None
                    d_prime = min(max_width, max(req_k, count_leading_valid(state)))
                finally:
                    print("=" * 60)
                    print()

        print(f"[SEARCH-STATS] layer {layer_i} ({'last' if decided_last else 'hidden'}, "
              f"mode={search_mode}): width={t_confirmed} n_guesses={len(guesses_tried)} "
              f"guesses={guesses_tried}")"""

assert old_afe_loop in afe_src, "Main loop not found in attack_full_e2e.py"
afe_src = afe_src.replace(old_afe_loop, new_afe_loop, 1)
open(afe_path, "w").write(afe_src)
print("[OK] Patched attack_full_e2e.py")
