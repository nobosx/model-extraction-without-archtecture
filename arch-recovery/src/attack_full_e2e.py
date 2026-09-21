"""
Full end-to-end unknown-architecture ReLU-FCN recovery.

Supports both contractive and expansive hidden layers. Signs come from Neuron
Wiggle (inner hidden layers) or Last Hidden Layer (final hidden layer). Width
of an inner layer is confirmed when the next-layer recovered weights have a
near-zero last row (the extra guessed input). See docs/full-e2e-unknown-arch-plan.md.
"""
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
)


TAU_ZERO_ROW = 1e-4
N_NEXT_PROBE = 200
# 0 = probe every d'. >0 skips next-layer probe for smaller d' (debug only).
DEBUG_PROBE_FROM_D = 0
# Same matching tolerance as _check_quality_aligned (squared relative error).
SIGN_MATCH_ERR = 1e-2


def update_signs_after_refine(A_hat, s_old, A_ref):
    """s_ref[j] = s_old[j] * sign(median(A_ref[:,j] / A_hat[:,j]))."""
    s_old = np.asarray(s_old, dtype=np.float64).reshape(-1)
    s_ref = np.ones_like(s_old)
    for j in range(A_hat.shape[1]):
        denom = A_hat[:, j]
        mask = np.abs(denom) > 1e-12
        if not np.any(mask):
            s_ref[j] = s_old[j]
            continue
        ratio = float(np.median(A_ref[mask, j] / denom[mask]))
        flip = 1.0 if ratio >= 0 else -1.0
        s_ref[j] = s_old[j] * flip
    return s_ref


def report_sign_accuracy(layer_i, A_unsigned, recovered_signs, aligned_A_layer, tag=""):
    """
    Eval-only: match each unsigned extracted column to aligned ground truth
    (same pairing as match_signs_from_aligned / _check_quality_aligned), read
    the true sign from sign(ratio), and compare with the recovered sign bit.
    """
    recovered_signs = np.asarray(recovered_signs, dtype=np.float64).reshape(-1)
    n = A_unsigned.shape[1]
    true_n = aligned_A_layer.shape[1]
    n_correct = 0
    n_matched = 0
    tag_s = f" {tag}" if tag else ""
    print(f"\n[eval] layer {layer_i} sign check{tag_s}:")
    for i in range(n):
        best_j, best_err, best_ratio = None, np.inf, 1.0
        for j in range(true_n):
            denom = A_unsigned[:, i]
            num = aligned_A_layer[:, j]
            if np.allclose(num, 0):
                continue
            ratio = np.nanmedian(num / np.where(np.abs(denom) < 1e-30, np.nan, denom))
            if not np.isfinite(ratio):
                continue
            err = (np.sum((num - ratio * denom) ** 2) / np.sum(num ** 2))
            if err < best_err:
                best_j, best_err, best_ratio = j, err, ratio
        if best_j is None:
            print(f"  neuron {i}: no aligned column to match")
            continue
        true_sign = 1 if best_ratio >= 0 else -1
        rec_sign = 1 if recovered_signs[i] >= 0 else -1
        matched = best_err <= SIGN_MATCH_ERR
        if matched:
            n_matched += 1
            if true_sign == rec_sign:
                n_correct += 1
                status = "OK"
            else:
                status = "WRONG"
        else:
            status = "NO MATCH"
        print(f"  neuron {i} -> aligned {best_j}: true={true_sign:+d} "
              f"recovered={rec_sign:+d}  err={best_err ** 0.5:.3e}  {status}")
    acc = (n_correct / n_matched) if n_matched else float("nan")
    acc_s = f"{100 * acc:.1f}%" if n_matched else "n/a"
    print(f"[eval] layer {layer_i} sign accuracy{tag_s}: "
          f"{n_correct}/{n_matched} matched neurons ({acc_s}); "
          f"{n - n_matched} unmatched of {n} extracted")
    return {"layer": layer_i, "tag": tag, "correct": n_correct,
            "matched": n_matched, "extracted": n}


def print_sign_summary(history):
    if not history:
        return
    print("\n" + "=" * 60)
    print("[eval] sign recovery summary")
    for rec in history:
        m = rec["matched"]
        acc_s = f"{100 * rec['correct'] / m:.1f}%" if m else "n/a"
        print(f"  layer {rec['layer']} {rec['tag']}: "
              f"{rec['correct']}/{m} ({acc_s})")
    print("=" * 60)


def _points_by_neuron(state, d_prime):
    return [state.points_of(j) for j in range(d_prime)]


def run_full_e2e_attack(output_dim=None,
                        max_width=MAX_WIDTH,
                        max_depth=MAX_DEPTH,
                        tau_zero_row=TAU_ZERO_ROW,
                        tau_lhl_res=TAU_LHL_RES,
                        n_wiggle=N_WIGGLE,
                        n_next_probe=N_NEXT_PROBE,
                        do_quality_checks=True):
    if output_dim is None:
        output_dim = sizes[-1]

    extracted_A, extracted_B = [], []
    recovered_widths = []
    layer_i = 0
    reusable_points = []
    sign_history = []

    aligned_A = [np.array(a, copy=True) for a in __cheat_A]
    aligned_B = [np.array(b, copy=True) for b in __cheat_B]

    print("=" * 60)
    print("Unknown-architecture ReLU-FCN full end-to-end attack")
    print(f"Known: d0={DIM}, dout={output_dim}; "
          f"tau_zero_row={tau_zero_row}, tau_lhl_res={tau_lhl_res}, "
          f"n_wiggle={n_wiggle}")
    print("=" * 60)

    t_attack_start = time.time()

    while layer_i < max_depth:
        known_T = KnownT(extracted_A, extracted_B)
        print("\n" + "#" * 60)
        print(f"# Recovering weight layer i={layer_i} (A_{layer_i}: -> d_{layer_i+1})")
        print("#" * 60)

        # At the beginning of each layer, we create a new PhaseAState to store the state of the phase A, which is to collect critical points, cluster them, and calculate the valid ratio.
        state = PhaseAState(layer_i, known_T, reusable_points)
        # First do the phase A and ensure the first cluster is valid.
        t_layer_start = time.time()
        q_layer_start = utils.query_count
        collect_until_first_valid(state)
        t_phaseA = time.time()

        decided_last, rel_c = decide_is_last(state, known_T)
        t_islast = time.time()
        print(f"[layer {layer_i}] is_last={decided_last} (relative c={rel_c:.3e})")

        signs_cache = []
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
                        if rep["matched"] < rep["extracted"] or \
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
                print()

        t_scan = time.time()
        if t_confirmed is None:
            raise RuntimeError(
                f"Failed to confirm width of layer {layer_i}")

        if A_hat is None or signs is None or A_hat.shape[1] != t_confirmed:
            A_hat, B_hat = materialize_top_d_clusters(
                state.clusters, state.ratios, state.all_criticals, state.all_ratios,
                known_T, layer_i, t_confirmed)
            pts_by_j = _points_by_neuron(state, t_confirmed)
            if not decided_last:
                signs_cache = []
                for j in range(t_confirmed):
                    s, _, _ = recover_one_sign(
                        known_T, A_hat, B_hat, j,
                        cluster_points=pts_by_j[j], n_exp=n_wiggle)
                    signs_cache.append(s)
                signs = np.array(signs_cache, dtype=np.float64)
            else:
                result = linear_relation_width_test(
                    known_T, A_hat, B_hat, output_dim, tau_res=tau_lhl_res)
                if not result["ok"]:
                    if result["residual"] > 10 * tau_lhl_res:
                        # A forced width whose LHL residual is far above the
                        # tolerance is the wrong width (typically: Phase A
                        # never found all neurons). Finalizing here would
                        # silently produce a bad model; fail explicitly.
                        raise RuntimeError(
                            f"Failed to recover layer {layer_i}: LHL residual "
                            f"{result['residual']:.3e} far above {tau_lhl_res} "
                            f"at forced width {t_confirmed}; width likely wrong")
                    print(f"[layer {layer_i}] WARNING: LHL residual "
                          f"{result['residual']:.3e} not below {tau_lhl_res} "
                          f"at forced width {t_confirmed}; continuing")
                solve = last_hidden_layer_solve(
                    known_T, A_hat, B_hat, pts_by_j, output_dim)
                if not solve["ok"]:
                    raise RuntimeError(
                        f"EC24 LHL sign recovery failed at layer {layer_i}, "
                        f"forced width {t_confirmed} "
                        f"(res={solve['residual']:.3e}); aborting attack")
                signs = solve["signs"]

        if do_quality_checks:
            if layer_i < len(aligned_A):
                sign_history.append(report_sign_accuracy(
                    layer_i, A_hat, signs, aligned_A[layer_i], tag="pre-refine"))
                signed_A = A_hat * signs[np.newaxis, :]
                signed_B = B_hat * signs
                _check_quality_aligned(
                    layer_i, signed_A, signed_B, aligned_A, aligned_B,
                    tag="pre-refine")
            else:
                print(f"[eval] layer {layer_i}: no aligned ground truth for sign check")

        print(f"[layer {layer_i}] refine at d_r={t_confirmed}")
        A_ref, B_ref = improve_layer_precision(layer_i, known_T, A_hat, B_hat)
        signs_ref = update_signs_after_refine(A_hat, signs, A_ref)
        t_refine = time.time()

        if do_quality_checks:
            if layer_i < len(aligned_A):
                sign_history.append(report_sign_accuracy(
                    layer_i, A_ref, signs_ref, aligned_A[layer_i], tag="post-refine"))
            else:
                print(f"[eval] layer {layer_i}: no aligned ground truth for sign check")

        if decided_last:
            print("[STATS] layer %d decided as LAST hidden (width=%d): "
                  "phaseA=%.1fs isLast=%.1fs scan=%.1fs refine=%.1fs "
                  "layer_total=%.1fs layer_queries=%d"
                  % (layer_i, t_confirmed,
                     t_phaseA - t_layer_start, t_islast - t_phaseA,
                     t_scan - t_islast, t_refine - t_scan,
                     t_refine - t_layer_start,
                     utils.query_count - q_layer_start))
            print("[STATS] total_time=%.1fs total_queries=%d"
                  % (time.time() - t_attack_start, utils.query_count))
            if do_quality_checks:
                print_sign_summary(sign_history)
            return _finalize_output_layer(
                extracted_A, extracted_B, recovered_widths,
                layer_i, A_ref, B_ref, signs_ref,
                output_dim, t_confirmed, 0.0,
                aligned_A, aligned_B, do_quality_checks)

        print("[STATS] layer %d committed as hidden (width=%d): "
              "phaseA=%.1fs isLast=%.1fs scan=%.1fs refine=%.1fs "
              "layer_total=%.1fs layer_queries=%d"
              % (layer_i, t_confirmed,
                 t_phaseA - t_layer_start, t_islast - t_phaseA,
                 t_scan - t_islast, t_refine - t_scan,
                 t_refine - t_layer_start,
                 utils.query_count - q_layer_start))
        _commit_hidden_layer(
            extracted_A, extracted_B, recovered_widths,
            layer_i, A_ref, B_ref, signs_ref, t_confirmed,
            aligned_A, aligned_B, do_quality_checks)
        layer_i += 1

    if do_quality_checks:
        print_sign_summary(sign_history)
    raise RuntimeError(f"Exceeded max_depth={max_depth} without finding output layer")
