"""
Apply numerical precision upgrades from Liu et al. (EUROCRYPT 2026, Sec. 3.3)
to a copied repository workspace without modifying the baseline files:

  1. arch-recovery/src/hyperplane_normal.py
     Float64 column-normalized least squares for H V = T.
  2. arch-recovery/src/layer_recovery_unknown_arch.py
     Unit-L2 neuron normalization (using ReLU positive-scaling equivalence) so
     weight scales do not drift across layers.
  3. arch-recovery/src/refine_precision.py
     Domain-aware gradient-descent scale and homogeneous [h, 1]
     column-normalized SVD refinement with iterative outlier trimming.
  4. arch-recovery/src/robust_recovery_of_lastTwoLayers_guessed_d.py
     Column-normalized float64 least squares for the final output layer.

Architecture-recovery logic, decision statistics, and 1e-5 thresholds remain
unchanged.

Usage:
    python extensions/deeper-networks/apply_precision_patch.py <target_workspace_copy>
"""
import os
import sys


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python apply_precision_patch.py <target_workspace_copy>")
        sys.exit(0 if len(sys.argv) == 2 else 1)

    root = os.path.abspath(sys.argv[1])
    src = os.path.join(root, "arch-recovery", "src")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Expected arch-recovery/src inside target workspace: {src}")

    # 1. hyperplane_normal.py: float64 + column normalization
    hp_path = os.path.join(src, "hyperplane_normal.py")
    hp_src = open(hp_path, "r").read()
    old_hp = """        # Solve the least squares problem and get the solution
        # This is equal to solving for the ratios of the weight vector
        soln, residuals, rank, s = np.linalg.lstsq(np.array(h_matrix, dtype=np.float32),
                                      np.array(ys, dtype=np.float32), 1e-5)
        # Detect whether this linear equation system is lacking in rank
        requested_rank = len(column_is_zero) - np.sum(column_is_zero)
        if rank < requested_rank:
            lack_of_rank.append(True)
        else:
            lack_of_rank.append(False)
    
        # Set the columns we know to be wrong to NaN so that it's obvious
        # this isn't important but it helps us distinguish from genuine errors
        # and the kind that we can't avoic because of zero gradients
        soln[column_is_zero] = np.nan"""

    new_hp = """        # Solve the least squares problem in float64 with column normalization
        # (Liu et al., EUROCRYPT 2026, Sec. 3.3) to reduce scaling-induced
        # ill-conditioning in deeper layers.
        H64 = np.array(h_matrix, dtype=np.float64)
        y64 = np.array(ys, dtype=np.float64)
        active_mask = ~column_is_zero
        requested_rank = int(np.sum(active_mask))
        soln = np.full(H64.shape[1], np.nan, dtype=np.float64)
        if requested_rank > 0:
            H_act = H64[:, active_mask]
            col_norms = np.linalg.norm(H_act, axis=0)
            if np.all(col_norms > 1e-15):
                H_norm = H_act / col_norms[np.newaxis, :]
                soln_norm, residuals, rank, s = np.linalg.lstsq(H_norm, y64, rcond=1e-5)
                lack_of_rank.append(bool(rank < requested_rank))
                soln[active_mask] = soln_norm / col_norms
            else:
                lack_of_rank.append(True)
        else:
            lack_of_rank.append(True)"""

    assert old_hp in hp_src, "Target block not found in hyperplane_normal.py!"
    open(hp_path, "w").write(hp_src.replace(old_hp, new_hp, 1))
    print("[OK] Patched hyperplane_normal.py")

    # 2. layer_recovery_unknown_arch.py: unit-L2 column normalization in materialize_top_d_clusters
    lr_path = os.path.join(src, "layer_recovery_unknown_arch.py")
    lr_src = open(lr_path, "r").read()
    old_lr = """    # For the failed-to-identify (dead) neurons, set the bias to zero
    extracted_bias *= np.any(extracted_normals != 0, axis=0)

    return extracted_normals, extracted_bias"""

    new_lr = """    # For the failed-to-identify (dead) neurons, set the bias to zero
    extracted_bias *= np.any(extracted_normals != 0, axis=0)

    # Positive scaling equivalence of ReLU: normalize each neuron to unit L2
    # weight norm so scaling disparities cannot compound across layers.
    col_norms = np.linalg.norm(extracted_normals, axis=0)
    nz = col_norms > 1e-15
    extracted_normals[:, nz] /= col_norms[nz][np.newaxis, :]
    extracted_bias[nz] /= col_norms[nz]

    return extracted_normals, extracted_bias"""

    assert old_lr in lr_src, "Target block not found in layer_recovery_unknown_arch.py!"
    open(lr_path, "w").write(lr_src.replace(old_lr, new_lr, 1))
    print("[OK] Patched layer_recovery_unknown_arch.py")

    # 3. refine_precision.py: domain-aware GD scale + homogeneous [h, 1] column-normalized SVD
    rp_path = os.path.join(src, "refine_precision.py")
    new_rp = '''# Copyright 2020 Google LLC
# Modified with Liu et al. (EUROCRYPT 2026) Sec. 3.3 homogeneous [h, 1]
# column-normalized SVD refinement, domain-aware sampling scale, and unit-L2
# neuron normalization (preserving exact ReLU positive-scaling equivalence).

import os
import time

import numpy as np

import jax
import jax.example_libraries.optimizers
import jax.numpy as jnp

from src.global_vars import *
from src.utils import matmul, which_is_zero
import src.utils as _utils
from src.find_witnesses import do_better_sweep

GATHER_BUDGET = float(os.environ.get("REFINE_GATHER_BUDGET", 300))


def _fit_homog_svd(H_sub, w_ref, max_dev=0.2):
    """
    Solve homogeneous system [H_sub, 1] @ [w; b] = 0 via column-normalized SVD
    (Liu et al., EUROCRYPT 2026, Sec. 3.3). Avoids b = -1 blowup when true bias
    is near zero and eliminates cross-column scaling ill-conditioning.
    Returns unit-L2 (w, b) oriented with w_ref, or (None, None) if degenerate.
    """
    H_sub = np.asarray(H_sub, dtype=np.float64)
    m, d = H_sub.shape
    # Require every upstream coordinate to be active on >= 2 points in H_sub
    if np.any(np.sum(np.abs(H_sub) > 1e-12, axis=0) < 2):
        return None, None
    M = np.empty((m, d + 1), dtype=np.float64)
    M[:, :d] = H_sub
    M[:, d] = 1.0
    c_norms = np.linalg.norm(M, axis=0)
    if np.any(c_norms < 1e-15):
        return None, None
    M_norm = M / c_norms[np.newaxis, :]
    _, s, Vt = np.linalg.svd(M_norm, full_matrices=False)
    # Require a clearly separated 1-D nullspace (avoid rank-deficient collapse)
    if len(s) >= 2 and s[-2] < 1e-6:
        return None, None
    v = Vt[-1] / c_norms
    w = v[:d]
    b = float(v[d])
    wn = float(np.linalg.norm(w))
    if wn < 1e-15:
        return None, None
    w = w / wn
    b = b / wn
    if float(np.dot(w, w_ref)) < 0.0:
        w = -w
        b = -b
    # Guard against degenerate drift away from the pre-refinement w_ref
    if float(np.linalg.norm(w - w_ref)) > max_dev:
        return None, None
    return w, b


def _trim_homog(H_all, w_init, b_init, num_good, w_ref, max_dev=0.2):
    """
    Iteratively refit homogeneous [h, 1] SVD on the `num_good` smallest-residual
    points, rejecting outlier kinks while guaranteeing every upstream coordinate
    remains active on >= 2 points in the kept subset.
    """
    w, b = w_init.copy(), float(b_init)
    n, d = H_all.shape
    k = min(n, max(num_good, d + 4))
    best_errs = None
    for _ in range(25):
        errs = np.abs(H_all @ w + b)
        order = np.argsort(errs)
        kept = order[:k]
        # Ensure all columns have at least 2 non-zero entries in kept subset
        if np.any(np.sum(np.abs(H_all[kept]) > 1e-12, axis=0) < 2):
            kept_list = list(kept)
            kept_set = set(kept_list)
            for col in range(d):
                cnt = int(np.sum(np.abs(H_all[kept_list, col]) > 1e-12))
                if cnt < 2:
                    for idx in order:
                        if idx not in kept_set and abs(H_all[idx, col]) > 1e-12:
                            kept_list.append(int(idx))
                            kept_set.add(int(idx))
                            cnt += 1
                            if cnt >= 2:
                                break
            kept = np.array(kept_list, dtype=np.int64)
        w_new, b_new = _fit_homog_svd(H_all[kept], w_ref, max_dev=max_dev)
        if w_new is None:
            break
        diff = float(np.linalg.norm(w_new - w)) + abs(b_new - b)
        w, b = w_new, b_new
        best_errs = kept
        if diff < 1e-14:
            break
    return w, b, best_errs


def improve_row_precision(args):
    (LAYER, known_T, known_A, known_B, row, did_again) = args
    print("Improve the extracted neuron number", row)
    _q0 = _utils.query_count

    raw_w = np.asarray(known_A[:, row], dtype=np.float64)
    raw_b = float(known_B[row])
    raw_norm = float(np.linalg.norm(raw_w))
    print(float(np.sum(np.abs(raw_w))))
    if raw_norm < 1e-12:
        return raw_w, raw_b, _utils.query_count - _q0

    # Work in unit-L2 scale so GD gradients and residuals are O(1) at all depths
    w0 = raw_w / raw_norm
    b0 = raw_b / raw_norm

    # Normalized copy of known_A / known_B for candidate hyperplane checks
    A_normed = np.array(known_A, dtype=np.float64, copy=True)
    B_normed = np.array(known_B, dtype=np.float64, copy=True)
    c_nrms = np.linalg.norm(A_normed, axis=0)
    nz = c_nrms > 1e-15
    A_normed[:, nz] /= c_nrms[nz][np.newaxis, :]
    B_normed[nz] /= c_nrms[nz]

    w0_j = jnp.array(w0)
    b0_j = jnp.array(b0)

    def loss(x):
        hidden = known_T.forward(x, with_relu=True, np=jnp)
        dotted = matmul(hidden, w0_j, b0_j, np=jnp)
        return jnp.sum(jnp.square(dotted))

    loss_grad = jax.jit(jax.grad(loss))
    loss = jax.jit(loss)

    extended_T = known_T.extend_by(A_normed, B_normed)
    d_prev = known_A.shape[0]

    # Match GD search radius to the model domain (PARAM_SEARCH_AT_LOCATION)
    # instead of hardcoded 1e3, preventing upstream neurons from dying at depth.
    init_scale = max(2.0, min(1e3, 2.0 * float(PARAM_SEARCH_AT_LOCATION)))
    init_lr = max(0.05, min(10.0, 0.05 * init_scale))

    def get_more_points(NUM):
        print("Gather some more actual critical points on the plane")
        stepsize = max(0.02, min(0.2, 0.05 * init_scale))
        critical_points = []
        _adam_cache = {}
        _gather_deadline = time.time() + GATHER_BUDGET
        extra_rounds = 0

        while True:
            enough_pts = len(critical_points) >= NUM
            if enough_pts:
                H_chk = np.asarray(known_T.forward(np.array(critical_points), with_relu=True), dtype=np.float64)
                # Ensure every upstream neuron is active at least twice (up to 3 extra rounds)
                col_cnt = np.sum(np.abs(H_chk) > 1e-12, axis=0)
                if np.all(col_cnt >= 2) or extra_rounds >= 3:
                    break
                extra_rounds += 1

            if time.time() > _gather_deadline:
                if len(critical_points) >= d_prev + 2:
                    break
                raise RuntimeError(
                    "get_more_points: exceeded %.0fs budget (collected %d/%d"
                    " critical points); victim/seed is pathological for "
                    "refinement, aborting" % (GATHER_BUDGET, len(critical_points), NUM))

            points = np.random.normal(0.0, init_scale, size=(100, DIM))
            lr = init_lr
            for step in range(2500):
                if step % 500 == 0:
                    if step > 0:
                        lr *= 0.5
                    if lr not in _adam_cache:
                        init, opt_update, get_params = jax.example_libraries.optimizers.adam(lr)

                        @jax.jit
                        def update(i, opt_state, batch, _opt_update=opt_update):
                            return _opt_update(i, loss_grad(batch), opt_state)

                        _adam_cache[lr] = (init, update)
                    init, update = _adam_cache[lr]
                    opt_state = init(points)

                if step % 100 == 0:
                    ell = float(loss(points))
                    if ell < 1e-8:
                        break
                opt_state = update(step, opt_state, points)
                points = opt_state.packed_state[0][0]

            pts_np = np.asarray(points, dtype=np.float64)
            # Vectorized pre-filter on loss per point
            H_batch = np.asarray(known_T.forward(pts_np, with_relu=True), dtype=np.float64)
            dot_batch = H_batch @ w0 + b0
            for idx_p in range(pts_np.shape[0]):
                if dot_batch[idx_p] * dot_batch[idx_p] > 1e-5:
                    continue
                point = pts_np[idx_p]
                if LAYER > 0:
                    if min(np.min(np.abs(x)) for x in known_T.get_hidden_layers(point)) < 1e-4:
                        continue

                solution = do_better_sweep(
                    offset=point,
                    low=-stepsize,
                    high=stepsize,
                    known_T=known_T,
                )
                if len(solution) == 0:
                    stepsize = min(stepsize * 1.15, 0.5 * init_scale)
                elif len(solution) > 1:
                    stepsize = max(stepsize * 0.5, 1e-5)
                elif len(solution) == 1:
                    stepsize = max(stepsize * 0.98, 1e-5)
                    potential_solution = solution[0]
                    this_hidden_vec = np.asarray(extended_T.forward(potential_solution), dtype=np.float64).reshape(-1)
                    h_prev_sol = np.asarray(known_T.forward(potential_solution, with_relu=True), dtype=np.float64).reshape(-1)
                    h_scale = max(1.0, float(np.linalg.norm(h_prev_sol)))
                    target_val = abs(float(this_hidden_vec[row]))
                    # Accept iff this kink is actually near neuron `row` (and closest to `row` among batch)
                    if target_val < 5e-2 * h_scale and target_val <= float(np.min(np.abs(this_hidden_vec))) * 1.0001 + 1e-12:
                        critical_points.append(potential_solution)
                if len(critical_points) >= NUM + 25 and extra_rounds == 0:
                    break
        return critical_points

    NUM = max(d_prev * 3, 24)
    critical_points = np.array(get_more_points(NUM), dtype=np.float64)
    hidden_layer = np.asarray(known_T.forward(critical_points, with_relu=True), dtype=np.float64)
    crit_val_orig = hidden_layer @ w0 + b0

    # Check if all upstream coordinates were actually observed active
    active_cols = np.any(np.abs(hidden_layer) > 1e-12, axis=0)
    if not np.all(active_cols):
        print("REFINE: unobserved upstream column(s) for row", row,
              "count=", int(np.sum(~active_cols)))
        return w0, b0, _utils.query_count - _q0

    q_orig = float(np.percentile(np.abs(crit_val_orig), 75))
    max_dev = max(1e-3, min(0.2, 1e4 * q_orig))
    best_w, best_b, best_q = w0.copy(), b0, q_orig
    sub_size = min(len(hidden_layer), max(d_prev + 8, int(0.6 * NUM)))

    for iteration in range(100):
        # Pick random subset with all columns active >= 2 times
        randn = None
        for _ in range(200):
            cand_idx = np.random.choice(len(hidden_layer), sub_size, replace=False)
            if np.all(np.sum(np.abs(hidden_layer[cand_idx]) > 1e-12, axis=0) >= 2):
                randn = cand_idx
                break
        if randn is None:
            randn = np.arange(len(hidden_layer))

        w_try, b_try = _fit_homog_svd(hidden_layer[randn], w0, max_dev=max_dev)
        if w_try is None:
            continue
        q_try = float(np.percentile(np.abs(hidden_layer @ w_try + b_try), 75))
        if q_try < best_q:
            best_w, best_b, best_q = w_try, b_try, q_try
        if best_q < 1e-12:
            break

    # Robust iterative trimmed SVD refit to reject any outlier kinks
    n_keep = min(len(hidden_layer), max(int(0.75 * len(hidden_layer)), d_prev + 6))
    if len(hidden_layer) >= d_prev + 4:
        w_tr, b_tr, _ = _trim_homog(hidden_layer, best_w, best_b, n_keep, w0, max_dev=max_dev)
        q_tr = float(np.percentile(np.abs(hidden_layer @ w_tr + b_tr), 75))
        if q_tr < best_q:
            best_w, best_b, best_q = w_tr, b_tr, q_tr

    print("Compare", q_orig, best_q)

    def _trimmed_score(residuals):
        residuals = np.sort(np.abs(np.asarray(residuals, dtype=np.float64)))
        k = min(len(residuals), n_keep)
        return float(np.median(residuals[:k]))

    score_fit = _trimmed_score(hidden_layer @ best_w + best_b)
    score_orig = _trimmed_score(crit_val_orig)
    if score_fit < score_orig:
        return best_w, best_b, _utils.query_count - _q0
    else:
        print("FAILED TO IMPROVE ACCURACY OF ROW", row)
        print(score_fit, "vs", score_orig)
        return w0, b0, _utils.query_count - _q0


def improve_layer_precision(LAYER, known_T, known_A, known_B):
    args = [(LAYER, known_T, known_A, known_B, row, False)
            for row in range(known_A.shape[1])]
    out = map(improve_row_precision, args)
    results = list(out)
    new_A = np.array([r[0] for r in results], dtype=np.float64).T
    new_B = np.array([r[1] for r in results], dtype=np.float64)
    _utils.query_count += sum(r[2] for r in results)
    return new_A, new_B
'''
    open(rp_path, "w").write(new_rp)
    print("[OK] Patched refine_precision.py")

    # 4. robust_recovery_of_lastTwoLayers_guessed_d.py: column-normalized float64 output solve
    rl_path = os.path.join(src, "robust_recovery_of_lastTwoLayers_guessed_d.py")
    rl_src = open(rl_path, "r").read()
    old_rl = """        for i in range(neuron_num):
            for j in range(4):
                row_p, yi_p = pick_good_point(neuron_id=i, which_side=1, tol=0.1, index=index)
                hs.append(np.squeeze(row_p))
                ys.append(yi_p)

        # Always compute residual ourselves: np.linalg.lstsq leaves residuals empty
        # when the design matrix is rank-deficient (e.g. over-guessed width).
        a = np.array(hs, dtype=np.float64)
        b = np.array(ys, dtype=np.float64)[:, np.newaxis]
        soln, *_ = np.linalg.lstsq(a, b, rcond=None)
        residual = float(np.sum((b - a @ soln) ** 2))"""

    new_rl = """        n_per = max(8, int(np.ceil(64.0 / max(neuron_num, 1))))
        for i in range(neuron_num):
            for j in range(n_per):
                row_p, yi_p = pick_good_point(neuron_id=i, which_side=1, tol=0.1, index=index)
                hs.append(np.squeeze(row_p))
                ys.append(yi_p)

        # Column-normalized float64 least squares for high-precision output layer
        a = np.array(hs, dtype=np.float64)
        b = np.array(ys, dtype=np.float64)[:, np.newaxis]
        c_norms = np.linalg.norm(a, axis=0)
        c_norms = np.where(c_norms > 1e-15, c_norms, 1.0)
        a_norm = a / c_norms[np.newaxis, :]
        soln_norm, *_ = np.linalg.lstsq(a_norm, b, rcond=None)
        soln = soln_norm / c_norms[:, np.newaxis]
        residual = float(np.sum((b - a @ soln) ** 2))"""

    assert old_rl in rl_src, "Target block not found in robust_recovery_of_lastTwoLayers_guessed_d.py!"
    open(rl_path, "w").write(rl_src.replace(old_rl, new_rl, 1))
    print("[OK] Patched robust_recovery_of_lastTwoLayers_guessed_d.py")
    print("[ALL PATCHES APPLIED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
