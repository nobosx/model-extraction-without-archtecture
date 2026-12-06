"""
Persistent-Neuron Detection and Raw-Output Cross-Layer Extraction Prototype.

Runs strictly black-box against the repository's oracle (`run()`), KnownT,
sweep_for_critical_points, recover_one_sign (Neuron Wiggle),
probe_next_layer_weights, and try_solve_contractive_sign. Ground-truth weights
are used ONLY for final evaluation metrics (sign accuracy, principal angles,
and activation-rate verification).

Usage:
    PARAM_SEARCH_AT_LOCATION=1 python extensions/persistent-neurons/persistent_cross_layer_poc.py \
        [--repo-root <workspace_dir>] <gen|run> <sizes> <seed> <n_persist> <target_layer>

Note: <target_layer> is 0-indexed (0 = first hidden layer, 1 = second hidden layer).
"""
import os
import sys
import time
import pickle
import multiprocessing as mp
import numpy as np


def _find_repo_root(start_dir):
    cur = os.path.abspath(start_dir)
    for _ in range(6):
        if os.path.isfile(os.path.join(cur, "arch-recovery", "src", "global_vars.py")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    raise FileNotFoundError(
        "Could not locate arch-recovery/src/global_vars.py in parent directories. "
        "Pass --repo-root <path> explicitly."
    )


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = None
ARCH_DIR = None


def _configure_repo_root(repo_root_override=None):
    global REPO_ROOT, ARCH_DIR
    if repo_root_override:
        REPO_ROOT = os.path.abspath(repo_root_override)
    elif os.environ.get("REPO_ROOT"):
        REPO_ROOT = os.path.abspath(os.environ["REPO_ROOT"])
    else:
        REPO_ROOT = _find_repo_root(SCRIPT_DIR)
    ARCH_DIR = os.path.join(REPO_ROOT, "arch-recovery")
    if not os.path.isdir(os.path.join(ARCH_DIR, "src")):
        raise FileNotFoundError(f"Expected arch-recovery/src inside repo root: {REPO_ROOT}")
    if ARCH_DIR not in sys.path:
        sys.path.insert(0, ARCH_DIR)


def generate_persistent_model(sizes, seed, n_persist=1, target_layer=0, persist_bias=5e4):
    """
    Generate a balanced-bias victim model (matching Table 1's multi-output
    protocol) with `n_persist` strictly always-active persistent neurons
    injected into hidden layer `target_layer` (0-indexed).
      - For target_layer >= 1: strictly positive weights + bias=+1.0
        (mathematically always-active on ALL of R^{d_0} since h_{k-1} >= 0!).
      - For target_layer == 0: large positive bias (persist_bias=5e4) so the
        neuron never crosses zero anywhere in the [-1e3, 1e3] sweep domain.
    """
    rng = np.random.default_rng(seed)
    A, B = [], []
    # Calibration batch matching PARAM_SEARCH_AT_LOCATION=1 domain
    X_cal = rng.normal(0.0, 1.0, size=(8000, sizes[0]))
    H = X_cal.copy()

    n_layers = len(sizes) - 1
    for li in range(n_layers):
        d_in, d_out = sizes[li], sizes[li + 1]
        # Xavier-like scale matching train_models.py
        scale = np.sqrt(2.0 / d_in)
        W = rng.normal(0.0, scale, size=(d_in, d_out))
        if li < n_layers - 1:
            if li == target_layer and target_layer >= 1:
                for p in range(n_persist):
                    idx = d_out - n_persist + p
                    W[:, idx] = np.abs(rng.normal(0.0, scale, size=(d_in,))) + 0.25 * scale
            pre = H @ W
            # Median-balance every toggling neuron around 0
            b = -np.median(pre, axis=0)
            if li == target_layer:
                # Inject n_persist strictly persistent neurons at the last indices
                for p in range(n_persist):
                    idx = d_out - n_persist + p
                    b[idx] = 1.0 if target_layer >= 1 else persist_bias
            H = np.maximum(H @ W + b, 0.0)
        else:
            b = rng.normal(0.0, 0.1, size=(d_out,))
        A.append(W.astype(np.float64))
        B.append(b.astype(np.float64))

    # Verify activation rates on both normal (sigma=1.5) and wide sweep (sigma=1500) points
    X_chk = rng.normal(0.0, 1.5, size=(50000, sizes[0]))
    X_wide = rng.normal(0.0, 1500.0, size=(20000, sizes[0]))
    H = X_chk.copy()
    Hw = X_wide.copy()
    print(f"\n[ModelGen] sizes={sizes} seed={seed} target_layer={target_layer} n_persist={n_persist}")
    for li in range(n_layers - 1):
        pre = H @ A[li] + B[li]
        pre_w = Hw @ A[li] + B[li]
        rates = np.mean(pre > 0, axis=0)
        rates_w = np.mean(pre_w > 0, axis=0)
        min_pre = np.min(pre, axis=0)
        min_pre_w = np.min(pre_w, axis=0)
        print(f"  Layer {li} (width={sizes[li+1]}): act_rate min={rates.min():.4f} max={rates.max():.4f}")
        if li == target_layer:
            tog = rates[:-n_persist]
            per = rates[-n_persist:]
            per_w = rates_w[-n_persist:]
            print(f"    toggling ({len(tog)}): [{tog.min():.4f}, {tog.max():.4f}]")
            print(f"    persistent ({len(per)}): normal={per} (min_pre={min_pre[-n_persist:]}) | "
                  f"wide(1500)={per_w} (min_pre={min_pre_w[-n_persist:]})")
            assert np.all(per == 1.0) and np.all(per_w == 1.0), "Persistent neurons were not 100% active!"
            assert tog.min() > 0.25 and tog.max() < 0.75, "Toggling neurons not balanced!"
        H = np.maximum(pre, 0.0)
        Hw = np.maximum(pre_w, 0.0)

    models_dir = os.path.join(REPO_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, f"{seed}_{'-'.join(map(str, sizes))}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump([A, B], f)
    print(f"[ModelGen] Saved to {out_path}")
    return out_path


def get_exact_input_normal(point, dim, run_fn, eps=1e-5):
    """
    Black-box exact input-space signed gradient-jump normal at a critical point `point`
    using batched second directional derivatives along coordinate axes.
    Returns unit vector g (shape (dim,)) or None if inconsistent / near-zero.
    """
    eps2 = eps / 3.0
    # 1. Unsigned second derivatives along all coordinate axes in ONE batch
    eye = np.eye(dim, dtype=np.float64)
    # Shape: (dim, 4, dim)
    offsets = np.stack([
        eye * (eps - eps2),
        eye * eps,
        -eye * (eps - eps2),
        -eye * eps,
    ], axis=1)
    pts = point[None, None, :] + offsets  # (dim, 4, dim)
    out = run_fn(pts.reshape(-1, dim))[:, 0].reshape(dim, 4)
    mask = np.array([1.0, -1.0, 1.0, -1.0])
    raw = (out @ mask) / eps  # (dim,)

    ref_idx = int(np.argmax(np.abs(raw)))
    if abs(raw[ref_idx]) < 1e-6:
        return None

    # 2. Orient every coordinate against ref_idx via (e_i + e_ref)/2 in ONE batch
    dirs = 0.5 * (eye + eye[ref_idx][None, :])  # (dim, dim)
    offsets2 = np.stack([
        dirs * (eps - eps2),
        dirs * eps,
        -dirs * (eps - eps2),
        -dirs * eps,
    ], axis=1)
    pts2 = point[None, None, :] + offsets2
    out2 = run_fn(pts2.reshape(-1, dim))[:, 0].reshape(dim, 4)
    both = (out2 @ mask) / eps

    signed = np.empty(dim, dtype=np.float64)
    r0 = raw[ref_idx]
    for i in range(dim):
        if i == ref_idx:
            signed[i] = r0
            continue
        ri = raw[i]
        bi = both[i]
        pos_err = abs(abs(r0 + ri) / 2.0 - abs(bi))
        neg_err = abs(abs(r0 - ri) / 2.0 - abs(bi))
        scale = max(abs(r0), abs(ri), 1e-6)
        if min(pos_err, neg_err) > 1e-3 * scale and min(pos_err, neg_err) > 1e-4:
            return None
        signed[i] = ri if pos_err < neg_err else -ri

    nrm = np.linalg.norm(signed)
    if nrm < 1e-10:
        return None
    return signed / nrm


def prefix_jacobian(known_T, x):
    """
    Compute exact local Jacobian F^{(k-1)}_x of known_T (with ReLU masks at x).
    Returns matrix of shape (d_{k-1}, d_0). For empty known_T, returns I_{d_0}.
    """
    d0 = x.shape[0]
    J = np.eye(d0, dtype=np.float64)
    h = x.astype(np.float64).copy()
    for A_l, B_l in zip(known_T.A, known_T.B):
        pre = h @ A_l + B_l
        act = (pre > 0).astype(np.float64)
        # J_new = diag(act) @ A_l.T @ J
        J = (A_l.T @ J) * act[:, None]
        h = np.maximum(pre, 0.0)
    return J, h


def build_cross_matrices(points, normals, known_T, cand_A, cand_B):
    """
    For each critical point X_t with unit input normal g_t, build:
      J_t = [F^{(k, cand)}_t ; F^{(k-1)}_t]  in R^{(d_tilde + d_{k-1}) x d_0}
      M_t = J_t J_t^T / tr(M_t)
      L_t = M_t - (J_t g_t)(J_t g_t)^T / tr(M_t)
    Also returns boolean active-mask array for candidate layer-k neurons (N, d_tilde)
    and layer-(k-1) neurons (N, d_{k-1}).
    """
    N = len(points)
    d_tilde = cand_A.shape[1]
    d_prev = cand_A.shape[0]
    D = d_tilde + d_prev

    Ms = np.zeros((N, D, D), dtype=np.float64)
    Ls = np.zeros((N, D, D), dtype=np.float64)
    act_k = np.zeros((N, d_tilde), dtype=bool)
    act_prev = np.zeros((N, d_prev), dtype=bool)

    for t in range(N):
        J_prev, h_prev = prefix_jacobian(known_T, points[t])  # (d_prev, d0)
        act_prev[t] = (np.linalg.norm(J_prev, axis=1) > 1e-12)
        pre_k = h_prev @ cand_A + cand_B  # (d_tilde,)
        mk = (pre_k > 0)
        act_k[t] = mk
        J_k = (cand_A.T @ J_prev) * mk[:, None]  # (d_tilde, d0)
        J = np.vstack([J_k, J_prev])  # (D, d0)
        M_t = J @ J.T
        tr = float(np.trace(M_t))
        if tr <= 1e-20:
            tr = 1.0
        u_t = J @ normals[t]
        L_t = M_t - np.outer(u_t, u_t)
        Ms[t] = M_t / tr
        Ls[t] = L_t / tr

    return Ms, Ls, act_k, act_prev


def unified_consistency(Ms, Ls, idxs, eps=1e-10):
    """
    Raw-output adaptation of Ito, Miura, and Todo (CRYPTO 2026) Algorithm 3 (IsUnifiedConsistent):
      Solve M v = lambda (L + eps I) v, AND enforce per-point non-degeneracy:
        - Every point t in `idxs` must have nontrivial energy (v1^T M_t v1 > 1e-6)
          (eliminates trivial kernel vectors such as [e_j, -A_j] or [e_j, 0]).
        - Every point t in `idxs` must individually align with g_t:
          max_pt_score = max_t (v1^T L_t v1 / (v1^T M_t v1)).
    Returns (max_pt_score, gap, v1, lam1, min_energy).
    """
    M = np.sum(Ms[idxs], axis=0)
    L = np.sum(Ls[idxs], axis=0)
    D = M.shape[0]
    L_reg = 0.5 * (L + L.T) + eps * np.eye(D)
    M_sym = 0.5 * (M + M.T)
    import scipy.linalg
    try:
        evals, evecs = scipy.linalg.eigh(M_sym, L_reg)
    except scipy.linalg.LinAlgError:
        return 1.0, 1.0, np.zeros(D), 0.0, 0.0
    lam1 = float(evals[-1])
    lam2 = float(evals[-2]) if D >= 2 else 1e-30
    v1 = evecs[:, -1]
    v1 = v1 / max(np.linalg.norm(v1), 1e-30)
    # Per-point energy & alignment check (vectorized over idxs)
    M_sub = Ms[idxs]
    L_sub = Ls[idxs]
    dens = np.einsum("i,nij,j->n", v1, M_sub, v1)
    nums = np.einsum("i,nij,j->n", v1, L_sub, v1)
    min_energy = float(np.min(dens))
    if min_energy <= 1e-6:
        return 1.0, 1.0, v1, lam1, min_energy
    pt_scores = np.maximum(nums, 0.0) / dens
    max_pt_score = float(np.max(pt_scores))
    gap = lam1 / max(lam2, 1e-30)
    return max_pt_score, gap, v1, lam1, min_energy


def is_on_known_layers(known_T_full, x, tol=1e-4):
    """Pure black-box check: return True if x lies on any hyperplane of known_T_full."""
    h = x.astype(np.float64).copy()
    for A_l, B_l in zip(known_T_full.A, known_T_full.B):
        pre = h @ A_l + B_l
        # Scale-invariant distance to hyperplane
        col_norms = np.maximum(np.linalg.norm(A_l, axis=0), 1e-12)
        if np.min(np.abs(pre) / col_norms) < tol:
            return True
        h = np.maximum(pre, 0.0)
    return False


def cluster_cross_layer(Ms, Ls, act_k, act_prev, target_layer=0,
                        score_tol=1e-5, gap_tol=1e3, min_cluster_size=12):
    """
    Multi-point unified-consistency clustering (Ito, Miura, and Todo, CRYPTO 2026, Alg. 3 adapted to
    raw-output):
    - Pairwise pre-screen using `score < 1e-4` -> confirm consistent triple (L0)
      or 5-tuple (L>=1, ensuring overdetermined constraints for D = d_k + d_{k-1})
      -> greedily expand while enforcing BOTH per-point alignment
      `max_pt_score < score_tol` and `min_energy > 1e-6`, and checking strong
      eigenvalue gap `gap > gap_tol` & size >= min_cluster_size.
    """
    N = Ms.shape[0]
    unassigned = list(range(N))
    clusters = []

    while len(unassigned) >= min_cluster_size:
        seed_idx = unassigned[0]
        rest = unassigned[1:]
        found_seed = None

        # Pre-screen partners that are pairwise consistent with seed_idx
        pair_cands = []
        for j in rest:
            sc, gp, _, _, me = unified_consistency(Ms, Ls, [seed_idx, j])
            if sc < 1e-4 and me > 1e-6:
                pair_cands.append((sc, -gp, j))
        pair_cands.sort()
        top_j = [item[2] for item in pair_cands[:45]]

        if target_layer == 0:
            # Find a consistent triple (seed_idx, a, b)
            for ia in range(len(top_j)):
                a = top_j[ia]
                for ib in range(ia + 1, len(top_j)):
                    b = top_j[ib]
                    sc, gp, _, _, me = unified_consistency(Ms, Ls, [seed_idx, a, b])
                    if sc < score_tol and me > 1e-6:
                        found_seed = [seed_idx, a, b]
                        break
                if found_seed is not None:
                    break
        else:
            # Layer >= 1: find an overdetermined consistent 5-tuple (seed_idx, a, b, c, d)
            for ia in range(len(top_j)):
                a = top_j[ia]
                for ib in range(ia + 1, len(top_j)):
                    b = top_j[ib]
                    sc3, _, _, _, me3 = unified_consistency(Ms, Ls, [seed_idx, a, b])
                    if sc3 < 1e-4 and me3 > 1e-6:
                        for ic in range(ib + 1, len(top_j)):
                            c = top_j[ic]
                            sc4, _, _, _, me4 = unified_consistency(Ms, Ls, [seed_idx, a, b, c])
                            if sc4 < score_tol and me4 > 1e-6:
                                for id_ in range(ic + 1, len(top_j)):
                                    d = top_j[id_]
                                    sc5, gp5, _, _, me5 = unified_consistency(
                                        Ms, Ls, [seed_idx, a, b, c, d])
                                    if sc5 < score_tol and me5 > 1e-6:
                                        found_seed = [seed_idx, a, b, c, d]
                                        break
                                if found_seed is not None:
                                    break
                        if found_seed is not None:
                            break
                if found_seed is not None:
                    break

        if found_seed is None:
            unassigned.pop(0)
            continue

        # Greedily expand cluster: require per-point alignment < score_tol!
        cur = list(found_seed)
        cur_set = set(cur)
        sc_cur, gp_cur, v_cur, _, _ = unified_consistency(Ms, Ls, cur)

        for _pass in range(2):
            added_any = False
            for j in list(unassigned):
                if j in cur_set:
                    continue
                if gp_cur > gap_tol:
                    den_j = float(v_cur @ Ms[j] @ v_cur)
                    if den_j <= 1e-6:
                        continue
                    sc_j = float(v_cur @ Ls[j] @ v_cur) / den_j
                    if sc_j > 1e-2:
                        continue
                sc_new, gp_new, v_new, _, me_new = unified_consistency(Ms, Ls, cur + [j])
                if sc_new < score_tol and me_new > 1e-6:
                    cur.append(j)
                    cur_set.add(j)
                    sc_cur, gp_cur, v_cur = sc_new, gp_new, v_new
                    added_any = True
            if not added_any:
                break

        ak = act_k[cur]
        all_k_toggle = bool(np.all((np.sum(ak, axis=0) >= 3) & (np.sum(~ak, axis=0) >= 3)))
        ap = act_prev[cur]
        min_prev_req = 3 if target_layer == 0 else 4
        all_prev_seen = bool(np.all(np.sum(ap, axis=0) >= min_prev_req))
        if len(cur) >= min_cluster_size and gp_cur > gap_tol and all_k_toggle and all_prev_seen:
            clusters.append({
                "idxs": cur,
                "size": len(cur),
                "score": sc_cur,
                "gap": gp_cur,
                "v": v_cur,
                "all_k_toggle": all_k_toggle,
                "all_prev_seen": all_prev_seen,
            })
            unassigned = [u for u in unassigned if u not in cur_set]
        else:
            unassigned.pop(0)

    return clusters


def run_poc(sizes_str, seed, n_persist, target_layer):
    # Initialize repo globals cleanly by setting sys.argv
    sys.argv = [os.path.abspath(__file__), sizes_str, str(seed)]
    os.environ["PARAM_SEARCH_AT_LOCATION"] = "1"

    import src.global_vars as gv
    import src.utils as utils
    from src.utils import KnownT
    from src.global_vars import __cheat_A, __cheat_B, DIM, sizes
    from src.find_witnesses import sweep_for_critical_points
    from src.attack_unknown_arch import (
        PhaseAState, collect_until_first_valid, ensure_top_k_valid,
        _check_quality_aligned, signs_after_refine,
    )
    from src.layer_recovery_unknown_arch import (
        materialize_top_d_clusters, is_valid_cluster,
    )
    from src.refine_precision import improve_layer_precision
    from src.sign_recovery import try_solve_contractive_sign
    from src.neuron_wiggle import recover_one_sign
    from src.probe_next_layer import probe_next_layer_weights, last_row_relative_norm
    from src.hyperplane_normal import get_second_grad_unsigned
    import src.layer_recovery_guessed_d as lrg

    n_workers = int(os.environ.get("POOL_WORKERS", "4"))
    gv.pool.append(mp.Pool(n_workers))
    np.random.seed(12345 + seed)
    t0 = time.time()

    d_true = sizes[target_layer + 1]
    d_tog = d_true - n_persist
    print("=" * 72)
    print(f"PERSISTENT-NEURON PoC: sizes={sizes_str} seed={seed} target_layer={target_layer} "
          f"(d_true={d_true}: {d_tog} toggling + {n_persist} persistent)")
    print("=" * 72)

    extracted_A, extracted_B = [], []
    aligned_A = [np.array(a, copy=True) for a in __cheat_A]
    aligned_B = [np.array(b, copy=True) for b in __cheat_B]

    # If target_layer > 0, recover preceding layer(s) black-box first!
    for li in range(target_layer):
        print(f"\n[Prefix] Black-box recovering clean layer {li} (width={sizes[li+1]})...")
        known_T_pre = KnownT(extracted_A, extracted_B)
        st = PhaseAState(li, known_T_pre, [])
        collect_until_first_valid(st)
        d_pre = sizes[li + 1]
        ok, forced = ensure_top_k_valid(st, d_pre)
        assert ok and forced is None, f"Prefix layer {li} failed ensure_top_k_valid"
        norm_p, bias_p = materialize_top_d_clusters(
            st.clusters, st.ratios, st.all_criticals, st.all_ratios,
            known_T_pre, li, d_pre)
        norm_p_ref, bias_p_ref = improve_layer_precision(li, known_T_pre, norm_p, bias_p)
        signs_p = try_solve_contractive_sign(
            known_T_pre, norm_p_ref, bias_p_ref, li,
            cluster_points_list=[st.points_of(j) for j in range(d_pre)])
        assert signs_p is not None, f"Prefix layer {li} sign recovery failed!"
        signs_p = np.array(signs_p, dtype=np.float64)
        final_A = norm_p_ref * signs_p[None, :]
        final_B = bias_p_ref * signs_p
        extracted_A.append(final_A)
        extracted_B.append(final_B)
        _check_quality_aligned(li, final_A, final_B, aligned_A, aligned_B, tag="prefix")
        # Eval-only: align aligned_A[li] columns & aligned_A[li+1] rows into recovered basis
        # so ground-truth persistent span evaluation matches extracted_A[li]'s ordering/scaling!
        perm_idx = []
        scales = []
        for col_i in range(d_pre):
            best_j, best_e, best_r = None, np.inf, 1.0
            for col_j in range(d_pre):
                r = float(np.median(aligned_A[li][:, col_j] / np.where(np.abs(final_A[:, col_i]) > 1e-12, final_A[:, col_i], np.nan)))
                e = float(np.linalg.norm(aligned_A[li][:, col_j] - r * final_A[:, col_i]) / np.linalg.norm(aligned_A[li][:, col_j]))
                if e < best_e:
                    best_j, best_e, best_r = col_j, e, r
            perm_idx.append(best_j)
            scales.append(best_r)
        scales_arr = np.array(scales, dtype=np.float64)
        aligned_A[li] = aligned_A[li][:, perm_idx] / scales_arr[None, :]
        aligned_B[li] = aligned_B[li][perm_idx] / scales_arr
        aligned_A[li + 1] = aligned_A[li + 1][perm_idx, :] * scales_arr[:, None]

    known_T = KnownT(extracted_A, extracted_B)

    # ------------------------------------------------------------------
    # PHASE A on target_layer (contains n_persist persistent neurons)
    # ------------------------------------------------------------------
    print(f"\n[Target Layer {target_layer}] Running Phase A critical-point collection...")
    state = PhaseAState(target_layer, known_T, [])
    state.cluster_count = 600 if target_layer == 0 else 1000
    state.recluster()
    n_valid_init = sum(1 for c, r in zip(state.clusters, state.ratios) if is_valid_cluster(r, c))
    print(f"[Target Layer {target_layer}] Valid clusters found: {n_valid_init} "
          f"(top cluster sizes: {[len(c) for c in state.clusters[:d_true+3]]})")
    ok, forced = ensure_top_k_valid(state, d_tog)
    assert ok and forced is None, f"Could not find {d_tog} valid toggling clusters!"

    A_tog, B_tog = materialize_top_d_clusters(
        state.clusters, state.ratios, state.all_criticals, state.all_ratios,
        known_T, target_layer, d_tog)
    A_tog_ref, B_tog_ref = improve_layer_precision(target_layer, known_T, A_tog, B_tog)

    # Check which ground-truth neurons were matched (eval only!)
    true_A_k = aligned_A[target_layer]
    matched_true_js = []
    for i in range(d_tog):
        best_j, best_err = None, np.inf
        for j in range(d_true):
            ratio = np.median(true_A_k[:, j] / A_tog_ref[:, i])
            err = np.sum((true_A_k[:, j] - ratio * A_tog_ref[:, i]) ** 2) / np.sum(true_A_k[:, j] ** 2)
            if err < best_err:
                best_j, best_err = j, err
        matched_true_js.append((best_j, float(best_err ** 0.5)))
    matched_set = {j for j, e in matched_true_js if e < 1e-2}
    missing_set = sorted(set(range(d_true)) - matched_set)
    print(f"[Eval] Phase A matched {len(matched_set)}/{d_true} true neurons; "
          f"unrecovered indices={missing_set} (expected persistent={list(range(d_tog, d_true))})")
    assert missing_set == list(range(d_tog, d_true)), f"Unexpected missing set: {missing_set}"

    # ------------------------------------------------------------------
    # PART 1: DETECTION TEST (Both Sign-based and Signature-based Routes)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("PART 1: DETECTION TEST (Existing Framework Behavior)")
    print("-" * 60)

    # 1A. Sign-based route: test d' = d_tog - 1 and d' = d_tog (and d_tog + 1 if valid)
    sign_results = {}
    for d_try in [max(1, d_tog - 2), d_tog - 1, d_tog]:
        A_sub, B_sub = A_tog_ref[:, :d_try], B_tog_ref[:d_try]
        res_s = try_solve_contractive_sign(
            known_T, A_sub, B_sub, target_layer,
            cluster_points_list=[state.points_of(j) for j in range(d_try)])
        sign_results[d_try] = ("ACCEPTED" if res_s is not None else "REJECTED")
    print(f"[Part 1A - Sign-based] Width verdicts: {sign_results}")

    # 1B. Neuron Wiggle on the d_tog toggling neurons (verify Wiggle still works!)
    wiggle_signs = []
    for j in range(d_tog):
        s, _, _ = recover_one_sign(
            known_T, A_tog_ref, B_tog_ref, j,
            cluster_points=state.points_of(j), n_exp=400)
        wiggle_signs.append(s)
    wiggle_signs = np.array(wiggle_signs, dtype=np.float64)
    # Verify Wiggle sign accuracy against aligned ground truth (eval only)
    wiggle_correct = 0
    for i in range(d_tog):
        j_true = matched_true_js[i][0]
        signed_col = A_tog_ref[:, i] * wiggle_signs[i]
        ratio = np.median(true_A_k[:, j_true] / signed_col)
        if ratio > 0:
            wiggle_correct += 1
    print(f"[Part 1B - Wiggle] Sign accuracy on {d_tog} toggling neurons "
          f"(with {n_persist} persistent in same layer): {wiggle_correct}/{d_tog}")

    # Build a fake toggling neuron for over-guessing tests (d' = d_tog + 1):
    # Prefer an actual extra valid cluster from Phase A if one exists;
    # otherwise synthesize a generic balanced toggling fake hyperplane.
    fake_source = None
    if len(state.clusters) > d_tog and is_valid_cluster(state.ratios[d_tog], state.clusters[d_tog]):
        A_plus1, B_plus1 = materialize_top_d_clusters(
            state.clusters, state.ratios, state.all_criticals, state.all_ratios,
            known_T, target_layer, d_tog + 1)
        fake_w = A_plus1[:, -1]
        fake_b = B_plus1[-1]
        fake_source = "PhaseA_extra_cluster"
    else:
        rng_f = np.random.default_rng(777 + seed)
        d_prev = A_tog_ref.shape[0]
        fake_w = rng_f.normal(0.0, 1.0, size=(d_prev,))
        fake_w /= np.linalg.norm(fake_w)
        # Center bias on known_T hidden states so fake neuron genuinely toggles (~50% active)
        X_tmp = rng_f.normal(0.0, 1.0, size=(2000, DIM))
        H_tmp = np.asarray(known_T.forward(X_tmp, with_relu=True), dtype=np.float64)
        fake_b = -float(np.median(H_tmp @ fake_w))
        fake_source = "synthetic_toggling_fake"
    print(f"[Setup] Over-guess fake neuron source: {fake_source}")

    A_signed_tog = A_tog_ref * wiggle_signs[None, :]
    B_signed_tog = B_tog_ref * wiggle_signs

    A_signed_over = np.column_stack([A_signed_tog, fake_w])
    B_signed_over = np.append(B_signed_tog, fake_b)

    # 1C. Standard Signature-based probe (probe_next_layer_weights + lstsq residual check)
    for label, A_try, B_try in [
        (f"d'={d_tog} (all toggling)", A_signed_tog, B_signed_tog),
        (f"d'={d_tog+1} (+1 fake)", A_signed_over, B_signed_over),
    ]:
        known_T_try = known_T.extend_by(A_try, B_try)
        W_next, rstate = probe_next_layer_weights(known_T_try, target_layer + 1, count=150)
        rho = last_row_relative_norm(W_next)
        # Measure overdetermined lstsq relative residuals on 30 fresh layer-(k+1) points
        pts_res = rstate["critical_points"][:30]
        rel_res_list = []
        for pt in pts_res:
            h_active = int(np.sum(known_T_try.forward(pt) != 0))
            if h_active == 0:
                continue
            d_mat = np.sign(np.random.normal(0, 1, size=(h_active + 3, DIM)))
            ys = []
            ok_pt = True
            for ri in range(d_mat.shape[0]):
                rv = get_second_grad_unsigned(pt, d_mat[ri], 1e-5, 1e-5 / 3.0)
                if ri > 0:
                    bv = get_second_grad_unsigned(pt, 0.5 * (d_mat[ri] + d_mat[0]), 1e-5, 1e-5 / 3.0)
                    pe = abs(abs(ys[0] + rv) / 2.0 - abs(bv))
                    ne = abs(abs(ys[0] - rv) / 2.0 - abs(bv))
                    if pe > 1e-4 and ne > 1e-4:
                        ok_pt = False
                        break
                    if ne < pe:
                        rv = -rv
                ys.append(rv)
            if not ok_pt:
                continue
            H_mat = np.array(known_T_try.forward_at(pt, d_mat), dtype=np.float64)
            col_z = np.mean(np.abs(H_mat) < 1e-8, axis=0) > 0.5
            H_act = H_mat[:, ~col_z]
            ys_arr = np.array(ys, dtype=np.float64)
            if H_act.shape[1] == 0 or np.linalg.norm(ys_arr) < 1e-10:
                continue
            sol, _, rk, _ = np.linalg.lstsq(H_act, ys_arr, rcond=1e-6)
            if rk == H_act.shape[1]:
                rel_res = float(np.linalg.norm(H_act @ sol - ys_arr) / np.linalg.norm(ys_arr))
                rel_res_list.append(rel_res)
        med_res = float(np.median(rel_res_list)) if rel_res_list else float("nan")
        print(f"[Part 1C - Sig-based] {label}: clusters={W_next.shape[1]} "
              f"cluster_sum={rstate['cluster_sum']} rho={rho:.3e} "
              f"median_lstsq_rel_res={med_res:.3e} (n={len(rel_res_list)})")

    # ------------------------------------------------------------------
    # PART 2: RAW-OUTPUT CROSS-LAYER EXTRACTION + ZERO-SUFFIX PoC
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("PART 2: RAW-OUTPUT CROSS-LAYER EXTRACTION + ZERO-SUFFIX PoC")
    print("-" * 60)

    # Collect black-box critical points strictly AFTER known_T_tog (layer >= k+1) and their input normals
    known_T_tog = known_T.extend_by(A_signed_tog, B_signed_tog)
    n_target_pts = 200 if target_layer == 0 else 260
    q_before = utils.query_count
    crit_stream = sweep_for_critical_points(gv.PARAM_SEARCH_AT_LOCATION, known_T_tog)
    raw_pts = []
    raw_normals = []
    seen_keys = set()
    attempts = 0
    while len(raw_pts) < n_target_pts and attempts < n_target_pts * 16:
        attempts += 1
        try:
            p = next(crit_stream)
        except StopIteration:
            crit_stream = sweep_for_critical_points(gv.PARAM_SEARCH_AT_LOCATION, known_T_tog)
            p = next(crit_stream)
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        if is_on_known_layers(known_T_tog, p, tol=1e-4):
            continue
        key = tuple(np.round(p * 1e6).astype(np.int64))
        if key in seen_keys:
            continue
        g = get_exact_input_normal(p, DIM, utils.run, eps=1e-5)
        if g is None:
            continue
        seen_keys.add(key)
        raw_pts.append(p)
        raw_normals.append(g)
    q_cross_pts = utils.query_count - q_before
    print(f"[Part 2] Collected {len(raw_pts)} valid layer>={target_layer+1} critical points + exact input normals "
          f"(queries={q_cross_pts})")

    # Ground-truth persistent weight matrix in layer-(k-1) aligned basis (eval only!)
    true_P = aligned_A[target_layer][:, d_tog:]  # shape (d_{k-1}, n_persist)

    # Test 3 width guesses: under (d_tog - 1), exact (d_tog), over (d_tog + 1 with fake neuron)
    cases = [
        ("UNDER (d_tog - 1)", A_signed_tog[:, :-1], B_signed_tog[:-1]),
        ("EXACT (d_tog)", A_signed_tog, B_signed_tog),
        ("OVER  (d_tog + 1, +fake)", A_signed_over, B_signed_over),
    ]

    for cname, A_c, B_c in cases:
        t_c = time.time()
        d_c = A_c.shape[1]
        Ms, Ls, act_k, act_prev = build_cross_matrices(
            raw_pts, raw_normals, known_T, A_c, B_c)
        clusters = cluster_cross_layer(
            Ms, Ls, act_k, act_prev, target_layer=target_layer,
            score_tol=1e-5, gap_tol=1e3, min_cluster_size=12)

        # Keep clusters with full toggling coverage on candidate layer-k neurons
        valid_cl = [c for c in clusters if c["all_k_toggle"] and c["all_prev_seen"]]
        print(f"\n[Cross-Layer | {cname} (d'={d_c})] "
              f"clusters={len(clusters)} valid_toggle_clusters={len(valid_cl)} "
              f"time={time.time() - t_c:.2f}s")
        if valid_cl:
            scores = [c["score"] for c in valid_cl]
            gaps = [c["gap"] for c in valid_cl]
            sizes_cl = [c["size"] for c in valid_cl]
            print(f"  cluster sizes={sizes_cl}")
            print(f"  score range=[{min(scores):.2e}, {max(scores):.2e}] | "
                  f"gap range=[{min(gaps):.2e}, {max(gaps):.2e}]")

            # Layer-k weight matrix W_k (d_c, n_cl) and cross-layer bypass C_mat (d_prev, n_cl)
            W_k = np.column_stack([c["v"][:d_c] for c in valid_cl])
            C_mat = np.column_stack([c["v"][d_c:] for c in valid_cl])

            # Coordinate-wise relative norms rho_{k,j} (normalized by mean layer-k col norm)
            mean_col = float(np.mean(np.linalg.norm(W_k, axis=0)))
            row_rhos = np.linalg.norm(W_k, axis=1) / max(mean_col, 1e-30)
            last_vals = [float(f"{abs(x):.2e}") for x in (W_k[-1, :] / max(mean_col, 1e-30))]
            print(f"  layer-k row rhos: real min={row_rhos[:min(d_tog, d_c)].min():.3e} "
                  f"max={row_rhos[:min(d_tog, d_c)].max():.3e} | "
                  f"last_row rho={row_rhos[-1]:.3e} (per-cluster={last_vals})")

            # SVD of cross-layer bypass matrix C_mat -> persistent neuron count & span!
            U, S, _ = np.linalg.svd(C_mat, full_matrices=False)
            top_s = S[:min(6, len(S))]
            print(f"  C_mat ({C_mat.shape}) top singular values: "
                  f"{[float(f'{x:.3e}') for x in top_s]}")
            if len(S) > n_persist:
                ratio_p = float(S[n_persist - 1] / max(S[n_persist], 1e-30))
                print(f"  SVD gap sigma_{n_persist}/sigma_{n_persist+1} = {ratio_p:.3e}")
            if C_mat.shape[1] >= n_persist:
                import scipy.linalg
                angles = scipy.linalg.subspace_angles(U[:, :n_persist], true_P)
                max_ang = float(np.max(angles))
                print(f"  Principal angle vs true persistent span (p={n_persist}): "
                      f"max={max_ang:.3e} rad ({np.degrees(max_ang):.3e} deg)")

    print(f"\n[Done] Total elapsed={time.time() - t0:.1f}s")
    gv.pool[0].close()
    gv.pool[0].join()


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(
            "Usage: python persistent_cross_layer_poc.py [--repo-root <dir>] "
            "<gen|run> <sizes> <seed> <n_persist> <target_layer>"
        )
        sys.exit(0)

    repo_root_override = None
    if args[0] == "--repo-root":
        if len(args) < 2:
            raise ValueError("--repo-root requires a path argument")
        repo_root_override = args[1]
        args = args[2:]

    if len(args) != 5:
        raise ValueError(
            "Expected 5 positional arguments: <gen|run> <sizes> <seed> <n_persist> <target_layer>"
        )

    _configure_repo_root(repo_root_override)
    mode, sizes_str, seed_s, n_persist_s, target_layer_s = args
    seed = int(seed_s)
    n_persist = int(n_persist_s)
    target_layer = int(target_layer_s)

    if mode == "gen":
        sizes = list(map(int, sizes_str.split("-")))
        generate_persistent_model(sizes, seed, n_persist=n_persist, target_layer=target_layer)
    elif mode == "run":
        run_poc(sizes_str, seed, n_persist=n_persist, target_layer=target_layer)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
