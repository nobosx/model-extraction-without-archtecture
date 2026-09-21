"""
Persistent Phase-A cache for repeated attacks on the same network.

For each (model, layer) the cache stores the collected critical points and
the (ratio, point) pairs, organized together with the clustering they
produced (kept for reference/inspection; clustering itself is always redone
since program changes may alter it).

Reuse rules:
- layer 0 (empty prefix): ratios are prefix-independent -> points and ratios
  are both reused; Phase A becomes nearly free on rerun.
- deeper layers: ratios depend on the recovered prefix. They are reused only
  when the prefix fingerprint (bit-exact hash of the committed A/B) matches;
  otherwise only the critical points are reused (sweep stream replay) and
  ratios are recomputed under the current prefix.

Cache location: tmp/phaseA_cache/{model_seed}_{sizes_tag}/layer_{i}.pkl
Delete the directory to invalidate. Note: reruns with a warm cache consume
RNG differently (cached points are not re-swept), so trajectories are not
bit-identical to a cold run.
"""
import hashlib
import os
import pickle

import numpy as np

from src.global_vars import sizes

CACHE_DIR = os.path.join("tmp", "phaseA_cache")


def _model_tag():
    from src.global_vars import seed as model_seed
    return f"{model_seed}_{'-'.join(map(str, sizes))}"


def cache_path(layer_i, tag=None):
    tag = tag or _model_tag()
    return os.path.join(CACHE_DIR, tag, f"layer_{layer_i}.pkl")


def prefix_fingerprint(known_T):
    """Bit-exact hash of the recovered prefix weights."""
    h = hashlib.sha256()
    for a, b in zip(known_T.A, known_T.B):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
        h.update(np.ascontiguousarray(np.asarray(b, dtype=np.float64)).tobytes())
    return h.hexdigest()


def save_phaseA(layer_i, known_T, state):
    """Persist the layer's collected points, (ratio, point) pairs and the
    clustering (for reference). Call once per layer after Phase A settles."""
    path = cache_path(layer_i)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "layer": layer_i,
        "prefix_fp": prefix_fingerprint(known_T),
        "points": [np.asarray(p, dtype=np.float64) for p in state.point_list],
        "ratio_points": [(np.asarray(r, dtype=np.float64),
                          np.asarray(p, dtype=np.float64))
                         for r, p in state.cached],
        "clusters": [list(map(int, c)) for c in state.clusters],
        "cluster_count": int(state.cluster_count),
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"[cache] saved Phase A layer {layer_i}: "
          f"{len(payload['points'])} points, {len(payload['ratio_points'])} "
          f"ratio points -> {path}")


def load_phaseA(layer_i, known_T):
    """
    Load cached Phase A data for (model, layer_i). Returns
    (points, ratio_points) to warm-start PhaseAState; ratio_points is empty
    when the current prefix does not match the cached fingerprint (deep
    layers with a different recovered prefix). Returns (None, None) if no
    usable cache exists.
    """
    path = cache_path(layer_i)
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        payload = pickle.load(f)
    points = payload["points"]
    if layer_i == 0:
        ratio_points = payload["ratio_points"]
    else:
        ratio_points = (payload["ratio_points"]
                        if payload["prefix_fp"] == prefix_fingerprint(known_T)
                        else [])
    print(f"[cache] loaded Phase A layer {layer_i}: {len(points)} points, "
          f"{len(ratio_points)} reusable ratio points"
          + ("" if ratio_points or layer_i == 0 else
             " (prefix changed; ratios will be recomputed)"))
    return points, ratio_points
