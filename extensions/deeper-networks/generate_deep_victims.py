"""
Generate the six balanced-bias 4-6 hidden-layer multi-output victim models
used in the deeper-network evaluation.

Presets:
  203  30-20-16-12-10-10        (4 hidden layers, contractive)
  105  40-30-20-15-10-10        (4 hidden layers, wider contractive)
  703  24-16-16-16-16-10        (4 hidden layers, constant-width)
  302  36-28-22-16-12-8-10      (5 hidden layers, wider contractive)
  404  34-26-20-15-10-8-10      (5 hidden layers, contractive)
  605  40-30-24-18-14-10-8-10   (6 hidden layers, contractive)

Usage:
    python extensions/deeper-networks/generate_deep_victims.py --repo-dir <workspace_copy>
    python extensions/deeper-networks/generate_deep_victims.py --repo-dir <workspace_copy> --models 203 404 605
"""
import argparse
import os
import pickle
import subprocess
import sys

import numpy as np

PRESETS = {
    "203": ("30-20-16-12-10-10", 203, "train_balanced"),
    "105": ("40-30-20-15-10-10", 105, "train_balanced"),
    "703": ("24-16-16-16-16-10", 703, "train_balanced"),
    "302": ("36-28-22-16-12-8-10", 302, "train_balanced"),
    "404": ("34-26-20-15-10-8-10", 404, "train_balanced"),
    "605": ("40-30-24-18-14-10-8-10", 605, "he_balanced"),
}


def find_repo_root(start_dir):
    cur = os.path.abspath(start_dir)
    for _ in range(5):
        if os.path.isfile(os.path.join(cur, "train_models.py")) and os.path.isdir(
            os.path.join(cur, "arch-recovery")
        ):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(start_dir)


def generate_train_balanced(repo_dir, arch, seed):
    """Run train_models.py and median-balance hidden biases in float64."""
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

    subprocess.run(
        [sys.executable, "train_models.py", arch, str(seed)],
        cwd=repo_dir,
        env=env,
        check=True,
    )

    path = os.path.join(repo_dir, "models", f"{seed}_{arch}.pkl")
    with open(path, "rb") as f:
        A, B = pickle.load(f)

    Anp = [np.asarray(w, dtype=np.float64) for w in A]
    Bnp = [np.asarray(b, dtype=np.float64) for b in B]

    rng_b = np.random.RandomState(seed + 100000)
    Y = rng_b.uniform(-1.0, 1.0, size=(100000, Anp[0].shape[0]))
    for i in range(len(Anp) - 1):
        Y = Y @ Anp[i]
        Bnp[i] = -np.median(Y, axis=0)
        Y = Y + Bnp[i][np.newaxis, :]
        Y = Y * (Y > 0)

    with open(path, "wb") as f:
        pickle.dump([Anp, Bnp], f)
    print(f"[OK] Saved balanced trained victim: {path}")


def generate_he_balanced(repo_dir, arch, seed):
    """Construct a He-normal float64 victim with median-balanced hidden biases."""
    sizes = list(map(int, arch.split("-")))
    rng = np.random.default_rng(seed)
    H = rng.uniform(-1.0, 1.0, size=(8000, sizes[0]))
    A, B = [], []
    for i in range(len(sizes) - 1):
        W = rng.normal(0.0, np.sqrt(2.0 / sizes[i]), size=(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            b = -np.median(H @ W, axis=0)
            H = np.maximum(H @ W + b, 0.0)
        else:
            b = rng.normal(0.0, 0.1, size=(sizes[i + 1],))
        A.append(W.astype(np.float64))
        B.append(b.astype(np.float64))

    models_dir = os.path.join(repo_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{seed}_{arch}.pkl")
    with open(path, "wb") as f:
        pickle.dump([A, B], f)
    print(f"[OK] Saved balanced He-normal victim: {path}")


def main():
    default_root = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Generate deeper balanced-bias victim networks.")
    ap.add_argument(
        "--repo-dir",
        default=default_root,
        help="Target repository or patched workspace root (default: auto-detected repo root).",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all"] + list(PRESETS.keys()),
        help="Preset seed IDs to generate (default: all).",
    )
    args = ap.parse_args()

    repo_dir = os.path.abspath(args.repo_dir)
    if not os.path.isfile(os.path.join(repo_dir, "train_models.py")):
        raise FileNotFoundError(f"train_models.py not found in --repo-dir: {repo_dir}")

    selected = list(PRESETS.keys()) if "all" in args.models else args.models
    for key in selected:
        arch, seed, kind = PRESETS[key]
        if kind == "train_balanced":
            generate_train_balanced(repo_dir, arch, seed)
        elif kind == "he_balanced":
            generate_he_balanced(repo_dir, arch, seed)
        else:
            raise ValueError(f"Unknown model construction kind: {kind}")


if __name__ == "__main__":
    main()
