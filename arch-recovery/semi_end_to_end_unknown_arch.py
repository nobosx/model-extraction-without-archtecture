"""
Semi-end-to-end unknown-architecture attack entry point for ReLU-FCN.

Usage (evaluation mode; full sizes only used to load the victim pkl):
    python semi_end_to_end_unknown_arch.py 32-16-8-1 42 --seed 123

The first two positional arguments are the model architecture and the model
loading seed; --seed is an optional random seed for the attack itself.

Attack logic only uses d0=sizes[0] and dout=sizes[-1]; inner-hidden-layer
signs are taken from the aligned ground truth, while the last hidden layer's
width and signs are recovered black-box via the LastLayer least-squares solve
(semi-black-box, see docs/relu-e2e-plan.md).
"""
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("sizes", help="Model architecture sizes, e.g. 32-16-8-1")
parser.add_argument("model_seed", type=int, help="Seed used to load the victim model pkl")
parser.add_argument("--seed", type=int, default=None, help="Random seed for the attack")
args = parser.parse_args()

from src.global_vars import *
from src.attack_semi_e2e import run_semi_e2e_attack
from src.attack_unknown_arch import save_extraction


if __name__ == "__main__":
    if args.seed is not None:
        import numpy as np
        import random
        np.random.seed(args.seed)
        random.seed(args.seed)
        print(f"set attack random seed to {args.seed}")

    import os
    import time
    import pickle

    # Worker count can be capped via SEMI_POOL_WORKERS (parallelism only,
    # does not affect attack behavior or results).
    pool.append(mp.Pool(int(os.environ.get("SEMI_POOL_WORKERS", max(MPROC_THREADS - 2, 1)))))

    print("start semi-end-to-end unknown-architecture extraction attack")
    print(f"(eval load sizes={sizes}; attack knows only d0={DIM}, dout={sizes[-1]})")

    attack_t0 = time.time()
    At, Bt, recovered_sizes = run_semi_e2e_attack(
        output_dim=sizes[-1],
        do_quality_checks=True,
    )
    total_t = time.time() - attack_t0
    save_extraction(At, Bt, recovered_sizes, flavor="semi")

    # Save the recovered network and the ground-truth network (same convention
    # as the known-architecture parameter extraction attack), for
    # check_solution_svd.py.
    from src.global_vars import __cheat_A, __cheat_B
    tag = "%s_%s" % (args.model_seed, "-".join(map(str, sizes)))
    os.makedirs("tmp", exist_ok=True)
    pickle.dump([At, Bt], open("tmp/extracted-%s.p" % tag, "wb"))
    pickle.dump([__cheat_A, __cheat_B], open("tmp/real-%s.p" % tag, "wb"))
    print("SAVED tmp/extracted-%s.p and tmp/real-%s.p" % (tag, tag))

    import src.utils as utils
    print("[STATS] total attack time: %.1fs" % total_t)
    print("[STATS] total queries on the true network: %d" % utils.query_count)

    print("Done. recovered_sizes =", recovered_sizes)
    pool[0].close()
    pool[0].join()
