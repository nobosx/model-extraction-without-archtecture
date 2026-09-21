"""
Full end-to-end unknown-architecture attack entry point for ReLU-FCN.

Supports both expansive and contractive hidden layers. Signs are recovered by
Neuron Wiggle / Last Hidden Layer (EC24); last-hidden detection uses c-stability.

Usage (evaluation mode; full sizes only used to load the victim pkl):
    python full_end_to_end_unknown_arch.py 32-16-8-1 42 --seed 123

The first two positional arguments are the model architecture and the model
loading seed; --seed is an optional random seed for the attack itself.

Attack logic only uses d0=sizes[0] and dout=sizes[-1].
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("sizes", help="Model architecture sizes, e.g. 32-16-8-1")
parser.add_argument("model_seed", type=int, help="Seed used to load the victim model pkl")
parser.add_argument("--seed", type=int, default=None, help="Random seed for the attack")
args = parser.parse_args()

from src.global_vars import *
from src.attack_full_e2e import run_full_e2e_attack
from src.attack_unknown_arch import save_extraction


if __name__ == "__main__":
    if args.seed is not None:
        import numpy as np
        import random
        np.random.seed(args.seed)
        random.seed(args.seed)
        print(f"set attack random seed to {args.seed}")

    pool.append(mp.Pool(int(os.environ.get("FE2E_POOL_WORKERS", max(MPROC_THREADS - 2, 1)))))

    print("start full end-to-end unknown-architecture extraction attack")
    print(f"(eval load sizes={sizes}; attack knows only d0={DIM}, dout={sizes[-1]})")

    At, Bt, recovered_sizes = run_full_e2e_attack(
        output_dim=sizes[-1],
        do_quality_checks=True,
    )
    save_extraction(At, Bt, recovered_sizes, flavor="fe2e")

    print("Done. recovered_sizes =", recovered_sizes)
    pool[0].close()
    pool[0].join()
