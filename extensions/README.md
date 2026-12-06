# Extensions and Additional Experiments

This directory contains three modular extensions built on top of the baseline unknown-architecture extraction codebase. All extensions leave the baseline files in `arch-recovery/`, `parameters-extraction-CRYPTO20/`, and `models/` untouched: the two patch-based extensions apply cleanly to an isolated copy of the repository (and can be stacked together because they edit disjoint files), while the persistent-neuron prototype runs as a standalone black-box script.

| Extension | Directory | Purpose |
| :--- | :--- | :--- |
| **Deeper networks (4–6 hidden layers)** | [`deeper-networks/`](deeper-networks/README.md) | Integrates numerical precision upgrades from Liu et al. (EUROCRYPT 2026, Sec. 3.3) into parameter-extraction subroutines and evaluates 8 end-to-end attacks on 4–6 hidden-layer models (including constant-width and 6-hidden-layer models). |
| **Accelerated width search** | [`accelerated-width-search/`](accelerated-width-search/README.md) | Adds toggleable `SEARCH_MODE=linear\|accel` combining cluster-count initialization, multi-zero-suffix width deduction, early exit on failing preimage checks, and binary search while leaving all width-recovery criteria and `1e-5` thresholds unchanged. |
| **Persistent-neuron prototype** | [`persistent-neurons/`](persistent-neurons/README.md) | Verifies that both baseline routes reject incomplete widths when always-active (persistent) neurons are present, and demonstrates a raw-output cross-layer extraction prototype (adapting Ito, Miura, and Todo, CRYPTO 2026, Sec. 5) preserving zero-suffix detection and recovering exact persistent-neuron count and subspace. |

## Environment

All extensions use the same Python 3.10.16 environment (`requirements.txt`) as the main repository. See each subdirectory's `README.md` for step-by-step commands and reference results.
