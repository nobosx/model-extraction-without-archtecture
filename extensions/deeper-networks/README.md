# Deeper Networks (4–6 Hidden Layers) with Precision Upgrades

This extension evaluates end-to-end unknown-architecture extraction on deeper ReLU-FCNs (4 to 6 hidden layers, including constant-width networks) by integrating the numerical precision methods of Liu et al. (EUROCRYPT 2026, Sec. 3.3) into our parameter-extraction subroutines.

All architecture-recovery logic, decision statistics, and `1e-5` thresholds remain unchanged.

## Files

- `apply_precision_patch.py`: Patches a copied workspace with:
  1. Float64 column-normalized least squares in `arch-recovery/src/hyperplane_normal.py`.
  2. Unit-$L_2$ neuron normalization (using ReLU positive-scaling equivalence) in `arch-recovery/src/layer_recovery_unknown_arch.py`.
  3. Domain-aware gradient-descent scale and homogeneous `[h, 1]` column-normalized SVD refinement with iterative outlier trimming in `arch-recovery/src/refine_precision.py`.
  4. Column-normalized float64 least squares for the output layer in `arch-recovery/src/robust_recovery_of_lastTwoLayers_guessed_d.py`.
- `generate_deep_victims.py`: Reproduces the six balanced-bias 4–6 hidden-layer multi-output victim networks (`models/{seed}_{sizes}.pkl`).

## Usage

Create an isolated copy of the repository so the baseline code stays untouched:

```bash
cp -a . ../work-deeper
python extensions/deeper-networks/apply_precision_patch.py ../work-deeper
python extensions/deeper-networks/generate_deep_victims.py --repo-dir ../work-deeper
```

Run attacks inside `../work-deeper/arch-recovery` with `PARAM_SEARCH_AT_LOCATION=1`, then verify each recovered model with `check_solution_svd.py`:

```bash
cd ../work-deeper/arch-recovery
export PARAM_SEARCH_AT_LOCATION=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

# 4-hidden-layer contractive (Sign-based and Signature-based)
python end_to_end_unknown_arch.py 30-20-16-12-10-10 203 --seed 0
python full_end_to_end_unknown_arch.py 30-20-16-12-10-10 203 --seed 0

# 4-hidden-layer wider contractive and constant-width (Signature-based)
python full_end_to_end_unknown_arch.py 40-30-20-15-10-10 105 --seed 0
python full_end_to_end_unknown_arch.py 24-16-16-16-16-10 703 --seed 0

# 5-hidden-layer contractive (Sign-based and Signature-based)
python end_to_end_unknown_arch.py 36-28-22-16-12-8-10 302 --seed 0
python end_to_end_unknown_arch.py 34-26-20-15-10-8-10 404 --seed 0
python full_end_to_end_unknown_arch.py 34-26-20-15-10-8-10 404 --seed 0

# 6-hidden-layer contractive (Signature-based)
python full_end_to_end_unknown_arch.py 40-30-24-18-14-10-8-10 605 --seed 0

# Example verification
cd ..
python check_solution_svd.py \
  models/605_40-30-24-18-14-10-8-10.pkl \
  models/recovered_models/605_40-30-24-18-14-10-8-10-fe2e.pkl
```

## Reference Results

Environment: Python 3.10.16 (`requirements.txt`), `PARAM_SEARCH_AT_LOCATION=1`, `--seed 0`, pool size 3. All eight runs are fully end-to-end (no ground-truth signs used) and recover exact architectures and 100% of neuron signs.

| Depth / Type | Architecture (Seed) | Attack Route | Queries | Time (s) | SVD Bound $(\varepsilon, 0)$ | Max Parameter Error | Random-Sample Error | Exact Arch |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 hidden (contractive) | `30-20-16-12-10-10` (`203`) | Sign-based (`-e2e`) | `2^18.93` (498,356) | 43.3 | `2^-35.78` | `2^-43.42` | `2^-41.54` | yes |
| 4 hidden (contractive) | `30-20-16-12-10-10` (`203`) | Signature-based (`-fe2e`) | `2^22.20` (4,806,739) | 154.3 | `2^-35.64` | `2^-42.80` | `2^-41.18` | yes |
| 4 hidden (wider contractive) | `40-30-20-15-10-10` (`105`) | Signature-based (`-fe2e`) | `2^22.49` (5,874,440) | 177.5 | `2^-30.78` | `2^-36.13` | `2^-35.46` | yes |
| 4 hidden (constant-width) | `24-16-16-16-16-10` (`703`) | Signature-based (`-fe2e`) | `2^22.37` (5,423,492) | 172.1 | `2^-36.67` | `2^-43.27` | `2^-42.21` | yes |
| 5 hidden (wider contractive) | `36-28-22-16-12-8-10` (`302`) | Sign-based (`-e2e`) | `2^19.95` (1,015,638) | 103.2 | `2^-32.17` | `2^-37.03` | `2^-38.35` | yes |
| 5 hidden (contractive) | `34-26-20-15-10-8-10` (`404`) | Sign-based (`-e2e`) | `2^20.14` (1,155,388) | 146.5 | `2^-33.58` | `2^-39.55` | `2^-39.43` | yes |
| 5 hidden (contractive) | `34-26-20-15-10-8-10` (`404`) | Signature-based (`-fe2e`) | `2^22.85` (7,552,036) | 271.4 | `2^-33.03` | `2^-38.27` | `2^-37.99` | yes |
| 6 hidden (contractive) | `40-30-24-18-14-10-8-10` (`605`) | Signature-based (`-fe2e`) | `2^23.41` (11,113,717) | 382.5 | `2^-30.19` | `2^-36.77` | `2^-35.20` | yes |

During signature recovery, rank-deficient systems are detected via SVD and discarded. The constant-width 4-hidden-layer network (`703`) encountered up to 18.6% rank-deficient systems across deeper layers (`L1: 3.7%`, `L2: 16.7%`, `L3: 18.6%`), and the 6-hidden-layer network (`605`) encountered up to 11.1%; both were recovered with full precision.
