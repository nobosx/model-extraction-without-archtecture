# Accelerated Width Search (`SEARCH_MODE=linear|accel`)

This extension adds a practical width-search optimization on top of our baseline architecture-recovery framework without changing our width-recovery criteria or `1e-5` decision thresholds.

When `SEARCH_MODE=linear` (default), both attacks run the exact baseline linear scan starting from guessed width $\widetilde{d}_k = 1$ (with passive `[SEARCH-STATS]` logging). When `SEARCH_MODE=accel`:

- **Signature-based route (`-fe2e`)**:
  - *Internal hidden layers*: starts from the initial Phase-A valid cluster count $\widetilde{d}_k^{(0)}$, computes per-row relative norms in the next-layer weight matrix, deduces the exact width in one step ($\widehat{d}_k = \widetilde{d}_k - \ell$) when $\ell \ge 1$ trailing zero rows appear on an over-guess, jumps to updated valid cluster counts on under-guesses, and falls back to binary search under rank saturation or non-contiguous zero rows.
  - *Last hidden layer*: starts from the valid cluster count and runs binary search on the monotone linear-relation width test.
- **Sign-based route (`-e2e`)**:
  - *Internal hidden layers*: starts from $\min(\widetilde{d}_k^{(0)}, d_{k-1})$, exits early in `try_solve_contractive_sign` on the first neuron exceeding the threshold (`m > 1e-5`, equivalent to $M_k(\widetilde{d}_k) > 10^{-5}$), detects over-guesses via the equality pattern (both-zero pseudo neurons or LP infeasibility), and binary-searches to the exact width.
  - *Last hidden layer*: starts from the valid cluster count and runs binary search on the monotone linear-relation width test.

## Files

- `apply_search_patch.py`: Patches a copied workspace (`probe_next_layer.py`, `sign_recovery.py`, `attack_unknown_arch.py`, `attack_full_e2e.py`). Composes cleanly with `extensions/deeper-networks/apply_precision_patch.py` because the two patches edit disjoint files.
- `run_search_benchmark.py`: Serial benchmark runner comparing `linear` and `accel` on Table 1 models, deeper 4–5 hidden-layer models, and MNIST, followed by `check_solution_svd.py`.

## Usage

### 1. Table 1 models and MNIST

```bash
cp -a . ../work-search
python extensions/accelerated-width-search/apply_search_patch.py ../work-search

# Run a single attack directly with SEARCH_MODE=accel
cd ../work-search/arch-recovery
SEARCH_MODE=accel OUTPUT_FLAVOR_SUFFIX=-accel \
  python full_end_to_end_unknown_arch.py 30-20-15-10-10 21 --seed 0

# Or run the serial linear-vs-accel benchmark suite
cd -
python extensions/accelerated-width-search/run_search_benchmark.py \
  --repo-dir ../work-search --suite table1 --modes linear accel
```

### 2. Deeper 4–5 hidden-layer models (stacked with the precision patch)

```bash
cp -a . ../work-search-deep
python extensions/deeper-networks/apply_precision_patch.py ../work-search-deep
python extensions/accelerated-width-search/apply_search_patch.py ../work-search-deep
python extensions/deeper-networks/generate_deep_victims.py --repo-dir ../work-search-deep --models 203 404

python extensions/accelerated-width-search/run_search_benchmark.py \
  --repo-dir ../work-search-deep --suite deeper --modes linear accel
```

## Reference Results

All runs below recovered exact architectures and passed `check_solution_svd.py` with no loss of precision (serial runs, pool size 10).

### Signature-based route (`-fe2e`)

| Model | Comparison | Total Width Guesses | Internal Next-Layer Probes | Total Queries | End-to-End Time | SVD Precision (bits) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 3L contractive `30-20-15-10-10` (`21`) | `linear` -> `accel` | `46` -> `14` (`3.3x`) | `36` -> `6` (`6.0x`) | `3.20M` -> `2.84M` (`-11.4%`) | `117.7s` -> `132.5s` | `30.71` -> `30.79` |
| 2L wide expanding `40-50-60-10` (`2`, precision patch) | `linear` -> `accel` | `111` -> `17` (`6.5x`) | `51` -> `2` (`25.5x`) | `6.37M` -> `4.75M` (`-25.5%`) | L0: `133.2s` -> `126.2s` (L0 queries `-43.7%`) | `34.37` -> `34.17` |
| 2L wide expanding `40-50-60-10` (`2`, baseline) | baseline -> `accel` | `111` -> `13-22` (`5.0x-8.5x`) | `51` -> `2` (`25.5x`) | `5.64M` -> `4.14M` (`-26.6%`) | — | `30.98` -> `31.05-31.65` |
| 4L contractive `30-20-16-12-10-10` (`203`) | `linear` -> `accel` | `58` -> `15` (`3.9x`) | `48` -> `9` (`5.3x`) | `4.81M` -> `3.73M` (`-22.3%`) | `149.3s` -> `115.4s` (`-22.7%`) | `35.36` -> `36.11` |
| 5L contractive `34-26-20-15-10-8-10` (`404`) | `linear` -> `accel` | `80-81` -> `16` (`5.0x`) | `72-73` -> `11` (`6.6x`) | `7.56M / 7.38M` -> `5.48M` (`-27.5% / -25.8%`) | `252.4s / 339.0s` -> `200.7s` (`-20.5% / -40.8%`) | `34.24-34.50` -> `34.42` |

### Sign-based route (`-e2e`)

| Model | Comparison | Total Width Guesses | Internal Preimage Neuron Checks | Sign-Check Time | Total Queries | End-to-End Time | SVD Precision (bits) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 3L contractive `30-20-15-10-10` (`21`) | `linear` -> `accel` | `45` -> `12` (`3.8x`) | `330` -> `39` (`8.5x`) | `0.9s` -> `0.1s` (`9.0x`) | `451k` -> `602k` | `43.8s` -> `51.7s` | `34.12` -> `33.97` |
| 4L contractive `30-20-16-12-10-10` (`203`) | `linear` -> `accel` | `58` -> `15` (`3.9x`) | `424` -> `54` (`7.9x`) | `3.4s` -> `0.7s` (`4.9x`) | `549k` -> `539k` (`-1.8%`) | `48.4s` -> `52.6s` | `35.69` -> `35.81` |
| 5L contractive `34-26-20-15-10-8-10` (`404`) | `linear` -> `accel` | `79` -> `20` (`4.0x`) | `736` -> `87` (`8.5x`) | `20.2s` -> `5.3s` (`3.8x`) | `888k` -> `913k` | `112.4s` -> `105.7s` (`-6.0%`) | `34.15` -> `33.64` |
| MNIST `784-64-64-10` (`3`) | baseline -> `accel` | `128` -> `12` (`10.7x`) | `2,080` -> `64` (`32.5x`) | L0: `0.4s` (total `2.1s`) | `8.04M` -> `8.30M` | `2,178.5s` (baseline: `2,341.1s`) | `24.42` -> `25.77` |
