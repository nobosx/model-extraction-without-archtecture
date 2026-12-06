# Persistent-Neuron Detection and Raw-Output Cross-Layer Prototype

This extension tests how our architecture-recovery framework behaves when a hidden layer contains always-active (persistent) neurons, and provides a proof-of-concept prototype adapting cross-layer extraction (Ito, Miura, and Todo, CRYPTO 2026, Sec. 5) to the raw-output setting.

## What `persistent_cross_layer_poc.py` Tests

All oracle queries, critical-point sweeps, sign recovery, and cross-layer solves are strictly black-box. Ground-truth weights are used only to compute evaluation metrics (sign accuracy, subspace principal angles, and activation-rate checks).

1. **Detection test on existing routes (Part 1)**:
   - Verifies that both the Sign-based route (`try_solve_contractive_sign`) and Signature-based route (`probe_next_layer_weights` + overdetermined residual check) reject incomplete widths when $p \in \{1, 2\}$ always-active neurons are present, avoiding silent misjudgment.
   - Verifies that per-neuron Neuron Wiggle (`recover_one_sign`) still recovers 100% of signs on the remaining toggling neurons in the same layer.
2. **Raw-output cross-layer extraction & zero-suffix compatibility (Part 2)**:
   - Collects black-box critical points strictly after the target layer and computes exact input-space gradient-jump normals.
   - Forms the cross-layer matrices over candidate layer-$k$ neurons plus layer-$(k-1)$ bypass coordinates and clusters them with multi-point unified consistency (raw-output adaptation of Ito, Miura, and Todo, CRYPTO 2026, Algorithm 3).
   - Evaluates three width guesses (`UNDER`, `EXACT`, `OVER` with `+1` fake neuron) to verify:
     - **Zero-suffix compatibility**: the fake neuron row collapses toward zero relative to real toggling neurons.
     - **Persistent-neuron count and subspace**: the cross-layer bypass matrix exhibits a sharp singular-value gap $\sigma_p / \sigma_{p+1}$ identifying exact count $p$ and recovers the persistent-neuron weight subspace.

## Layer Indexing Note

The `<target_layer>` CLI argument is **0-indexed**:
- `target_layer=0` = first hidden layer (paper layer 1; domain-persistent via large positive bias).
- `target_layer=1` = second hidden layer (paper layer 2; mathematically always-active on all of $\mathbb{R}^{d_0}$ via strictly positive weights and bias `+1.0`, since layer-1 ReLU outputs are non-negative).

## Usage

The prototype runs against either the baseline repository or a workspace patched with `extensions/deeper-networks/apply_precision_patch.py` (the reference results below were measured on a precision-patched copy so prefix layer 1 is recovered at high precision).

```bash
cp -a . ../work-persistent
python extensions/deeper-networks/apply_precision_patch.py ../work-persistent

export PARAM_SEARCH_AT_LOCATION=1
export POOL_WORKERS=6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

POC="extensions/persistent-neurons/persistent_cross_layer_poc.py --repo-root ../work-persistent"

# Case 1: first hidden layer (target_layer=0), p=1 domain-persistent neuron
python $POC gen 12-8-8-10 901 1 0
python $POC run 12-8-8-10 901 1 0

# Case 2: first hidden layer (target_layer=0), p=2 domain-persistent neurons
python $POC gen 12-8-8-10 902 2 0
python $POC run 12-8-8-10 902 2 0

# Case 3: second hidden layer (target_layer=1), p=1 globally persistent neuron
python $POC gen 16-12-8-8-10 906 1 1
python $POC run 16-12-8-8-10 906 1 1

# Case 4: second hidden layer (target_layer=1), p=2 globally persistent neurons
python $POC gen 16-12-8-8-10 904 2 1
python $POC run 16-12-8-8-10 904 2 1
```

## Reference Results

| Case (Architecture / Seed / Target Layer / $p$) | Existing Sign Route | Same-Layer Wiggle | Existing Signature Route (`d_tog` / `+1 fake`) | Cross-Layer `OVER` Fake Row $\rho$ (vs. Real Rows) | Bypass SVD Gap $\sigma_p / \sigma_{p+1}$ | Max Subspace Principal Angle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Layer 2 global (`16-12-8-8-10`, seed `906`, `target_layer=1`, $p=1$) | all rejected (`5,6,7`) | `7/7` (100%) | `clusters=0, rho=inf` (res `0.134 / 0.068`) | `8.34e-10` (real `0.625–1.401`) | `1.41e+09` (rank `1`) | `3.54e-10 rad` |
| Layer 2 global (`16-12-8-8-10`, seed `904`, `target_layer=1`, $p=2$) | all rejected (`4,5,6`) | `6/6` (100%) | `clusters=0, rho=inf` (res `0.186 / 0.183`) | `5.43e-10` (real `0.507–0.844`) | `1.24e+08` (rank `2`) | `5.64e-09 rad` |
| Layer 1 domain (`12-8-8-10`, seed `901`, `target_layer=0`, $p=1$) | all rejected (`5,6,7`) | `7/7` (100%) | `rho=inf / 0.711` (res `0.201 / 0.153`) | `1.81e-06` (real `0.311–1.008`) | `3.62e+05` (rank `1`) | `1.34e-06 rad` |
| Layer 1 domain (`12-8-8-10`, seed `902`, `target_layer=0`, $p=2$) | all rejected (`4,5,6`) | `6/6` (100%) | `clusters=0, rho=inf` (res `0.485 / 0.482`) | `2.08e-05` (real `0.942–1.690`) | `2.10e+04` (rank `2`) | `2.12e-05 rad` |
