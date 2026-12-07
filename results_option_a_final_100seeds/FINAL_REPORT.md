# Option A Final Evaluation — 4 × 100-Seed Suite, Matched Ablation & UQ Audit

- **Branch & Immutable Commit:** `exp/pure-lrt-single-stage` @ `22436a6` (isolated from `feature/symbolic-bgnlm-lbbnn`, tag `backup/v12-complete-with-logic`, `results/`, `results_baselines/`, and `paper/`)
- **Universal Single-Prior `C0` Hyperparameters:** `use_concrete = FALSE`, `rho_init = -3.5`, `std = 5.0` (uniform across all layers), `prior_sd_post = 5.0`, `var_mode = "jeffreys_profile"`, `epochs = 600`, `lr = 0.02` (`cosine`), `lambda_lr_mult = 2.5`, `burnin_frac = 0.0`, `kl_warmup_frac = 0.30`, `n_restarts = 3`, `elbo_mc_draws = 20`, `debias_epochs = 150`, `select_by = "stage2_laplace"`, `post_mode = "unified_laplace_prune"`.

## 1. Phase 1 Root-Cause Confirmation & Verification Gate

- **Root Causes Confirmed & Fixed in `R/train_symbolic_lbbnn.R`:**
  1. Removed the `l_idx < n_hid` guard in `snap_bottom_up_laplace()`, enabling conditional MAP relaxation of correlated sibling parameters on **every** hidden layer `l_idx = 1..n_hid` via `polish_unlocked_weights(..., lbfgs_steps = 20L)` + exact ridge readout update.
  2. Updated `count_unified_k_eff()` so each locked constant contributes `0.0` continuous df (`k_H0 = k_H1 - 1`), and recorded `snapped_rationals` *before* evaluating the conditional Laplace Bayes factor.
  3. Added neuron-joint candidate evaluation (`kind = "neuron_weights"`, `k_H0 = k_H1 - m_r`) alongside single-edge candidates after discovering on Kepler Seed 10 that along the collinear scaling ridge `(w1, w2) = (1-eps)(1/3, 2/3)` compensated by affine readout `(-eps, 1+eps)`, 1-by-1 greedy hits an intermediate deviance valley (`dScore = -0.68`) whereas the joint hypothesis `(1/3, 2/3)` decisively beats `H1` (`dScore = +1.16`, `+4.15` once `b0 = 0`; passes `100/100` synthetic Kepler seeds while still rejecting false snaps on `kepler_real`).
  4. Exported exact conjugate posterior covariance matrices `V_mat` and `sigma2_hat` in `post_train_laplace()$cov_info`.

| Benchmark | $n$ | Support Rec. | Pre-Snap Exact | Post-Snap Exact | Func. Exact | Var TPR | Var FPR | Pre Exp Err → Post Exp Err | Mean RMSE | Mean Edges | `pi95_cov` | `nested_ok` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kepler` | 10 | 1.00 | 0.20 | 1.00 | 1.00 | 1.00 | 0.000 | 0.00271 → 2.98e-08 | 0.00506 | 5.0 | 0.947 | 1.00 |
| `sindy_3d` | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.000 | --- | 0.05018 | 12.6 | 0.952 | 1.00 |
| `kepler_real` | 5 | 0.60 | 0.60 | 0.60 | 0.60 | 1.00 | 0.100 | 0.11736 → 1.17e-01 | 0.01693 | 7.0 | 0.969 | 1.00 |
| `friedman_3layer` | 5 | 0.80 | 0.00 | 0.60 | 0.80 | 0.96 | 0.000 | --- | 1.12907 | 10.4 | 0.951 | 1.00 |

## 2. 400/400 Audit Checklist

- [x] **400 / 400 completed runs:** `100/100` seeds on `kepler`, `sindy_3d`, `kepler_real`, and `friedman_3layer`, all tagged with immutable `git_sha = 22436a6`.
- [x] **400 / 400 strict MPM nesting verified:** `all(nested_ok == TRUE)` across pre-snap and post-snap states (plus `160/160` in matched ablation).
- [x] **Zero unexpected missing values:** `0` NAs/NaNs in structure, accuracy, or UQ metrics.
- [x] **V12 train/test split parity verified:** `identical()` confirmed against `bench_kepler.R`, `bench_nonlinear.R`, and `bench_sindy_3d.R`.
- [x] **All Joint & Per-Task `glmmTMB` models converged:** `convergence == 0` and `pdHess == TRUE` across all primary, sensitivity, and per-task fits.

## 3. 100-Seed Option A Final Summary Metrics (Mean & 95% CI)

| Benchmark | Raw Edges → Pre → Post | Raw Terms → Post | Var TPR | Var FPR | Support Rec. | Strict Exact (Pre → Post) | Functional Exact | Exp Err (Post) | Test RMSE (Post) | Test $R^2$ (Post) | Sec/Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `kepler` | 13.83 → 5.00 → 5.00 | 4.98 → 1.00 | 1.000 | 0.0000 | 100.0% [96.3%, 100.0%] | 22.0% → 99.0% [94.6%, 99.8%] | 99.0% [94.6%, 99.8%] | 0.0000 [0.0000, 0.0000] | 0.0050 [0.0049, 0.0050] | 0.9999 [0.9999, 0.9999] | 266.9 |
| `sindy_3d` | 49.39 → 12.81 → 12.81 | 21.48 → 7.37 | 1.000 | 0.0000 | 100.0% [96.3%, 100.0%] | 100.0% → 100.0% [96.3%, 100.0%] | 100.0% [96.3%, 100.0%] | --- | 0.0501 [0.0499, 0.0503] | 0.9996 [0.9996, 0.9996] | 409.6 |
| `kepler_real` | 13.35 → 6.72 → 6.72 | 4.42 → 1.49 | 1.000 | 0.0683 | 67.0% [57.3%, 75.4%] | 66.0% → 66.0% [56.3%, 74.5%] | 66.0% [56.3%, 74.5%] | 0.0426 [0.0278, 0.0587] | 0.0187 [0.0174, 0.0201] | 1.0000 [1.0000, 1.0000] | 385.3 |
| `friedman_3layer` | 31.20 → 11.48 → 11.48 | 6.78 → 3.48 | 0.998 | 0.0020 | 98.0% [93.0%, 99.4%] | 0.0% → 63.0% [53.2%, 71.8%] | 76.0% [66.8%, 83.3%] | --- | 1.0334 [1.0188, 1.0520] | 0.9511 [0.9489, 0.9528] | 487.5 |

## 4. Side-by-Side Comparison vs. Option A Pre-Fix, V12 & All 8 Continuous Baselines ($M = 100$ Seeds)

| Benchmark | Method | Support Rec. | Strict Exact | Functional Exact | Var TPR | Var FPR | Exp Err | Terms | Test RMSE | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kepler` | Symbolic-LBBNN (Option A Final) | 1.000 | 0.990 | 0.990 | 1.000 | 0.0000 | 0.0000 | 1.00 | 0.0050 | 0.9999 |
| `kepler` | Symbolic-LBBNN (Option A Pre-Fix) | 1.000 | 0.520 | 0.520 | 1.000 | 0.0000 | 0.0022 | 1.00 | 0.0050 | 0.9999 |
| `kepler` | FBMS-BGNLM | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 1.00 | 0.0050 | 0.9999 |
| `kepler` | GAM | 0.080 | 0.000 | 0.000 | 1.000 | 0.2413 | --- | 9.54 | 0.0555 | 0.9840 |
| `kepler` | Lasso | 0.980 | 0.000 | 0.000 | 1.000 | 0.0025 | --- | 2.02 | 0.0686 | 0.9754 |
| `kepler` | MARS | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | 8.43 | 0.0131 | 0.9991 |
| `kepler` | RandomForest | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | --- | 0.1104 | 0.9368 |
| `kepler` | ReLU-LBBNN | 0.920 | 0.000 | 0.000 | 0.960 | 0.0000 | --- | 1.96 | 0.1054 | 0.9321 |
| `kepler` | SR-Operon | 0.900 | 0.000 | 0.000 | 1.000 | 0.0163 | 0.2173 | 4.09 | 0.0194 | 0.9971 |
| `kepler` | SR-PySR | 1.000 | 0.860 | 0.860 | 1.000 | 0.0000 | 0.0013 | 1.00 | 0.0051 | 0.9999 |
| `kepler` | Symbolic-LBBNN (V12) | 1.000 | 0.940 | 0.940 | 1.000 | 0.0000 | 0.0004 | 1.00 | 0.0050 | 0.9999 |
| `kepler_real` | Symbolic-LBBNN (Option A Final) | 0.670 | 0.660 | 0.660 | 1.000 | 0.0683 | 0.0426 | 1.49 | 0.0187 | 1.0000 |
| `kepler_real` | Symbolic-LBBNN (Option A Pre-Fix) | 0.710 | 0.700 | 0.700 | 1.000 | 0.0533 | 0.0317 | 1.31 | 0.0187 | 1.0000 |
| `kepler_real` | Symbolic-LBBNN (V12 B2) | 0.720 | 0.720 | 0.720 | 0.890 | 0.0850 | 0.1455 | 1.50 | 0.0500 | 0.9990 |
| `kepler_real` | FBMS-BGNLM | 0.880 | 0.620 | 0.620 | 0.940 | 0.0133 | 0.2133 | 1.54 | 0.0610 | 0.9994 |
| `kepler_real` | GAM | 0.000 | 0.000 | 0.000 | 0.930 | 0.6500 | --- | 15.58 | 3.6700 | -5.7357 |
| `kepler_real` | Lasso | 0.000 | 0.000 | 0.000 | 0.500 | 0.0200 | --- | 1.12 | 1.2137 | 0.8495 |
| `kepler_real` | MARS | 0.040 | 0.000 | 0.000 | 0.520 | 0.1117 | --- | 3.82 | 0.5131 | 0.9786 |
| `kepler_real` | RandomForest | 0.020 | 0.000 | 0.000 | 0.930 | 0.6017 | --- | --- | 1.6230 | 0.7978 |
| `kepler_real` | ReLU-LBBNN | 0.000 | 0.000 | 0.000 | 0.510 | 0.4767 | --- | 33.39 | 2.7601 | -44.2694 |
| `kepler_real` | SR-Operon | 0.280 | 0.000 | 0.000 | 0.750 | 0.1517 | 5.0341 | 3.95 | 0.4067 | 0.8022 |
| `kepler_real` | SR-PySR | 0.990 | 0.830 | 0.830 | 0.995 | 0.0017 | 0.0333 | 1.05 | 0.0253 | 0.9999 |
| `kepler_real` | Symbolic-LBBNN (V12) | 0.550 | 0.550 | 0.550 | 1.000 | 0.1067 | 0.0304 | 1.31 | 0.0187 | 1.0000 |
| `friedman_3layer` | Symbolic-LBBNN (Option A Final) | 0.980 | 0.630 | 0.760 | 0.998 | 0.0020 | --- | 3.48 | 1.0334 | 0.9511 |
| `friedman_3layer` | Symbolic-LBBNN (Option A Pre-Fix) | 0.980 | 0.510 | 0.610 | 0.998 | 0.0020 | --- | 3.46 | 1.0347 | 0.9510 |
| `friedman_3layer` | FBMS-BGNLM | 1.000 | 0.250 | 0.900 | 1.000 | 0.0000 | --- | 4.48 | 1.0120 | 0.9534 |
| `friedman_3layer` | GAM | 0.200 | 0.000 | 0.000 | 1.000 | 0.2760 | --- | 15.63 | 1.6425 | 0.8772 |
| `friedman_3layer` | Lasso | 0.370 | 0.000 | 0.000 | 0.892 | 0.0280 | --- | 4.60 | 2.5895 | 0.6954 |
| `friedman_3layer` | MARS | 0.950 | 0.000 | 0.000 | 1.000 | 0.0100 | --- | 18.82 | 1.1026 | 0.9447 |
| `friedman_3layer` | RandomForest | 0.770 | 0.000 | 0.000 | 0.954 | 0.0000 | --- | --- | 2.1773 | 0.7848 |
| `friedman_3layer` | ReLU-LBBNN | 0.000 | 0.000 | 0.000 | 1.000 | 1.0000 | --- | 157.35 | 2.9754 | 0.5917 |
| `friedman_3layer` | SR-Operon | 0.220 | 0.000 | 0.000 | 0.848 | 0.0400 | --- | 7.07 | 2.2583 | 0.7658 |
| `friedman_3layer` | SR-PySR | 0.020 | 0.000 | 0.000 | 0.736 | 0.0000 | --- | 5.21 | 2.6771 | 0.6714 |
| `friedman_3layer` | Symbolic-LBBNN (V12) | 0.950 | 0.500 | 0.560 | 0.990 | 0.0000 | --- | 4.07 | 1.0818 | 0.9455 |
| `sindy_3d` | Symbolic-LBBNN (Option A Final) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.37 | 0.0501 | 0.9996 |
| `sindy_3d` | Symbolic-LBBNN (Option A Pre-Fix) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.45 | 0.0501 | 0.9996 |
| `sindy_3d` | FBMS-BGNLM | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.00 | 0.0501 | 0.9996 |
| `sindy_3d` | GAM | 0.020 | 0.000 | 0.000 | 0.910 | 0.2282 | --- | 15.09 | 1.9206 | 0.9682 |
| `sindy_3d` | Lasso | 0.020 | 0.000 | 0.000 | 0.860 | 0.0109 | --- | 6.14 | 2.0095 | 0.9464 |
| `sindy_3d` | MARS | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | 22.20 | 0.1008 | 0.9993 |
| `sindy_3d` | RandomForest | 0.000 | 0.000 | 0.000 | 0.714 | 0.0000 | --- | --- | 1.3905 | 0.9551 |
| `sindy_3d` | ReLU-LBBNN | 0.040 | 0.000 | 0.000 | 1.000 | 0.1609 | --- | 133.07 | 0.5823 | 0.9779 |
| `sindy_3d` | SR-Operon | 0.010 | 0.010 | 0.010 | 1.000 | 0.2900 | --- | 14.21 | 0.0932 | 0.9979 |
| `sindy_3d` | SR-PySR | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.02 | 0.0500 | 0.9996 |
| `sindy_3d` | Symbolic-LBBNN (V12) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.93 | 0.0501 | 0.9996 |

## 5. Joint 4-Task × 9-Method Hierarchical GLMM Contrasts (`glmmTMB`, $N = 3,600$)

Models use `(1 | dataset) + (1 | ds_method) + (1 | ds_seed)` (plus `(1 | dataset) + (1 | ds_seed)` sensitivity and per-task `(1 | seed_f)` fits in `glmm_final_4tasks.txt`), with `Symbolic-LBBNN (Option A Final)` as reference.

| Metric (Family) | Baseline Method | Contrast $\hat{\beta}$ [95% CI] | Ratio / OR | Wald $z$ | Raw $p$ | Bonferroni $p$ |
|---|---|---:|---:|---:|---:|---:|
| exact_discovery_strict (Binomial) | FBMS-BGNLM | -0.238 [-2.761, +2.284] | 0.788 | -0.19 | 8.53e-01 | 1.00e+00 |
| exact_discovery_strict (Binomial) | GAM | -10.271 [-13.968, -6.574] | 0.000 | -5.45 | 5.18e-08 | 4.14e-07 |
| exact_discovery_strict (Binomial) | Lasso | -10.271 [-13.968, -6.574] | 0.000 | -5.45 | 5.18e-08 | 4.14e-07 |
| exact_discovery_strict (Binomial) | MARS | -10.271 [-13.968, -6.574] | 0.000 | -5.45 | 5.18e-08 | 4.14e-07 |
| exact_discovery_strict (Binomial) | RandomForest | -10.271 [-13.968, -6.574] | 0.000 | -5.45 | 5.18e-08 | 4.14e-07 |
| exact_discovery_strict (Binomial) | ReLU-LBBNN | -10.271 [-13.968, -6.574] | 0.000 | -5.45 | 5.18e-08 | 4.14e-07 |
| exact_discovery_strict (Binomial) | SR-Operon | -9.456 [-12.835, -6.076] | 0.000 | -5.48 | 4.15e-08 | 3.32e-07 |
| exact_discovery_strict (Binomial) | SR-PySR | -1.912 [-4.407, +0.584] | 0.148 | -1.50 | 1.33e-01 | 1.00e+00 |
| exact_discovery_functional (Binomial) | FBMS-BGNLM | +0.530 [-2.433, +3.494] | 1.699 | +0.35 | 7.26e-01 | 1.00e+00 |
| exact_discovery_functional (Binomial) | GAM | -9.832 [-13.679, -5.985] | 0.000 | -5.01 | 5.48e-07 | 4.38e-06 |
| exact_discovery_functional (Binomial) | Lasso | -9.832 [-13.679, -5.985] | 0.000 | -5.01 | 5.48e-07 | 4.38e-06 |
| exact_discovery_functional (Binomial) | MARS | -9.832 [-13.679, -5.985] | 0.000 | -5.01 | 5.48e-07 | 4.38e-06 |
| exact_discovery_functional (Binomial) | RandomForest | -9.832 [-13.679, -5.985] | 0.000 | -5.01 | 5.48e-07 | 4.38e-06 |
| exact_discovery_functional (Binomial) | ReLU-LBBNN | -9.832 [-13.679, -5.985] | 0.000 | -5.01 | 5.48e-07 | 4.38e-06 |
| exact_discovery_functional (Binomial) | SR-Operon | -9.048 [-12.592, -5.505] | 0.000 | -5.00 | 5.60e-07 | 4.48e-06 |
| exact_discovery_functional (Binomial) | SR-PySR | -1.960 [-4.883, +0.963] | 0.141 | -1.31 | 1.89e-01 | 1.00e+00 |
| support_recovery (Binomial) | FBMS-BGNLM | +1.011 [-3.273, +5.295] | 2.749 | +0.46 | 6.44e-01 | 1.00e+00 |
| support_recovery (Binomial) | GAM | -6.936 [-11.135, -2.737] | 0.001 | -3.24 | 1.21e-03 | 9.65e-03 |
| support_recovery (Binomial) | Lasso | -5.392 [-9.522, -1.261] | 0.005 | -2.56 | 1.05e-02 | 8.42e-02 |
| support_recovery (Binomial) | MARS | -1.112 [-5.283, +3.059] | 0.329 | -0.52 | 6.01e-01 | 1.00e+00 |
| support_recovery (Binomial) | RandomForest | -4.249 [-8.391, -0.106] | 0.014 | -2.01 | 4.44e-02 | 3.55e-01 |
| support_recovery (Binomial) | ReLU-LBBNN | -6.858 [-11.099, -2.616] | 0.001 | -3.17 | 1.53e-03 | 1.22e-02 |
| support_recovery (Binomial) | SR-Operon | -4.797 [-8.838, -0.757] | 0.008 | -2.33 | 2.00e-02 | 1.60e-01 |
| support_recovery (Binomial) | SR-PySR | -0.923 [-5.109, +3.264] | 0.398 | -0.43 | 6.66e-01 | 1.00e+00 |
| var_fpr (Binomial) | FBMS-BGNLM | -1.064 [-4.759, +2.631] | 0.345 | -0.56 | 5.73e-01 | 1.00e+00 |
| var_fpr (Binomial) | GAM | +5.371 [+2.036, +8.706] | 215.123 | +3.16 | 1.60e-03 | 1.28e-02 |
| var_fpr (Binomial) | Lasso | +2.205 [-1.141, +5.551] | 9.069 | +1.29 | 1.97e-01 | 1.00e+00 |
| var_fpr (Binomial) | MARS | +0.619 [-2.900, +4.138] | 1.857 | +0.34 | 7.30e-01 | 1.00e+00 |
| var_fpr (Binomial) | RandomForest | +0.407 [-3.228, +4.043] | 1.502 | +0.22 | 8.26e-01 | 1.00e+00 |
| var_fpr (Binomial) | ReLU-LBBNN | +5.278 [+1.871, +8.684] | 195.886 | +3.04 | 2.39e-03 | 1.91e-02 |
| var_fpr (Binomial) | SR-Operon | +3.904 [+0.577, +7.232] | 49.607 | +2.30 | 2.15e-02 | 1.72e-01 |
| var_fpr (Binomial) | SR-PySR | -1.798 [-5.589, +1.992] | 0.166 | -0.93 | 3.52e-01 | 1.00e+00 |
| rel_rmse (Gamma) | FBMS-BGNLM | +0.288 [-0.764, +1.339] | 1.333 | +0.54 | 5.92e-01 | 1.00e+00 |
| rel_rmse (Gamma) | GAM | +2.940 [+1.888, +3.991] | 18.912 | +5.48 | 4.26e-08 | 3.41e-07 |
| rel_rmse (Gamma) | Lasso | +2.846 [+1.794, +3.897] | 17.217 | +5.30 | 1.13e-07 | 9.03e-07 |
| rel_rmse (Gamma) | MARS | +1.251 [+0.199, +2.302] | 3.493 | +2.33 | 1.97e-02 | 1.58e-01 |
| rel_rmse (Gamma) | RandomForest | +2.901 [+1.849, +3.952] | 18.189 | +5.41 | 6.41e-08 | 5.13e-07 |
| rel_rmse (Gamma) | ReLU-LBBNN | +2.867 [+1.816, +3.919] | 17.590 | +5.34 | 9.08e-08 | 7.26e-07 |
| rel_rmse (Gamma) | SR-Operon | +1.443 [+0.392, +2.495] | 4.235 | +2.69 | 7.14e-03 | 5.71e-02 |
| rel_rmse (Gamma) | SR-PySR | +0.320 [-0.732, +1.371] | 1.377 | +0.60 | 5.51e-01 | 1.00e+00 |
| test_r2 (Beta) | FBMS-BGNLM | -0.989 [-2.408, +0.430] | 0.372 | -1.37 | 1.72e-01 | 1.00e+00 |
| test_r2 (Beta) | GAM | -6.759 [-8.180, -5.337] | 0.001 | -9.32 | 1.20e-20 | 9.61e-20 |
| test_r2 (Beta) | Lasso | -5.305 [-6.721, -3.888] | 0.005 | -7.34 | 2.12e-13 | 1.69e-12 |
| test_r2 (Beta) | MARS | -2.660 [-4.078, -1.243] | 0.070 | -3.68 | 2.35e-04 | 1.88e-03 |
| test_r2 (Beta) | RandomForest | -5.490 [-6.906, -4.073] | 0.004 | -7.60 | 3.05e-14 | 2.44e-13 |
| test_r2 (Beta) | ReLU-LBBNN | -5.881 [-7.300, -4.461] | 0.003 | -8.12 | 4.62e-16 | 3.69e-15 |
| test_r2 (Beta) | SR-Operon | -4.703 [-6.126, -3.280] | 0.009 | -6.48 | 9.31e-11 | 7.45e-10 |
| test_r2 (Beta) | SR-PySR | -2.910 [-4.332, -1.487] | 0.054 | -4.01 | 6.08e-05 | 4.87e-04 |

## 6. Matched 10-Seed `C0` Stage-I vs. Stage-II Ablation (Seeds 1:10 × 4 Tasks)

| Benchmark | Stage | Edges | Terms | Active Exp | Var TPR | Var FPR | Support Rec. | Strict Exact | Func Exact | Exp Err | Test RMSE | Test $R^2$ | `nested_ok` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kepler` | A_Stage1_RawMPM | 13.00 | 4.50 | 2.70 | 1.000 | 0.0000 | 1.00 | 0.00 | 0.00 | 0.09211 | 0.0061 | 0.9998 | 1.00 |
| `kepler` | B_Stage2_FixedMaskMAP | 12.00 | 3.90 | 2.50 | 1.000 | 0.0000 | 1.00 | 0.60 | 0.60 | 0.02580 | 0.0051 | 0.9999 | 1.00 |
| `kepler` | C_UnifiedPrune_PreSnap | 5.00 | 1.00 | 1.00 | 1.000 | 0.0000 | 1.00 | 0.20 | 0.20 | 0.00271 | 0.0051 | 0.9999 | 1.00 |
| `kepler` | D_UnifiedPrune_PostSnap | 5.00 | 1.00 | 1.00 | 1.000 | 0.0000 | 1.00 | 1.00 | 1.00 | 0.00000 | 0.0051 | 0.9999 | 1.00 |
| `sindy_3d` | A_Stage1_RawMPM | 44.10 | 20.70 | 0.60 | 1.000 | 0.1273 | 0.10 | 0.10 | 0.10 | --- | 0.0510 | 0.9996 | 1.00 |
| `sindy_3d` | B_Stage2_FixedMaskMAP | 44.00 | 20.50 | 0.80 | 1.000 | 0.1182 | 0.10 | 0.10 | 0.10 | --- | 0.0506 | 0.9996 | 1.00 |
| `sindy_3d` | C_UnifiedPrune_PreSnap | 12.70 | 7.70 | 0.00 | 1.000 | 0.0000 | 1.00 | 1.00 | 1.00 | --- | 0.0504 | 0.9996 | 1.00 |
| `sindy_3d` | D_UnifiedPrune_PostSnap | 12.70 | 7.70 | 0.00 | 1.000 | 0.0000 | 1.00 | 1.00 | 1.00 | --- | 0.0503 | 0.9996 | 1.00 |
| `kepler_real` | A_Stage1_RawMPM | 12.00 | 4.20 | 2.50 | 1.000 | 0.1167 | 0.60 | 0.20 | 0.20 | 0.18939 | 0.0227 | 0.9999 | 1.00 |
| `kepler_real` | B_Stage2_FixedMaskMAP | 11.50 | 3.50 | 2.50 | 1.000 | 0.1500 | 0.50 | 0.30 | 0.30 | 0.11221 | 0.0159 | 1.0000 | 1.00 |
| `kepler_real` | C_UnifiedPrune_PreSnap | 8.40 | 1.90 | 1.70 | 1.000 | 0.1500 | 0.30 | 0.30 | 0.30 | 0.10512 | 0.0164 | 1.0000 | 1.00 |
| `kepler_real` | D_UnifiedPrune_PostSnap | 8.40 | 1.90 | 1.70 | 1.000 | 0.1500 | 0.30 | 0.30 | 0.30 | 0.09819 | 0.0164 | 1.0000 | 1.00 |
| `friedman_3layer` | A_Stage1_RawMPM | 28.70 | 6.20 | 2.60 | 0.980 | 0.0000 | 0.90 | 0.00 | 0.00 | --- | 1.1398 | 0.9404 | 1.00 |
| `friedman_3layer` | B_Stage2_FixedMaskMAP | 28.50 | 6.20 | 2.60 | 0.980 | 0.0000 | 0.90 | 0.00 | 0.00 | --- | 1.1257 | 0.9424 | 1.00 |
| `friedman_3layer` | C_UnifiedPrune_PreSnap | 11.20 | 2.90 | 1.00 | 0.980 | 0.0000 | 0.90 | 0.00 | 0.00 | --- | 1.0833 | 0.9469 | 1.00 |
| `friedman_3layer` | D_UnifiedPrune_PostSnap | 11.20 | 2.90 | 1.00 | 0.980 | 0.0000 | 0.90 | 0.60 | 0.80 | --- | 1.0831 | 0.9468 | 1.00 |

## 7. 100-Seed Held-Out UQ Calibration & Sharpness Summary (Student-$t_{\nu_r}$ Readout)

| Benchmark | True $\sigma_\epsilon$ | $\hat{\sigma}_{\text{post}}$ | 95% PI Coverage [95% CI] | 95% PI Width | Test NLL | Mean 95% CI Cov. | Mean 95% CI Width | $\beta$ 95% CI Cov. ($n$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kepler` | 0.005 | 0.0050 | 0.948 [0.945, 0.952] | 0.0196 | -3.8766 | 0.895 | 0.00094 | 0.879 (99) |
| `sindy_3d` | 0.050 | 0.0498 | 0.949 [0.947, 0.951] (q1=0.947, q2=0.951, q3=0.949) | 0.1964 | -1.5736 | 0.914 | 0.01379 | 0.968 (99) |
| `kepler_real` | --- | 0.0165 | 0.972 [0.969, 0.974] | 0.0650 | -2.5068 | --- | --- | --- |
| `friedman_3layer` | 1.000 | 1.0142 | 0.946 [0.943, 0.949] | 4.0022 | 1.4519 | 0.763 | 0.35363 | 0.922 (64) |

## 8. Representative Discovered Formulas

### `kepler`
- **Best (Seed 1 | RMSE=0.0050 | edges=5):** `1 * M_star^(1/3) * T^(2/3)`
- **Median (Seed 15 | RMSE=0.0050 | edges=5):** `1 * M_star^(1/3) * T^(2/3)`
- **Failure Mode (Seed 65 | RMSE=0.0053 | edges=5):** `1 * M_star^(1/3) * T^0.668`

### `sindy_3d`
- **Best (Seed 76 | RMSE=0.0477 | edges=12):** `1.501 * sin(x1) - 1 * x2 - 1 * x3 || 1.001 * x1 + 0.201 * x2 || 0.388 + 4.927 * (0.098 * x1 + 0.516 * x3 - 0.561)^2 - 2.242 * (-0.146 * x1 + 0.765 * x3 + 0.83)^2`
- **Median (Seed 26 | RMSE=0.0500 | edges=14):** `1.5 * sin(x1) - 1.002 * x2 - 1 * x3 || 0.999 * x1 + 0.2 * x2 || 0.395 + 0.834 * (0.268 * x1 + 1.126 * x3)^2 - 0.951 * (0.492 * -0.504 * x1 + 1.055 * x3)^2 - 5.7 * x3`
- **Failure Mode:** None (100/100 exact recovery).

### `kepler_real`
- **Best (Seed 90 | RMSE=0.0255 | edges=6):** `1.005 * M_star^0.331 * T^(2/3) - 0.001 * T`
- **Median (Seed 56 | RMSE=0.0177 | edges=5):** `0.998 * M_star^0.329 * T^0.667`
- **Failure Mode (Seed 14 | RMSE=0.0635 | edges=10):** `1.006 * M_star^0.322 * T^0.67 - 0.004 * T^(4/3) * ecc^(8/5) - 0.004 * T`

### `friedman_3layer`
- **Best (Seed 29 | RMSE=0.8999 | edges=11):** `-9.986 * sin(-pi * x1 * x2) + 2.569 * (1.62 * (2.187 * x3 - 1.101)^2 + 3.955 * x4 + 1.894 * x5)`
- **Median (Seed 32 | RMSE=1.0189 | edges=10):** `-9.9 * sin(-pi * x1 * x2) + 1.813 * (3.319 * x3 - 1.667)^2 + 10.292 * x4 + 4.978 * x5`
- **Failure Mode (Seed 2 | RMSE=1.6160 | edges=9):** `2.345 + 9.661 * sin(3.293 * x1^(7/6) * x2) + 3.162 * (3.15 * x4 + 1.397 * x5)`

