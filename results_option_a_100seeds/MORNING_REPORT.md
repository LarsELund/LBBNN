# Option A Overnight Evaluation — Morning Report

- **Branch:** `exp/pure-lrt-single-stage` (isolated from `feature/symbolic-bgnlm-lbbnn`, tag `backup/v12-complete-with-logic`, `results/`, and `paper/`)
- **Universal Hyperparameters:** `use_concrete = FALSE`, `rho_init = -3.5`, `std = 5.0`, `prior_sd_post = 5.0`, `epochs = 600`, `lr = 0.02` (`cosine`), `lambda_lr_mult = 2.5`, `n_restarts = 3`, `elbo_mc_draws = 20`, `select_by = "stage2_laplace"`, `post_mode = "unified_laplace_prune"` (zero per-benchmark tuning, zero Stage-2 heuristics).

## 1. Self-Refinement Gate Summary (Seeds 1:5 x 4 Benchmarks)

| Candidate | `burnin_frac` | `kl_warmup_frac` | Eligible Floor | Composite Strict Score | Kepler Exact | Exoplanets Exact | Friedman Strict (Func) | Friedman Var TPR | SINDy Exact | Mean Post Edges |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** (Winner) | 0.00 | 0.30 | PASS | 0.800 | 1.00 | 0.60 | 0.60 (0.80) | 0.96 | 1.00 | 8.75 |
| **C1** | 0.15 | 0.35 | FAIL | 0.700 | 0.60 | 0.40 | 0.80 (0.80) | 1.00 | 1.00 | 9.15 |
| **C2b** | 0.08 | 0.30 | FAIL | 0.750 | 0.60 | 0.60 | 0.80 (0.80) | 1.00 | 1.00 | 8.80 |

Winner selected deterministically: **`C0`** (`burnin_frac = 0.00`, `kl_warmup_frac = 0.30`, only candidate meeting the hard eligibility floor across all 4 tasks; `C1` and `C2b` achieved higher Friedman TPR (`1.00` vs `0.96`) and strict exact (`0.80` vs `0.60`) on 5 seeds but fell to `0.60` on 5-seed Kepler vs the `>= 0.80` floor).

## 2. 400/400 Audit Checklist

- [x] **400 / 400 completed runs:** `100/100` seeds on `kepler`, `sindy_3d`, `kepler_real`, and `friedman_3layer`.
- [x] **400 / 400 strict MPM nesting verified:** `all(nested_ok == TRUE)` across pre-snap and post-snap states.
- [x] **Zero unexpected missing values:** `0` NAs/NaNs in edges, terms, TPR/FPR, support/exact flags, RMSE, $R^2$, formulas.
- [x] **V12 train/test split parity verified:** `identical()` confirmed against `bench_kepler.R`, `bench_nonlinear.R`, and `bench_sindy_3d.R`.

## 3. 100-Seed Option A (`C0`) Summary Metrics (Mean & 95% CI)

| Benchmark | Raw Edges → Post Edges | Raw Terms → Post Terms | Var TPR | Var FPR | Support Rec. | Strict Exact (Pre → Post) | Functional Exact | Exp Err (Post) | Test RMSE (Post) | Test $R^2$ (Post) | Sec/Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `kepler` | 13.93 → 5.00 | 4.97 → 1.00 | 1.000 | 0.0000 | 100.0% [96.3%, 100.0%] | 22.0% → 52.0% [42.3%, 61.5%] | 52.0% [42.3%, 61.5%] | 0.0022 [0.0017, 0.0028] | 0.0050 [0.0050, 0.0051] | 0.9999 [0.9999, 0.9999] | 263.7 |
| `sindy_3d` | 49.06 → 12.92 | 21.26 → 7.45 | 1.000 | 0.0000 | 100.0% [96.3%, 100.0%] | 100.0% → 100.0% [96.3%, 100.0%] | 100.0% [96.3%, 100.0%] | --- | 0.0501 [0.0499, 0.0503] | 0.9996 [0.9996, 0.9996] | 402.2 |
| `kepler_real` | 13.43 → 6.18 | 4.47 → 1.31 | 1.000 | 0.0533 | 71.0% [61.5%, 79.0%] | 70.0% → 70.0% [60.4%, 78.1%] | 70.0% [60.4%, 78.1%] | 0.0317 [0.0204, 0.0447] | 0.0187 [0.0174, 0.0202] | 1.0000 [1.0000, 1.0000] | 375.3 |
| `friedman_3layer` | 31.20 → 11.39 | 6.74 → 3.46 | 0.998 | 0.0020 | 98.0% [93.0%, 99.4%] | 0.0% → 51.0% [41.3%, 60.6%] | 61.0% [51.2%, 70.0%] | --- | 1.0347 [1.0201, 1.0528] | 0.9510 [0.9488, 0.9527] | 479.1 |

> **Synthetic Kepler Exponent Precision Diagnostic:** `100/100` Option A seeds recovered the exact 5-edge single-monomial law structure `c + alpha * M_star^w1 * T^w2` with zero confounders, and `99/100` achieved `exp_err_post < 0.01` (`median = 0.00094`, `mean = 0.00223`). Under the strict `< 1e-3` cutoff, `52/100` snapped cleanly to `M_star^(1/3) * T^(2/3)`, whereas the other `48/100` (e.g., `0.003 + 0.997 * M_star^0.334 * T^0.668`) stopped after snapping one exponent because `snap_bottom_up_laplace()` in [R/train_symbolic_lbbnn.R](file:///Users/aliaksandrhome/Rprojects/SymolicLBBNN/R/train_symbolic_lbbnn.R#L2349) currently gates L-BFGS re-polishing of sibling exponents on `l_idx < n_hid` rather than `l_idx <= n_hid`.

## 4. Side-by-Side Comparison vs. V12 & All 8 Continuous Baselines ($M = 100$ Seeds)

| Benchmark | Method | Support Rec. | Strict Exact | Functional Exact | Var TPR | Var FPR | Exp Err | Terms | Test RMSE | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kepler` | Symbolic-LBBNN (Option A) | 1.000 | 0.520 | 0.520 | 1.000 | 0.0000 | 0.0022 | 1.00 | 0.0050 | 0.9999 |
| `kepler` | FBMS-BGNLM | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 1.00 | 0.0050 | 0.9999 |
| `kepler` | GAM | 0.080 | 0.000 | 0.000 | 1.000 | 0.2413 | --- | 9.54 | 0.0555 | 0.9840 |
| `kepler` | Lasso | 0.980 | 0.000 | 0.000 | 1.000 | 0.0025 | --- | 2.02 | 0.0686 | 0.9754 |
| `kepler` | MARS | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | 8.43 | 0.0131 | 0.9991 |
| `kepler` | RandomForest | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | --- | 0.1104 | 0.9368 |
| `kepler` | ReLU-LBBNN | 0.920 | 0.000 | 0.000 | 0.960 | 0.0000 | --- | 1.96 | 0.1054 | 0.9321 |
| `kepler` | SR-Operon | 0.900 | 0.000 | 0.000 | 1.000 | 0.0163 | 0.2173 | 4.09 | 0.0194 | 0.9971 |
| `kepler` | SR-PySR | 1.000 | 0.860 | 0.860 | 1.000 | 0.0000 | 0.0013 | 1.00 | 0.0051 | 0.9999 |
| `kepler` | Symbolic-LBBNN (V12) | 1.000 | 0.940 | 0.940 | 1.000 | 0.0000 | 0.0004 | 1.00 | 0.0050 | 0.9999 |
| `kepler_real` | Symbolic-LBBNN (Option A) | 0.710 | 0.700 | 0.700 | 1.000 | 0.0533 | 0.0317 | 1.31 | 0.0187 | 1.0000 |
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
| `friedman_3layer` | Symbolic-LBBNN (Option A) | 0.980 | 0.510 | 0.610 | 0.998 | 0.0020 | --- | 3.46 | 1.0347 | 0.9510 |
| `friedman_3layer` | FBMS-BGNLM | 1.000 | 0.250 | 0.900 | 1.000 | 0.0000 | --- | 4.48 | 1.0120 | 0.9534 |
| `friedman_3layer` | GAM | 0.200 | 0.000 | 0.000 | 1.000 | 0.2760 | --- | 15.63 | 1.6425 | 0.8772 |
| `friedman_3layer` | Lasso | 0.370 | 0.000 | 0.000 | 0.892 | 0.0280 | --- | 4.60 | 2.5895 | 0.6954 |
| `friedman_3layer` | MARS | 0.950 | 0.000 | 0.000 | 1.000 | 0.0100 | --- | 18.82 | 1.1026 | 0.9447 |
| `friedman_3layer` | RandomForest | 0.770 | 0.000 | 0.000 | 0.954 | 0.0000 | --- | --- | 2.1773 | 0.7848 |
| `friedman_3layer` | ReLU-LBBNN | 0.000 | 0.000 | 0.000 | 1.000 | 1.0000 | --- | 157.35 | 2.9754 | 0.5917 |
| `friedman_3layer` | SR-Operon | 0.220 | 0.000 | 0.000 | 0.848 | 0.0400 | --- | 7.07 | 2.2583 | 0.7658 |
| `friedman_3layer` | SR-PySR | 0.020 | 0.000 | 0.000 | 0.736 | 0.0000 | --- | 5.21 | 2.6771 | 0.6714 |
| `friedman_3layer` | Symbolic-LBBNN (V12) | 0.950 | 0.500 | 0.560 | 0.990 | 0.0000 | --- | 4.07 | 1.0818 | 0.9455 |
| `sindy_3d` | Symbolic-LBBNN (Option A) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.45 | 0.0501 | 0.9996 |
| `sindy_3d` | FBMS-BGNLM | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.00 | 0.0501 | 0.9996 |
| `sindy_3d` | GAM | 0.020 | 0.000 | 0.000 | 0.910 | 0.2282 | --- | 15.09 | 1.9206 | 0.9682 |
| `sindy_3d` | Lasso | 0.020 | 0.000 | 0.000 | 0.860 | 0.0109 | --- | 6.14 | 2.0095 | 0.9464 |
| `sindy_3d` | MARS | 1.000 | 0.000 | 0.000 | 1.000 | 0.0000 | --- | 22.20 | 0.1008 | 0.9993 |
| `sindy_3d` | RandomForest | 0.000 | 0.000 | 0.000 | 0.714 | 0.0000 | --- | --- | 1.3905 | 0.9551 |
| `sindy_3d` | ReLU-LBBNN | 0.040 | 0.000 | 0.000 | 1.000 | 0.1609 | --- | 133.07 | 0.5823 | 0.9779 |
| `sindy_3d` | SR-Operon | 0.010 | 0.010 | 0.010 | 1.000 | 0.2900 | --- | 14.21 | 0.0932 | 0.9979 |
| `sindy_3d` | SR-PySR | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.02 | 0.0500 | 0.9996 |
| `sindy_3d` | Symbolic-LBBNN (V12) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | --- | 7.93 | 0.0501 | 0.9996 |

## 5. Joint 4-Task x 9-Method Hierarchical GLMM Contrasts (`glmmTMB`, $N = 3,600$)

Models use `(1 | dataset) + (1 | ds_method) + (1 | ds_seed)` (plus `(1 | dataset) + (1 | ds_seed)` sensitivity and per-task `(1 | seed_f)` fits in `glmm_option_a_4tasks.txt`), with `Symbolic-LBBNN (Option A)` as reference.

| Metric (Family) | Baseline Method | Contrast $\hat{\beta}$ [95% CI] | Ratio / OR | Wald $z$ | Raw $p$ | Bonferroni $p$ |
|---|---|---:|---:|---:|---:|---:|
| exact_discovery_strict (Binomial) | FBMS-BGNLM | +0.924 [-2.013, +3.860] | 2.519 | +0.62 | 5.37e-01 | 1.00e+00 |
| exact_discovery_strict (Binomial) | GAM | -8.802 [-12.655, -4.948] | 0.000 | -4.48 | 7.57e-06 | 6.05e-05 |
| exact_discovery_strict (Binomial) | Lasso | -8.802 [-12.655, -4.948] | 0.000 | -4.48 | 7.57e-06 | 6.05e-05 |
| exact_discovery_strict (Binomial) | MARS | -8.802 [-12.655, -4.948] | 0.000 | -4.48 | 7.57e-06 | 6.05e-05 |
| exact_discovery_strict (Binomial) | RandomForest | -8.802 [-12.655, -4.948] | 0.000 | -4.48 | 7.57e-06 | 6.05e-05 |
| exact_discovery_strict (Binomial) | ReLU-LBBNN | -8.802 [-12.655, -4.948] | 0.000 | -4.48 | 7.57e-06 | 6.05e-05 |
| exact_discovery_strict (Binomial) | SR-Operon | -8.014 [-11.607, -4.421] | 0.000 | -4.37 | 1.23e-05 | 9.86e-05 |
| exact_discovery_strict (Binomial) | SR-PySR | -0.752 [-3.687, +2.183] | 0.472 | -0.50 | 6.16e-01 | 1.00e+00 |
| exact_discovery_functional (Binomial) | FBMS-BGNLM | +1.635 [-1.484, +4.753] | 5.127 | +1.03 | 3.04e-01 | 1.00e+00 |
| exact_discovery_functional (Binomial) | GAM | -8.621 [-12.466, -4.775] | 0.000 | -4.39 | 1.11e-05 | 8.91e-05 |
| exact_discovery_functional (Binomial) | Lasso | -8.621 [-12.466, -4.775] | 0.000 | -4.39 | 1.11e-05 | 8.91e-05 |
| exact_discovery_functional (Binomial) | MARS | -8.621 [-12.466, -4.775] | 0.000 | -4.39 | 1.11e-05 | 8.91e-05 |
| exact_discovery_functional (Binomial) | RandomForest | -8.621 [-12.466, -4.775] | 0.000 | -4.39 | 1.11e-05 | 8.91e-05 |
| exact_discovery_functional (Binomial) | ReLU-LBBNN | -8.621 [-12.466, -4.775] | 0.000 | -4.39 | 1.11e-05 | 8.91e-05 |
| exact_discovery_functional (Binomial) | SR-Operon | -7.861 [-11.454, -4.268] | 0.000 | -4.29 | 1.80e-05 | 1.44e-04 |
| exact_discovery_functional (Binomial) | SR-PySR | -0.796 [-3.881, +2.289] | 0.451 | -0.51 | 6.13e-01 | 1.00e+00 |
| support_recovery (Binomial) | FBMS-BGNLM | +0.967 [-3.304, +5.237] | 2.630 | +0.44 | 6.57e-01 | 1.00e+00 |
| support_recovery (Binomial) | GAM | -6.965 [-11.150, -2.780] | 0.001 | -3.26 | 1.11e-03 | 8.85e-03 |
| support_recovery (Binomial) | Lasso | -5.424 [-9.540, -1.307] | 0.004 | -2.58 | 9.81e-03 | 7.85e-02 |
| support_recovery (Binomial) | MARS | -1.155 [-5.312, +3.002] | 0.315 | -0.54 | 5.86e-01 | 1.00e+00 |
| support_recovery (Binomial) | RandomForest | -4.287 [-8.415, -0.158] | 0.014 | -2.03 | 4.19e-02 | 3.35e-01 |
| support_recovery (Binomial) | ReLU-LBBNN | -6.889 [-11.116, -2.662] | 0.001 | -3.19 | 1.40e-03 | 1.12e-02 |
| support_recovery (Binomial) | SR-Operon | -4.832 [-8.859, -0.806] | 0.008 | -2.35 | 1.87e-02 | 1.49e-01 |
| support_recovery (Binomial) | SR-PySR | -0.964 [-5.137, +3.209] | 0.381 | -0.45 | 6.51e-01 | 1.00e+00 |
| var_fpr (Binomial) | FBMS-BGNLM | -0.988 [-4.675, +2.699] | 0.372 | -0.53 | 5.99e-01 | 1.00e+00 |
| var_fpr (Binomial) | GAM | +5.447 [+2.119, +8.776] | 232.135 | +3.21 | 1.34e-03 | 1.07e-02 |
| var_fpr (Binomial) | Lasso | +2.276 [-1.061, +5.614] | 9.738 | +1.34 | 1.81e-01 | 1.00e+00 |
| var_fpr (Binomial) | MARS | +0.694 [-2.817, +4.205] | 2.002 | +0.39 | 6.98e-01 | 1.00e+00 |
| var_fpr (Binomial) | RandomForest | +0.486 [-3.142, +4.114] | 1.626 | +0.26 | 7.93e-01 | 1.00e+00 |
| var_fpr (Binomial) | ReLU-LBBNN | +5.355 [+1.955, +8.754] | 211.604 | +3.09 | 2.02e-03 | 1.62e-02 |
| var_fpr (Binomial) | SR-Operon | +3.978 [+0.658, +7.298] | 53.411 | +2.35 | 1.88e-02 | 1.51e-01 |
| var_fpr (Binomial) | SR-PySR | -1.725 [-5.508, +2.058] | 0.178 | -0.89 | 3.71e-01 | 1.00e+00 |
| rel_rmse (Gamma) | FBMS-BGNLM | +0.286 [-0.766, +1.338] | 1.331 | +0.53 | 5.94e-01 | 1.00e+00 |
| rel_rmse (Gamma) | GAM | +2.938 [+1.887, +3.990] | 18.885 | +5.48 | 4.34e-08 | 3.47e-07 |
| rel_rmse (Gamma) | Lasso | +2.845 [+1.793, +3.896] | 17.194 | +5.30 | 1.15e-07 | 9.18e-07 |
| rel_rmse (Gamma) | MARS | +1.249 [+0.198, +2.301] | 3.488 | +2.33 | 1.99e-02 | 1.59e-01 |
| rel_rmse (Gamma) | RandomForest | +2.899 [+1.848, +3.951] | 18.164 | +5.40 | 6.52e-08 | 5.21e-07 |
| rel_rmse (Gamma) | ReLU-LBBNN | +2.866 [+1.814, +3.918] | 17.569 | +5.34 | 9.21e-08 | 7.37e-07 |
| rel_rmse (Gamma) | SR-Operon | +1.442 [+0.390, +2.494] | 4.229 | +2.69 | 7.20e-03 | 5.76e-02 |
| rel_rmse (Gamma) | SR-PySR | +0.319 [-0.733, +1.370] | 1.375 | +0.59 | 5.53e-01 | 1.00e+00 |
| test_r2 (Beta) | FBMS-BGNLM | -0.982 [-2.402, +0.439] | 0.375 | -1.35 | 1.75e-01 | 1.00e+00 |
| test_r2 (Beta) | GAM | -6.759 [-8.182, -5.336] | 0.001 | -9.31 | 1.32e-20 | 1.05e-19 |
| test_r2 (Beta) | Lasso | -5.305 [-6.723, -3.887] | 0.005 | -7.33 | 2.24e-13 | 1.79e-12 |
| test_r2 (Beta) | MARS | -2.659 [-4.078, -1.240] | 0.070 | -3.67 | 2.39e-04 | 1.92e-03 |
| test_r2 (Beta) | RandomForest | -5.490 [-6.908, -4.072] | 0.004 | -7.59 | 3.24e-14 | 2.60e-13 |
| test_r2 (Beta) | ReLU-LBBNN | -5.881 [-7.301, -4.460] | 0.003 | -8.11 | 4.97e-16 | 3.98e-15 |
| test_r2 (Beta) | SR-Operon | -4.703 [-6.128, -3.279] | 0.009 | -6.47 | 9.70e-11 | 7.76e-10 |
| test_r2 (Beta) | SR-PySR | -2.913 [-4.337, -1.489] | 0.054 | -4.01 | 6.08e-05 | 4.86e-04 |

## 6. Representative Discovered Formulas

### `kepler`
- **Best (Seed 1 | RMSE=0.0050 | edges=5):** `1 * M_star^(1/3) * T^(2/3)`
- **Median (Seed 60 | RMSE=0.0050 | edges=5):** `-0.004 + 1.004 * M_star^0.333 * T^0.664`
- **Failure Mode (Seed 55 | RMSE=0.0057 | edges=5):** `0.011 + 0.99 * M_star^0.336 * T^0.671`

### `sindy_3d`
- **Best (Seed 76 | RMSE=0.0477 | edges=12):** `1.501 * sin(x1) - 1 * x2 - 1 * x3 || 1.001 * x1 + 0.201 * x2 || 0.389 + 4.927 * (0.098 * x1 + 0.516 * x3 - 0.561)^2 - 2.242 * (-0.146 * x1 + 0.765 * x3 + 0.83)^2`
- **Median (Seed 26 | RMSE=0.0500 | edges=14):** `1.5 * sin(x1) - 1.002 * x2 - 1 * x3 || 0.999 * x1 + 0.2 * x2 || 0.395 + 0.835 * (0.268 * x1 + 1.126 * x3)^2 - 0.951 * (0.492 * -0.504 * x1 + 1.055 * x3)^2 - 5.7 * x3`
- **Failure Mode:** None (100/100 exact recovery).

### `kepler_real`
- **Best (Seed 83 | RMSE=0.0235 | edges=5):** `1 * M_star^0.331 * T^(2/3)`
- **Median (Seed 68 | RMSE=0.0178 | edges=12):** `-0.005 + 0.185 * T^(3/4) + 0.791 * M_star^(2/5) * T^0.631 + 0.056 * T^0.848 * T_eff^(4/5) - 0.015 * T`
- **Failure Mode (Seed 14 | RMSE=0.0658 | edges=10):** `1.006 * M_star^0.323 * T^0.671 - 0.004 * T^(4/3) * ecc^(8/5) - 0.005 * T`

### `friedman_3layer`
- **Best (Seed 29 | RMSE=0.8999 | edges=11):** `-9.986 * sin(-pi * x1 * x2) + 2.429 * (1.64 * (2.236 * x3 - 1.126)^2 + 4.184 * x4 + 2.001 * x5)`
- **Median (Seed 3 | RMSE=1.0195 | edges=12):** `-0.109 - 9.999 * sin(-pi * x1 * x2) - 2.774 * (-1.869 * (2.005 * x3 - 1)^2 + 2.162 * (-1.658 * x4 - 0.835 * x5))`
- **Failure Mode (Seed 2 | RMSE=1.6024 | edges=9):** `2.072 + 9.816 * sin(3.232 * x1^1.08 * x2) + 3.177 * (3.152 * x4 + 1.397 * x5)`

