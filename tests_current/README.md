# Reproducible Experiment & Analysis Scripts (`tests_current/`)

This directory consolidates all scripts required to reproduce the simulation studies, empirical evaluations, ablations, hierarchical GLMM analyses, tables, and figures reported in *CRISP inference for Neuro-Symbolic Input-Skip Latent Binary Bayesian Neural Networks*.

Run scripts from the repository root (with the `LBBNN` package installed or loaded via `devtools::load_all()`).

## 1. Primary 4 x 100-Seed CRISP Benchmarks & Baselines (Sections 3.1--3.5, Appendices A--B)
- `bench_kepler.R` — Data generators for Synthetic Kepler and NASA Exoplanet Archive benchmarks.
- `bench_nonlinear.R` — Data generator for the Friedman #1 nonlinear regression benchmark.
- `bench_sindy_3d.R` — 3D Rössler--Lorenz SINDy benchmark runner and data generator.
- `bench_baselines.R` — Baseline runners (`FBMS-BGNLM`, `MARS`, `GAM`, `Lasso`, `RandomForest`, `ReLU-LBBNN`, and wrappers for native `SR-PySR` / `SR-Operon`).
- `run_native_sr.py` — Native Python `PySR` symbolic regression runner.
- `run_native_pyoperon.py` — Native C++ `pyoperon` symbolic regression runner.
- `option_a_final_helpers.R` — Shared CRISP runner, strict evaluation helpers, and UQ audit utilities.
- `run_fullcov_vi_final_100seeds.R` — Main 4 x 100-seed CRISP benchmark driver (outputs in `results_fullcov_vi_final_100seeds/`).
- `run_baselines_cli.R` — CLI driver for the 8 comparator baselines (outputs in `results_baselines/`).
- `summarize_option_a_final_100seeds.R` — Per-task and joint cross-benchmark `glmmTMB` statistical summaries.
- `build_continuous_paper_tables.R` — LaTeX table generator for primary results and GLMM appendix tables.

## 2. Matched 10-Seed CRISP Steps C--S Ablation (Figure 2c, Appendix C)
- `run_option_a_matched_ablation_10seeds.R` — Matched 10-seed progression across Steps C, R, I, and S on the same winning restart per seed.

## 3. Five-Backend Step P Conditional Posterior Comparison (2,000 Runs; Section 3.6, Appendix D)
- `stage2_cache_helpers.R` — Serialization helpers for frozen Steps C--S submodels.
- `cache_stage2a_models_100seeds.R` — Caches all 400 selected Steps C--S graphs (`results_stage2b_uq_100seeds/`).
- `run_stage2b_all_backends_100seeds.R` — Runs all five Step P backends (`fullcov_vi`, `meanfield_vi`, `full_laplace`, `mnf`, `readout_laplace`) paired across the 400 cached models.
- `analyze_stage2b_glmm.R` — Hierarchical GLMM comparison of the five Step P backends.

## 4. Eight-Dataset x 10-Fold UCI Regression & Classification Suite (720 Runs; Appendix E)
- `uci_benchmark_helpers.R` — Offline-first dataset loaders (using bundled `data/*.rda` in `LBBNN`), deterministic 10-fold CV splits, and zero-leakage positive affine scaling.
- `run_uci_native_sr.py` — Native Python `PySR` / `pyoperon` runner for UCI benchmarks.
- `run_uci_suite.R` — Full 8-dataset x 10-fold x 9-method benchmark driver (`results_uci/`).
- `analyze_uci_glmm.R` — Per-dataset and pooled hierarchical GLMM contrasts for regression and binary classification.

## 5. Publication Figures
- `generate_bw_figures_continuous.R` — Monochrome publication figure generator (`paper_final/figures_continuous/`).
