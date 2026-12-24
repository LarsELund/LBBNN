# Symbolic-LBBNN (`LBBNN`, branch `feature/symbolic-bgnlm-lbbnn`)

**Neuro-Symbolic Input-Skip Latent Binary Bayesian Neural Networks** implemented in R using `torch` (LibTorch backend).

This branch extends the `LBBNN` R package (standard input-skip Latent Binary Bayesian Neural Networks from Skaaret-Lund et al., 2024 and Høyheim et al., 2025) with **Symbolic-LBBNN**, a differentiable Bayesian framework for discovering explicit algebraic equations, fractional power laws, nonlinear regression functions, and multivariate dynamical systems with calibrated predictive uncertainty directly from noisy data.

Standard `lbbnn_net` models remain fully backward compatible.

---

## What This Repository Is For

- **R Package (`LBBNN` v0.1.5):** Provides both standard input-skip LBBNNs (`lbbnn_net`, `train_lbbnn`) and neuro-symbolic LBBNNs (`lbbnn_symbolic_net`, `train_symbolic_lbbnn`, `fit_symbolic_lbbnn_multistart`, `extract_symbolic_mpm`, `post_train_conditional_posterior`).
- **Bundled Datasets (`data/`):** Includes all 12 benchmark datasets—the 4 primary symbolic discovery benchmarks (Synthetic Kepler, Open Exoplanet Catalogue, Friedman #1, and 3D Rössler–Lorenz SINDy) and all 8 UCI regression and binary classification datasets.
- **Machine-Checked Formal Proofs (`inst/lean/`):** Lean 4 formalization (`crisp_theory_proofs.lean`) verifying the modular algebraic and asymptotic lemmas underlying the PAC-Bayes oracle inequality and Laplace-score selection consistency results.
- **Reproducible Experiment Suite (`tests_current/`):** Self-contained R and Python scripts to reproduce the primary 4×100-seed benchmarks, 8 comparator baselines, matched 10-seed CRISP ablation, 2,000-run 5-backend conditional posterior comparison, 720-run UCI benchmark suite, hierarchical GLMM analyses, tables, and monochrome figures.
- **Aggregated Result Artifacts (`results_*/`):** Summary CSVs, GLMM contrast tables, and reports from the benchmark suites (large raw model checkpoints and caches are git-ignored).

---

## Methodology: The Five-Step CRISP Pipeline

`Symbolic-LBBNN` embeds a heterogeneous bank of domain-safe symbolic primitives (`id`, `square`, `cube`, `sqrt`, `inv`, `log`, `exp`, `clog`, trigonometric and product/interaction pathways) inside an input-skip LBBNN governed by complexity-penalized spike-and-slab inclusion priors. Continuous `clog -> exp` pathways generalize fractional polynomials smoothly in exponent space.

Inference follows the five-step **CRISP** pipeline:

1. **C — Candidate search:** Variational spike-and-slab structural learning with pure Local Reparameterization Trick (`use_concrete = FALSE`, `rho_init = -3.5`), immediate linear KL warmup (`burnin_frac = 0.0`, `kl_warmup_frac = 0.30`), decoupled Adam logit preconditioning (`lambda_lr_mult = 2.5`), and active-path Median Probability Model (MPM) extraction ($\to \mathcal{M}_{\text{MPM}}$).
2. **R — Refit:** Fixed-mask MAP weight debiasing on $\mathcal{M}_{\text{MPM}}$ under the shared slab prior $\mathcal{N}(0, \sigma_w^2 \mathbf{I})$ ($\sigma_w = 5.0$).
3. **I — Iterative pruning:** Top-down Laplace marginal-likelihood edge and bias deletion strictly nested within $\mathcal{M}_{\text{MPM}}$.
4. **S — Snapping (optional):** Bottom-up conditional MAP rational snapping to irreducible Farey rationals $\mathcal{Q}_{6,3}$ (encompassing the classical fractional polynomial power grid $\{-2, -1, -1/2, 1/2, 1, 2, 3\}$ as well as physical exponents such as $1/3$ and $2/3$) and rational $\pi$-multiples ($\to \mathcal{M}^* \subseteq \mathcal{M}_{\text{MPM}}$).
5. **P — Posterior inference:** Modular conditional posterior post-training over the remaining unlocked free parameters $\boldsymbol{\theta}_{\mathcal{M}^*}$ via `post_train_conditional_posterior()`, supporting five backends under the same prior ($\sigma_w = 5.0$ and Jeffreys noise prior):
   - `fullcov_vi` *(default)*: Full-covariance Cholesky Gaussian VI with exact CAVI noise-variance updates.
   - `meanfield_vi`: Diagonal mean-field Gaussian VI with exact CAVI noise-variance updates.
   - `full_laplace`: Full-subnetwork autograd Hessian Laplace approximation.
   - `mnf`: Joint RealNVP normalizing flow with exact CAVI noise-variance updates.
   - `readout_laplace`: Last-layer fixed-feature Student-$t$ readout approximation.

---

## Installation

Install directly from this branch on GitHub:

```r
# install.packages("remotes")
remotes::install_github("LarsELund/LBBNN", ref = "feature/symbolic-bgnlm-lbbnn")

# Install LibTorch backend binaries on first use
torch::install_torch()
```

Or install locally from a cloned copy of the repository:

```r
devtools::install()
```

*(Note: Optional baseline runners in `tests_current/` require Python with `PySR` / `pyoperon`, and GLMM analysis scripts require `glmmTMB`.)*

---

## Quick Start

### 1. Symbolic-LBBNN (CRISP Pipeline)

```r
library(LBBNN)
library(torch)

# Load the bundled Synthetic Kepler benchmark (seed 1)
data("kepler_synthetic")
tr <- kepler_synthetic[kepler_synthetic$split == "train", ]
te <- kepler_synthetic[kepler_synthetic$split == "test", ]

x_cols <- c("M_star", "T_period", paste0("x", 3:10))
x_tr <- torch_tensor(as.matrix(tr[, x_cols]), dtype = torch_float())
y_tr <- torch_tensor(matrix(tr$a, ncol = 1), dtype = torch_float())
train_dl <- dataloader(tensor_dataset(x_tr, y_tr), batch_size = nrow(tr), shuffle = FALSE)

# Define heterogeneous symbolic operator bank and shared complexity priors
p <- length(x_cols)
activations <- list(
  list(clog = p, id = 4L, sin = 2L),
  list(exp = 6L, id = 4L, square = 2L)
)
sizes <- c(p, 16L, 12L, 1L)
priors <- compute_symbolic_priors(sizes = sizes, layer_activations_list = activations)

model_factory <- function() {
  lbbnn_symbolic_net(
    problem_type = "regression",
    sizes = sizes,
    prior = priors,
    std = rep(5.0, length(sizes) - 1L),
    inclusion_inits = matrix(c(-2.0, 2.0), nrow = 2, ncol = length(sizes) - 1L),
    activations = activations,
    input_skip = TRUE,
    use_concrete = FALSE,
    rho_init = -3.5,
    device = "cpu"
  )
}

# Run multi-start CRISP inference (Steps C -> R -> I -> S -> P)
fit <- fit_symbolic_lbbnn_multistart(
  model_factory = model_factory,
  epochs = 600L,
  lr = 0.02,
  train_dl = train_dl,
  n_restarts = 3L,
  seed = 1L,
  post_mode = "unified_laplace_prune",
  post_uq_method = "fullcov_vi",
  snap_rationals = TRUE,
  prior_sd_post = 5.0,
  var_mode = "jeffreys_profile",
  burnin_frac = 0.0,
  kl_warmup_frac = 0.30,
  lambda_lr_mult = 2.5
)

# Extract discovered closed-form expression
sym <- extract_symbolic_mpm(fit$model, var_names = x_cols, digits = 3, simplify = TRUE)
sym$equations

# Optionally swap the Step P conditional posterior backend on the same frozen graph
uq_mf <- post_train_conditional_posterior(
  fit$model,
  train_dl = train_dl,
  method = "meanfield_vi",
  prior_sd = 5.0
)
```

### 2. Standard Input-Skip LBBNN (Backward Compatible)

```r
library(LBBNN)

loaders <- get_dataloaders(
  raisin_dataset,
  train_proportion = 0.8,
  train_batch_size = 720,
  test_batch_size = 180
)

torch::torch_manual_seed(0)
model <- lbbnn_net(
  problem_type = "binary classification",
  sizes = c(7, 5, 5, 1),
  prior = c(0.5, 0.5, 0.5),
  inclusion_inits = matrix(rep(c(-10, 15), 3), nrow = 2, ncol = 3),
  input_skip = TRUE,
  std = c(1, 1, 1),
  flow = FALSE,
  device = "cpu"
)

train_lbbnn(epochs = 800, LBBNN = model, lr = 0.01, train_dl = loaders$train_loader, device = "cpu")
validate_lbbnn(LBBNN = model, num_samples = 100, test_dl = loaders$test_loader, device = "cpu")
summary(model)
plot(model, type = "global")
```

---

## Repository Structure

```text
.
├── DESCRIPTION, NAMESPACE, NEWS.md      # R package metadata and exports
├── R/                                   # Package source (18 files)
│   ├── LBBNN_Model.R                    # lbbnn_net & lbbnn_symbolic_net modules
│   ├── lbbnn_symbolic_linear.R          # Symbolic LBBNN layer (pure-LRT & Concrete modes)
│   ├── activations_symbolic.R           # Domain-safe symbolic primitives & clog/exp pathways
│   ├── priors_complexity.R              # Complexity-penalized inclusion priors
│   ├── train_symbolic_lbbnn.R           # CRISP pipeline (Steps C-R-I-S-P) & post-training dispatchers
│   ├── symbolic_extract.R               # Active-path MPM & closed-form LaTeX/text extraction
│   ├── Layers.R, FLOW.R, RNVP.R         # Standard LBBNN & normalizing-flow layers
│   ├── Train_validate.R, dataloader.R   # Standard LBBNN training/validation & dataloaders
│   ├── local_explanations.R             # Intrinsic local gradient explanations
│   ├── plotting_graphs.R                # Global/local explanation plots
│   ├── custom_activation_functions.R    # Custom activation helpers
│   ├── overwrite_functions.R            # S3 methods (print, summary, plot, predict, coef, residuals)
│   ├── utils_torch.R                    # Torch device and helper utilities
│   ├── data.R                           # Documentation for all 12 bundled datasets
│   └── LBBNN-package.R                  # Package-level documentation
├── data/                                # 12 bundled benchmark datasets (.rda)
├── data-raw/                            # Scripts used to construct bundled .rda datasets
├── inst/lean/
│   └── crisp_theory_proofs.lean         # Machine-checked Lean 4 formal proofs
├── man/                                 # Generated roxygen2 documentation
├── tests/testthat/                      # Unit tests (standard & symbolic LBBNN + MPM nesting)
├── tests_current/                       # 21 reproducible experiment, GLMM, table & figure scripts
├── vignettes/                           # Package tutorial vignette
├── results_fullcov_vi_final_100seeds/   # Primary 4x100-seed CRISP results, ablation & GLMM tables
├── results_baselines/                   # 8-baseline comparator summaries and GLMM tables
├── results_stage2b_uq_100seeds/         # 2,000-run 5-backend Step P posterior comparison CSVs
└── results_uci/                         # 720-run 8-dataset x 10-fold UCI suite summaries
```

### Bundled Datasets (`data/`)

| Dataset Object | File | Task | Rows | Columns | Description |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `kepler_synthetic` | `kepler_synthetic.rda` | Regression | 600 | 13 | Synthetic Kepler's Third Law ($a = M_*^{1/3}T^{2/3} + \varepsilon$, seed 1) |
| `exoplanet` | `exoplanet.rda` | Regression | 939 | 10 | Open Exoplanet Catalogue observational orbital data |
| `friedman1_synthetic` | `friedman1_synthetic.rda` | Regression | 800 | 13 | Friedman #1 nonlinear regression (seed 1) |
| `sindy3d_synthetic` | `sindy3d_synthetic.rda` | 3-output ODE | 750 | 13 | 3D Rössler–Lorenz SINDy dynamical system (seed 1) |
| `abalone_dataset` | `abalone_dataset.rda` | Regression | 4,177 | 10 | UCI Abalone shell rings prediction |
| `concrete_dataset` | `concrete_dataset.rda` | Regression | 1,030 | 9 | UCI Concrete compressive strength |
| `airfoil_dataset` | `airfoil_dataset.rda` | Regression | 1,503 | 6 | NASA/UCI Airfoil self-noise |
| `energy_dataset` | `energy_dataset.rda` | Regression | 768 | 9 | UCI Energy efficiency (heating load) |
| `breast_cancer_dataset` | `breast_cancer_dataset.rda` | Binary class. | 569 | 31 | UCI Wisconsin Diagnostic Breast Cancer |
| `pima_diabetes_dataset` | `pima_diabetes_dataset.rda` | Binary class. | 768 | 9 | Pima Indians Diabetes (OpenML 37 / UCI) |
| `raisin_dataset` | `Raisin_Dataset.rda` | Binary class. | 900 | 8 | UCI Turkish Raisin grain varieties |
| `gallstone_dataset` | `Gallstone_Dataset.rda` | Binary class. | 319 | 38 | UCI Gallstone clinical/bioimpedance classification |

---

## Reproducing Experiments & Formal Proofs

All commands below are run from the repository root. See [`tests_current/README.md`](tests_current/README.md) for script-by-script details.

### Unit Tests

```r
devtools::test()
```

### Primary 4×100-Seed Symbolic Benchmarks & Baselines

```bash
Rscript tests_current/run_fullcov_vi_final_100seeds.R
Rscript tests_current/run_baselines_cli.R
Rscript tests_current/summarize_option_a_final_100seeds.R
Rscript tests_current/build_continuous_paper_tables.R
```

### Matched 10-Seed CRISP (Steps C–S) Ablation

```bash
Rscript tests_current/run_option_a_matched_ablation_10seeds.R
```

### Five-Backend Step P Posterior Comparison (2,000 Paired Runs)

```bash
Rscript tests_current/cache_stage2a_models_100seeds.R
Rscript tests_current/run_stage2b_all_backends_100seeds.R
Rscript tests_current/analyze_stage2b_glmm.R
```

### Eight-Dataset × 10-Fold UCI Suite (720 Runs)

```bash
Rscript tests_current/run_uci_suite.R
Rscript tests_current/analyze_uci_glmm.R
```

*(Native symbolic regression wrappers `tests_current/run_native_sr.py`, `tests_current/run_native_pyoperon.py`, and `tests_current/run_uci_native_sr.py` can be invoked when Python `PySR` / `pyoperon` environments are configured.)*

### Verify Lean 4 Formal Proofs

With Lean 4 and Mathlib installed:

```bash
lean inst/lean/crisp_theory_proofs.lean
```

All 12 theorem/lemma declarations compile with zero `sorry` placeholders and depend only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

---

## Key Result Reports

- Primary 4×100-seed CRISP benchmark report: [`results_fullcov_vi_final_100seeds/FINAL_REPORT.md`](results_fullcov_vi_final_100seeds/FINAL_REPORT.md)
- Five-backend Step P posterior comparison: [`results_stage2b_uq_100seeds/STAGE2B_WINNER_REPORT.md`](results_stage2b_uq_100seeds/STAGE2B_WINNER_REPORT.md)
- Eight-dataset UCI benchmark report: [`results_uci/UCI_BENCHMARK_REPORT.md`](results_uci/UCI_BENCHMARK_REPORT.md)

---

## References

- Hubin, A., & Storvik, G. (2024). Variational inference for Bayesian neural networks with spike-and-slab priors. *Mathematics*, 12(6), 788. https://doi.org/10.3390/math12060788
- Skaaret-Lund, L., Hubin, A., & Høyheim, E. (2024). Latent Binary Bayesian Neural Networks using the local reparametrization trick. https://openreview.net/pdf?id=d6kqUKzG3V
- Høyheim, E., Skaaret-Lund, L., & Hubin, A. (2025). Explainable Bayesian Deep Learning through Input-skip Latent Binary Bayesian Neural Networks. https://doi.org/10.48550/arXiv.2503.10496
