# =============================================================================
# Benchmark A: Bayesian Logic Regression (Hubin et al., 2020, Bayesian Analysis)
# =============================================================================

generate_logic_data <- function(n = 1000, n_test = 500, p = 20, sigma = 0.5, seed = 1) {
  set.seed(seed)
  n_tot <- n + n_test
  X_all <- matrix(rbinom(n_tot * p, size = 1, prob = 0.5), nrow = n_tot, ncol = p)
  colnames(X_all) <- paste0("x", seq_len(p))

  # True data-generating mechanism:
  # Y = 1.0 + 1.5*(X1 & X2) + 3.0*(X4 & !X5) + 2.0*(X7 & X8 & X11) + eps
  c1 <- X_all[, 1] * X_all[, 2]
  c2 <- X_all[, 4] * (1 - X_all[, 5])
  c3 <- X_all[, 7] * X_all[, 8] * X_all[, 11]
  y_true <- 1.0 + 1.5 * c1 + 3.0 * c2 + 2.0 * c3
  y_all <- y_true + rnorm(n_tot, mean = 0.0, sd = sigma)

  idx_train <- seq_len(n)
  idx_test <- seq.int(n + 1L, n_tot)

  list(
    x_train = X_all[idx_train, , drop = FALSE],
    y_train = y_all[idx_train],
    x_test = X_all[idx_test, , drop = FALSE],
    y_test = y_all[idx_test],
    true_clauses = c("(x1 & x2)", "(x4 & !x5)", "(x7 & x8 & x11)")
  )
}

run_single_logic_seed <- function(seed = 1,
                                  n = 1000,
                                  n_test = 500,
                                  p = 20,
                                  sigma = 0.5,
                                  epochs = 350L,
                                  debias_epochs = 100L,
                                  lr = 0.025,
                                  n_restarts = 3L,
                                  device = get_compute_device(),
                                  verbose = FALSE) {
  dat <- generate_logic_data(n = n, n_test = n_test, p = p, sigma = sigma, seed = seed)
  x_tr <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = device)
  y_tr <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = device)
  x_te <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = device)

  train_ds <- torch::tensor_dataset(x_tr, y_tr)
  train_dl <- torch::dataloader(train_ds, batch_size = min(256L, n), shuffle = TRUE)

  sizes <- c(p, 12L, 1L)
  layer_acts <- list(list(logic_and = 10L, id = 2L))
  priors <- compute_symbolic_priors(
    sizes = sizes,
    layer_activations_list = layer_acts,
    base_prior = 0.15,
    depth_decay = 0.4,
    complexity_weight = 0.3,
    input_skip = TRUE
  )
  stds <- c(1.0, 1.0)
  inclusion_inits <- matrix(rep(c(-1.0, 1.0), 2), nrow = 2, ncol = 2)

  model_factory <- function() {
    lbbnn_net(
      problem_type = "regression",
      sizes = sizes,
      prior = priors,
      std = stds,
      inclusion_inits = inclusion_inits,
      input_skip = TRUE,
      flow = FALSE,
      device = device,
      activations = layer_acts
    )
  }

  ms <- fit_symbolic_lbbnn_multistart(
    model_factory = model_factory,
    epochs = epochs,
    lr = lr,
    train_dl = train_dl,
    device = device,
    n_restarts = n_restarts,
    seed = seed,
    tau_start = 0.40,
    tau_end = 0.04,
    debias_epochs = debias_epochs,
    snap_rationals = FALSE,
    prune_bic = TRUE,
    prune_readout = TRUE,
    var_mode = "jeffreys_profile",
    post_mode = "laplace_nig_subspace",
    verbose = verbose
  )
  model <- ms$model

  sym <- extract_symbolic_mpm(model, digits = 3, simplify = TRUE)
  discovered_terms <- setdiff(names(sym$basis_terms), "(Intercept)")

  tp <- sum(dat$true_clauses %in% discovered_terms)
  fp <- sum(!discovered_terms %in% dat$true_clauses)
  tpr <- tp / length(dat$true_clauses)
  fpr <- fp / (12 + p - length(dat$true_clauses))
  exact_match <- as.integer(tp == length(dat$true_clauses) && fp == 0L)

  torch::with_no_grad({
    pred_test <- as.numeric(model(x_te, MPM = TRUE)$squeeze()$cpu())
  })
  test_rmse <- sqrt(mean((pred_test - dat$y_test)^2))
  test_r2 <- 1.0 - sum((dat$y_test - pred_test)^2) / sum((dat$y_test - mean(dat$y_test))^2)

  data.frame(
    seed = seed,
    benchmark = "logic",
    tpr = tpr,
    fpr = fpr,
    exact_match = exact_match,
    n_terms = length(discovered_terms),
    test_rmse = test_rmse,
    test_r2 = test_r2,
    active_density = model$density_active_path(),
    active_edges = nrow(sym$active_paths_df),
    best_restart = ms$best_restart,
    formula = sym$formula_str,
    latex = sym$latex,
    stringsAsFactors = FALSE
  )
}

if (sys.nframe() == 0L) {
  pkgload::load_all(".", quiet = TRUE)
  message("Running 3-seed smoke test for Benchmark A (Bayesian Logic Regression)...")
  res <- do.call(rbind, lapply(1:3, function(s) run_single_logic_seed(seed = s, epochs = 250, verbose = FALSE)))
  print(res[, c("seed", "tpr", "fpr", "exact_match", "test_rmse", "active_density", "formula")])
}

