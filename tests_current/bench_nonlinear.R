# =============================================================================
# Benchmark C: Friedman #1 Nonlinear Symbolic Benchmark
# Y = 10 * sin(pi * X1 * X2) + 20 * (X3 - 0.5)^2 + 10 * X4 + 5 * X5 + eps
# =============================================================================

generate_friedman1_data <- function(n = 500, n_test = 300, p = 10, sigma = 1.0, seed = 1) {
  set.seed(seed)
  n_tot <- n + n_test
  X_all <- matrix(runif(n_tot * p, min = 0.05, max = 1.0), nrow = n_tot, ncol = p)
  colnames(X_all) <- paste0("x", seq_len(p))

  y_clean <- 10.0 * sin(pi * X_all[, 1] * X_all[, 2]) +
    20.0 * (X_all[, 3] - 0.5)^2 +
    10.0 * X_all[, 4] +
    5.0 * X_all[, 5]
  y_all <- y_clean + rnorm(n_tot, mean = 0.0, sd = sigma)

  idx_train <- seq_len(n)
  idx_test <- seq.int(n + 1L, n_tot)
  list(
    x_train = X_all[idx_train, , drop = FALSE],
    y_train = y_all[idx_train],
    x_test = X_all[idx_test, , drop = FALSE],
    y_test = y_all[idx_test],
    true_vars = paste0("x", 1:5)
  )
}

run_single_nonlinear_seed <- function(seed = 1,
                                      n = 500,
                                      n_test = 300,
                                      p = 10,
                                      sigma = 1.0,
                                      epochs = 400L,
                                      debias_epochs = 150L,
                                      lr = 0.02,
                                      n_restarts = 5L,
                                      arch = c("2layer", "2layer_pruned", "3layer"),
                                      device = get_compute_device(),
                                      verbose = FALSE) {
  arch <- match.arg(arch)

  dat <- generate_friedman1_data(n = n, n_test = n_test, p = p, sigma = sigma, seed = seed)
  x_tr <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = device)
  y_tr <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = device)
  x_te <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = device)

  train_ds <- torch::tensor_dataset(x_tr, y_tr)
  train_dl <- torch::dataloader(train_ds, batch_size = 128L, shuffle = TRUE)

  if (arch == "3layer") {
    sizes <- c(p, 12L, 8L, 8L, 1L)
    layer_acts <- list(
      list(clog = p, id = 2L),
      list(exp = 4L, square = 2L, id = 2L),
      list(sin = 3L, square = 2L, id = 3L)
    )
    priors <- compute_symbolic_priors(
      sizes = sizes, layer_activations_list = layer_acts,
      base_prior = 0.25, depth_decay = 0.3, complexity_weight = 0.25, input_skip = TRUE
    )
    stds <- c(1.0, 1.0, 2.5, 5.0)
    inclusion_inits <- matrix(rep(c(-0.5, 1.5), 4), nrow = 2, ncol = 4)
    do_prune_bic <- TRUE
    do_prune_readout <- TRUE
  } else {
    sizes <- c(p, p + 6L, 12L, 1L)
    layer_acts <- list(
      list(clog = p, id = 4L, sin = 2L),
      list(exp = 4L, sin = 4L, square = 2L, id = 2L)
    )
    priors <- compute_symbolic_priors(
      sizes = sizes, layer_activations_list = layer_acts,
      base_prior = 0.3, depth_decay = 0.3, complexity_weight = 0.25, input_skip = TRUE
    )
    stds <- c(1.0, 2.5, 5.0)
    inclusion_inits <- matrix(rep(c(0.0, 2.0), 3), nrow = 2, ncol = 3)
    do_prune_bic <- (arch == "2layer_pruned")
    do_prune_readout <- (arch == "2layer_pruned")
  }

  model_factory <- function() {
    lbbnn_symbolic_net(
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
    kl_warmup_frac = 0.40,
    burnin_frac = 0.50,
    tau_start = 0.40,
    tau_end = 0.04,
    debias_epochs = debias_epochs,
    snap_rationals = TRUE,
    prune_bic = do_prune_bic,
    prune_readout = do_prune_readout,
    var_mode = "jeffreys_profile",
    post_mode = "laplace_nig_subspace",
    verbose = verbose
  )
  model <- ms$model

  sym <- extract_symbolic_mpm(model, digits = 3, simplify = TRUE)
  torch::with_no_grad({
    pred_test <- as.numeric(model(x_te, MPM = TRUE)$squeeze()$cpu())
  })
  test_rmse <- sqrt(mean((pred_test - dat$y_test)^2))
  test_r2 <- 1.0 - sum((dat$y_test - pred_test)^2) / sum((dat$y_test - mean(dat$y_test))^2)

  # Check variable inclusion across active paths
  f_str <- sym$formula_str
  inc_vars <- vapply(paste0("x", seq_len(p)), function(v) {
    grepl(paste0("\\b", v, "\\b"), f_str)
  }, logical(1))
  tpr <- mean(inc_vars[1:5])
  fpr <- mean(inc_vars[6:p])
  y_clean_te <- 10.0 * sin(pi * dat$x_test[, 1] * dat$x_test[, 2]) +
    20.0 * (dat$x_test[, 3] - 0.5)^2 + 10.0 * dat$x_test[, 4] + 5.0 * dat$x_test[, 5]
  r2_clean <- 1.0 - sum((y_clean_te - pred_test)^2) / sum((y_clean_te - mean(y_clean_te))^2)
  n_terms <- length(setdiff(names(sym$basis_terms), "(Intercept)"))
  exact_eq <- as.integer(
    tpr == 1.0 && fpr == 0.0 && is.finite(r2_clean) && r2_clean > 0.995 && n_terms <= 6L &&
      grepl("sin\\(-?(pi|3\\.14[0-9]*) \\* x1 \\* x2", f_str)
  )

  data.frame(
    seed = seed,
    benchmark = paste0("friedman1_", arch),
    tpr = tpr,
    fpr = fpr,
    exact_var_recovery = as.integer(tpr == 1.0 && fpr == 0.0),
    exact_eq_recovery = exact_eq,
    n_terms = n_terms,
    test_rmse = test_rmse,
    test_r2 = test_r2,
    active_density = model$density_active_path(),
    active_edges = nrow(sym$active_paths_df),
    best_restart = ms$best_restart,
    formula = sym$formula_str,
    stringsAsFactors = FALSE
  )
}

if (sys.nframe() == 0L) {
  pkgload::load_all(".", quiet = TRUE)
  message("Running 3-seed smoke test for Benchmark C (Friedman #1)...")
  res <- do.call(rbind, lapply(1:3, function(s) run_single_nonlinear_seed(seed = s, epochs = 200)))
  print(res[, c("seed", "tpr", "fpr", "test_rmse", "active_density", "active_edges")])
}

