# =============================================================================
# Benchmark B: Kepler's Third Law / Exoplanet Discovery (Hubin et al., 2021, JAIR)
# =============================================================================

generate_kepler_data <- function(n = 400, n_test = 200, p = 10, sigma = 0.005, seed = 1) {
  set.seed(seed)
  n_tot <- n + n_test
  # Positive astrophysical variables in [0.5, 2.5]:
  # x1 = M_star (solar masses), x2 = T (orbital period in years), x3..xp = distractors
  X_all <- matrix(runif(n_tot * p, min = 0.5, max = 2.5), nrow = n_tot, ncol = p)
  var_names <- if (p == 2L) {
    c("x1", "x2")
  } else {
    c("M_star", "T", paste0("x", 3:p))
  }
  colnames(X_all) <- var_names

  # Kepler's Third Law: a = M_star^(1/3) * T^(2/3) + eps
  y_clean <- (X_all[, 1]^(1 / 3)) * (X_all[, 2]^(2 / 3))
  y_all <- y_clean + rnorm(n_tot, mean = 0.0, sd = sigma)

  idx_train <- seq_len(n)
  idx_test <- seq.int(n + 1L, n_tot)
  list(
    x_train = X_all[idx_train, , drop = FALSE],
    y_train = y_all[idx_train],
    x_test = X_all[idx_test, , drop = FALSE],
    y_test = y_all[idx_test],
    var_names = var_names
  )
}

load_exoplanet_benchmark <- function(seed = 1, test_frac = 0.25) {
  set.seed(seed)
  env <- new.env(parent = emptyenv())
  rda_path <- system.file("data", "exoplanet.rda", package = "LBBNN")
  if (!nzchar(rda_path) || !file.exists(rda_path)) {
    rda_path <- file.path("data", "exoplanet.rda")
  }
  load(rda_path, envir = env)
  df <- env$exoplanet

  # Clean positive physical domain for log transformation and convert orbital period from days to years
  df_clean <- data.frame(
    M_star = pmax(as.numeric(df$hoststar_mass), 1e-3),
    T = pmax(as.numeric(df$period) / 365.25, 1e-4),
    mass = pmax(as.numeric(df$mass), 1e-4),
    radius = pmax(as.numeric(df$radius), 1e-4),
    ecc = pmax(as.numeric(df$eccentricity) + 0.01, 1e-3),
    R_star = pmax(as.numeric(df$hoststar_radius), 1e-3),
    Z_metal = exp(as.numeric(df$hoststar_metallicity)),
    T_eff = pmax(as.numeric(df$hoststar_temperature) / 5778.0, 0.1)
  )
  y_all <- as.numeric(df$semimajoraxis)
  valid <- complete.cases(df_clean) & is.finite(y_all) & (y_all > 0)
  X_all <- as.matrix(df_clean[valid, , drop = FALSE])
  y_all <- y_all[valid]

  n_tot <- nrow(X_all)
  n_test <- max(10L, as.integer(round(test_frac * n_tot)))
  idx_test <- sample.int(n_tot, size = n_test)
  idx_train <- setdiff(seq_len(n_tot), idx_test)

  list(
    x_train = X_all[idx_train, , drop = FALSE],
    y_train = y_all[idx_train],
    x_test = X_all[idx_test, , drop = FALSE],
    y_test = y_all[idx_test],
    var_names = colnames(X_all)
  )
}

run_single_kepler_seed <- function(seed = 1,
                                   mode = c("synthetic", "real"),
                                   n = 400,
                                   p = 10,
                                   sigma = 0.005,
                                   epochs = 450L,
                                   debias_epochs = 200L,
                                   lr = 0.02,
                                   n_restarts = 5L,
                                   batch_size = 128L,
                                   kl_warmup_frac = 0.40,
                                   burnin_frac = 0.50,
                                   device = get_compute_device(),
                                   run_relu_baseline = TRUE,
                                   verbose = FALSE) {
  mode <- match.arg(mode)

  dat <- if (mode == "synthetic") {
    generate_kepler_data(n = n, n_test = 200, p = p, sigma = sigma, seed = seed)
  } else {
    load_exoplanet_benchmark(seed = seed)
  }
  p_eff <- ncol(dat$x_train)
  n_eff <- nrow(dat$x_train)

  x_tr <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = device)
  y_tr <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = device)
  x_te <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = device)

  train_ds <- torch::tensor_dataset(x_tr, y_tr)
  train_dl <- torch::dataloader(train_ds, batch_size = min(as.integer(batch_size), n_eff), shuffle = TRUE)

  # 2-hidden-layer Input-Skip Symbolic LBBNN:
  # Layer 1: list(clog = p_eff, id = 4, sin = 2)
  # Layer 2: list(exp = 6, id = 4, square = 2)
  sizes <- c(p_eff, p_eff + 6L, 12L, 1L)
  layer_acts <- list(
    list(clog = p_eff, id = 4L, sin = 2L),
    list(exp = 6L, id = 4L, square = 2L)
  )
  priors <- compute_symbolic_priors(
    sizes = sizes,
    layer_activations_list = layer_acts,
    base_prior = 0.25,
    depth_decay = 0.4,
    complexity_weight = 0.3,
    input_skip = TRUE
  )
  stds <- c(1.0, 1.0, 1.0)
  inclusion_inits <- matrix(rep(c(-0.5, 1.5), 3), nrow = 2, ncol = 3)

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
    kl_warmup_frac = kl_warmup_frac,
    burnin_frac = burnin_frac,
    tau_start = 0.40,
    tau_end = 0.04,
    debias_epochs = debias_epochs,
    snap_rationals = TRUE,
    prune_bic = TRUE,
    prune_readout = TRUE,
    var_mode = "jeffreys_profile",
    post_mode = "laplace_nig_subspace",
    verbose = verbose
  )
  model <- ms$model

  sym <- extract_symbolic_mpm(model, var_names = dat$var_names, digits = 3, simplify = TRUE)

  # Evaluate structural recovery of {M_star, T} (columns 1 and 2) strictly from active MPM paths
  l1 <- model$layers$children[[1]]
  l2 <- model$layers$children[[2]]
  l1_act <- as.matrix(l1$alpha_active_path$cpu()) > 0.5
  l2_act <- as.matrix(l2$alpha_active_path$cpu()) > 0.5
  out_act <- as.matrix(model$out_layer$alpha_active_path$cpu()) > 0.5
  d1 <- nrow(l1_act); d2 <- nrow(l2_act)
  reach1 <- l1_act[, seq_len(p_eff), drop = FALSE]
  reach2 <- ((l2_act[, seq_len(d1), drop = FALSE] %*% reach1) +
             l2_act[, (d1 + 1L):(d1 + p_eff), drop = FALSE]) > 0
  v_sym <- which(as.numeric((out_act[1, seq_len(d2), drop = FALSE] %*% reach2) +
                            out_act[1, (d2 + 1L):(d2 + p_eff), drop = FALSE]) > 0)

  clog_rows <- which(l1$act_vec == "clog")
  exp_rows <- which(l2$act_vec == "exp")
  c1 <- clog_rows[1]; c2 <- clog_rows[2]
  other_clog_cols <- setdiff(clog_rows, c(c1, c2))
  active_exp_rows <- intersect(exp_rows, which(out_act[1, seq_len(d2)] > 0.5))
  exact_exp_hits <- active_exp_rows[vapply(active_exp_rows, function(r) {
    l2_act[r, c1] && l2_act[r, c2] && sum(l2_act[r, -c(c1, c2)]) == 0L
  }, logical(1))]
  co_included <- identical(v_sym, c(1L, 2L)) && length(exact_exp_hits) >= 1L

  out_w_abs <- abs(as.numeric(as.matrix(model$out_layer$weight_mean$detach()$cpu())[1, seq_len(d2)]))
  r_active <- if (length(active_exp_rows) > 0L) {
    active_exp_rows[which.max(out_w_abs[active_exp_rows])]
  } else {
    raw_a2 <- model$raw_state$layers[[2]]$alpha
    exp_rows[which.max(raw_a2[exp_rows, c1] + raw_a2[exp_rows, c2])]
  }

  w_raw_1 <- model$raw_state$layers[[2]]$weight_mean[r_active, c1]
  w_raw_2 <- model$raw_state$layers[[2]]$weight_mean[r_active, c2]
  w_deb_1 <- model$debiased_state$layers[[2]]$weight_mean[r_active, c1]
  w_deb_2 <- model$debiased_state$layers[[2]]$weight_mean[r_active, c2]
  w_snap_mat <- as.matrix(l2$weight_mean$detach()$cpu())
  w_snap_1 <- if (l2_act[r_active, c1]) w_snap_mat[r_active, c1] else 0.0
  w_snap_2 <- if (l2_act[r_active, c2]) w_snap_mat[r_active, c2] else 0.0

  err_raw <- abs(w_raw_1 - 1 / 3) + abs(w_raw_2 - 2 / 3)
  err_debiased <- abs(w_deb_1 - 1 / 3) + abs(w_deb_2 - 2 / 3)
  err_snapped <- if (length(active_exp_rows) > 0L) {
    w_snap_other <- if (length(other_clog_cols) > 0L) {
      ifelse(l2_act[r_active, other_clog_cols], w_snap_mat[r_active, other_clog_cols], 0.0)
    } else {
      numeric(0)
    }
    abs(w_snap_1 - 1 / 3) + abs(w_snap_2 - 2 / 3) + sum(abs(w_snap_other))
  } else {
    1.0
  }

  torch::with_no_grad({
    pred_sym <- as.numeric(model(x_te, MPM = TRUE)$squeeze()$cpu())
  })
  rmse_sym <- sqrt(mean((pred_sym - dat$y_test)^2))
  r2_sym <- 1.0 - sum((dat$y_test - pred_sym)^2) / sum((dat$y_test - mean(dat$y_test))^2)
  edges_sym <- nrow(sym$active_paths_df)
  n_terms_sym <- length(setdiff(names(sym$basis_terms), "(Intercept)"))

  # Extract Bayesian Laplace readout posterior for c_G on active clog -> exp monomial
  c_g_hat <- NA_real_; c_g_se <- NA_real_; c_g_ci_low <- NA_real_; c_g_ci_high <- NA_real_
  g_si_hat <- NA_real_; cg_cov_1 <- NA_integer_
  if (!is.null(model$readout_posterior) && !is.null(model$readout_posterior$summary_df)) {
    sdf <- model$readout_posterior$summary_df
    idx_cg <- which(sdf$term != "(Intercept)")
    if (length(idx_cg) > 0L) {
      row_cg <- sdf[idx_cg[which.max(abs(sdf$estimate[idx_cg]))], ]
      c_g_hat <- row_cg$estimate
      c_g_se <- row_cg$se
      c_g_ci_low <- row_cg$ci_low
      c_g_ci_high <- row_cg$ci_high
      g_si_hat <- 6.67430e-11 * (c_g_hat^3)
      cg_cov_1 <- as.integer(c_g_ci_low <= 1.0 && 1.0 <= c_g_ci_high)
    }
  }

  # Standard ReLU Input-Skip LBBNN comparison with genuine active-path variable reachability
  rmse_relu <- NA_real_
  r2_relu <- NA_real_
  var_tpr_relu <- NA_real_
  var_fpr_relu <- NA_real_
  struct_rec_relu <- NA_integer_
  edges_relu <- NA_integer_
  if (isTRUE(run_relu_baseline)) {
    set.seed(seed)
    torch::torch_manual_seed(seed)
    relu_model <- lbbnn_net(
      problem_type = "regression",
      sizes = sizes,
      prior = c(0.25, 0.25, 0.25),
      std = stds,
      inclusion_inits = inclusion_inits,
      input_skip = TRUE,
      flow = FALSE,
      device = device,
      activations = NULL
    )
    suppressMessages(
      train_lbbnn(epochs = min(epochs, 250L), LBBNN = relu_model, lr = 0.01, train_dl = train_dl, device = device)
    )
    relu_model$compute_paths_input_skip()
    torch::with_no_grad({
      pred_relu <- as.numeric(relu_model(x_te, MPM = TRUE)$squeeze()$cpu())
    })
    rmse_relu <- sqrt(mean((pred_relu - dat$y_test)^2))
    r2_relu <- 1.0 - sum((dat$y_test - pred_relu)^2) / sum((dat$y_test - mean(dat$y_test))^2)
    a1_r <- as.matrix(relu_model$layers$children[[1]]$alpha_active_path$cpu()) > 0.5
    a2_r <- as.matrix(relu_model$layers$children[[2]]$alpha_active_path$cpu()) > 0.5
    ao_r <- as.matrix(relu_model$out_layer$alpha_active_path$cpu()) > 0.5
    reach1_r <- a1_r[, seq_len(p_eff), drop = FALSE]
    reach2_r <- ((a2_r[, seq_len(d1), drop = FALSE] %*% reach1_r) +
                 a2_r[, (d1 + 1L):(d1 + p_eff), drop = FALSE]) > 0
    v_relu <- which(as.numeric((ao_r[1, seq_len(d2), drop = FALSE] %*% reach2_r) +
                               ao_r[1, (d2 + 1L):(d2 + p_eff), drop = FALSE]) > 0)
    var_tpr_relu <- mean(c(1L, 2L) %in% v_relu)
    var_fpr_relu <- mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_relu)
    struct_rec_relu <- as.integer(identical(v_relu, c(1L, 2L)))
    edges_relu <- as.integer(sum(a1_r) + sum(a2_r) + sum(ao_r))
  }

  data.frame(
    seed = seed,
    benchmark = paste0("kepler_", mode),
    structural_recovery = as.integer(co_included),
    exp_err_raw = err_raw,
    exp_err_debiased = err_debiased,
    exp_err_snapped = err_snapped,
    var_tpr_symbolic = mean(c(1L, 2L) %in% v_sym),
    var_fpr_symbolic = mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_sym),
    n_terms_symbolic = n_terms_sym,
    test_rmse_symbolic = rmse_sym,
    test_r2_symbolic = r2_sym,
    c_g_hat = c_g_hat,
    c_g_se = c_g_se,
    c_g_ci_low = c_g_ci_low,
    c_g_ci_high = c_g_ci_high,
    g_si_hat = g_si_hat,
    cg_cov_1 = cg_cov_1,
    structural_recovery_relu = struct_rec_relu,
    var_tpr_relu = var_tpr_relu,
    var_fpr_relu = var_fpr_relu,
    test_rmse_relu = rmse_relu,
    test_r2_relu = r2_relu,
    active_edges_symbolic = edges_sym,
    active_edges_relu = edges_relu,
    best_restart = ms$best_restart,
    formula = sym$formula_str,
    latex = sym$latex,
    stringsAsFactors = FALSE
  )
}

if (sys.nframe() == 0L) {
  pkgload::load_all(".", quiet = TRUE)
  message("Running 3-seed smoke test for Benchmark B (Synthetic Kepler + Real Exoplanet)...")
  res_syn <- do.call(rbind, lapply(1:3, function(s) {
    run_single_kepler_seed(seed = s, mode = "synthetic", epochs = 250, verbose = FALSE)
  }))
  print(res_syn[, c("seed", "structural_recovery", "exp_err_raw", "exp_err_debiased",
                    "exp_err_snapped", "test_rmse_symbolic", "test_rmse_relu", "formula")])
}

