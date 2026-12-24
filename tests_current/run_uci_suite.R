#!/usr/bin/env Rscript
# =============================================================================
# tests_current/run_uci_suite.R
# Unified 9-Method UCI Benchmark Suite (4 Regression + 4 Binary Classification,
# matched 10-fold CV, wave-isolated PSOCK clusters, per-fold CSV checkpointing).
#
# Usage:
#   Rscript tests_current/run_uci_suite.R [--datasets=all] [--folds=1:10] [--workers=5]
#                                        [--methods=all] [--out_dir=results_uci]
# =============================================================================

suppressPackageStartupMessages({
  library(parallel)
  library(pkgload)
  library(torch)
  library(FBMS)
  library(glmnet)
  library(earth)
  library(mgcv)
  library(ranger)
  library(pROC)
  library(jsonlite)
  library(readxl)
})

source("tests_current/uci_benchmark_helpers.R")

ALL_UCI_METHODS <- c(
  "Symbolic-LBBNN",
  "FBMS-BGNLM",
  "SR-PySR",
  "SR-Operon",
  "MARS",
  "GAM",
  "Lasso",
  "RandomForest",
  "ReLU-LBBNN"
)

parse_cli_args <- function(args) {
  opts <- list(
    datasets = "all",
    folds = "1:10",
    workers = 8L,
    methods = "all",
    out_dir = "results_uci",
    force = FALSE,
    overwrite_methods = FALSE,
    cache_only = FALSE,
    merge_only = FALSE
  )
  for (a in args) {
    if (grepl("^--datasets=", a)) opts$datasets <- sub("^--datasets=", "", a)
    if (grepl("^--folds=", a)) opts$folds <- sub("^--folds=", "", a)
    if (grepl("^--workers=", a)) opts$workers <- as.integer(sub("^--workers=", "", a))
    if (grepl("^--methods=", a)) opts$methods <- sub("^--methods=", "", a)
    if (grepl("^--out_dir=", a)) opts$out_dir <- sub("^--out_dir=", "", a)
    if (a == "--force") opts$force <- TRUE
    if (a == "--overwrite_methods") opts$overwrite_methods <- TRUE
    if (a == "--cache_only") opts$cache_only <- TRUE
    if (a == "--merge_only") opts$merge_only <- TRUE
  }
  opts$dataset_vec <- if (identical(opts$datasets, "all")) {
    UCI_ALL_DATASETS
  } else {
    trimws(strsplit(opts$datasets, ",")[[1]])
  }
  opts$fold_vec <- sort(unique(as.integer(eval(parse(text = opts$folds)))))
  opts$method_vec <- if (identical(opts$methods, "all")) {
    ALL_UCI_METHODS
  } else {
    trimws(strsplit(opts$methods, ",")[[1]])
  }
  opts
}

# Exact active-path covariate reachability across all hidden layers + input skips
compute_lbbnn_active_vars_and_edges <- function(model, p) {
  n_hid <- length(model$layers$children)
  n_edges <- 0L
  if (n_hid == 0L) {
    ao <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
    v_idx <- which(colSums(ao) > 0L)
    return(list(vars_idx = as.integer(v_idx), active_edges = as.integer(sum(ao)), active_terms = as.integer(sum(ao))))
  }
  reach <- as.matrix(model$layers$children[[1L]]$alpha_active_path$detach()$cpu()) > 0.5
  n_edges <- n_edges + as.integer(sum(reach))
  if (n_hid >= 2L) {
    for (li in 2L:n_hid) {
      al <- as.matrix(model$layers$children[[li]]$alpha_active_path$detach()$cpu()) > 0.5
      n_edges <- n_edges + as.integer(sum(al))
      d_prev <- nrow(reach)
      if (isTRUE(model$input_skip)) {
        reach <- ((al[, seq_len(d_prev), drop = FALSE] %*% reach) +
          al[, (d_prev + 1L):(d_prev + p), drop = FALSE]) > 0
      } else {
        reach <- (al %*% reach) > 0
      }
    }
  }
  ao <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  n_edges <- n_edges + as.integer(sum(ao))
  d_last <- nrow(reach)
  if (isTRUE(model$input_skip)) {
    v_idx <- which(as.numeric((ao[1L, seq_len(d_last), drop = FALSE] %*% reach) +
      ao[1L, (d_last + 1L):(d_last + p), drop = FALSE]) > 0)
  } else {
    v_idx <- which(as.numeric(ao[1L, seq_len(d_last), drop = FALSE] %*% reach) > 0)
  }
  list(vars_idx = sort(unique(as.integer(v_idx))), active_edges = n_edges, active_terms = as.integer(sum(ao)))
}

check_strict_mpm_nesting <- function(model) {
  if (is.null(model$raw_state)) {
    return(FALSE)
  }
  for (li in seq_along(model$layers$children)) {
    m_now <- as.matrix(model$layers$children[[li]]$alpha_active_path$detach()$cpu()) > 0.5
    m_raw <- model$raw_state$layers[[li]]$alpha_active_path > 0.5
    if (!all(m_now <= m_raw)) {
      return(FALSE)
    }
  }
  out_now <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  out_raw <- model$raw_state$out_layer$alpha_active_path > 0.5
  all(out_now <= out_raw)
}

empty_result_row <- function(fd, method) {
  data.frame(
    dataset = fd$dataset,
    task_type = fd$task_type,
    n_train = as.integer(fd$n_train),
    n_test = as.integer(fd$n_test),
    p = as.integer(fd$p),
    fold = as.integer(fd$fold),
    method = as.character(method),
    ok = FALSE,
    active_vars = NA_integer_,
    active_terms = NA_integer_,
    active_edges = NA_integer_,
    k_free = NA_integer_,
    nested_ok = NA,
    test_rmse = NA_real_,
    test_rel_rmse = NA_real_,
    test_mae = NA_real_,
    test_r2 = NA_real_,
    pi95_cov = NA_real_,
    pi95_width = NA_real_,
    test_acc = NA_real_,
    test_auroc = NA_real_,
    test_brier = NA_real_,
    test_logloss = NA_real_,
    test_nll = NA_real_,
    ece_10bin = NA_real_,
    runtime_sec = NA_real_,
    formula_str = "",
    error_msg = "",
    stringsAsFactors = FALSE
  )
}

eval_lbbnn_fullcov_predictive <- function(model, fd, n_draws = 1000L) {
  cp <- model$conditional_posterior
  pmap <- if (!is.null(cp$param_map)) cp$param_map else build_mpm_param_map(model)
  k_free <- as.integer(pmap$k_free)
  x_te_t <- torch::torch_tensor(fd$X_te, dtype = torch::torch_float32(), device = "cpu")
  draws <- cp$sample_fn(as.integer(n_draws))

  torch::with_no_grad({
    if (k_free == 0L) {
      f_det <- forward_symbolic_mpm_functional(model, x_te_t, NULL, pmap)$squeeze()$cpu()
      f_mat <- matrix(as.numeric(f_det), nrow = as.integer(n_draws), ncol = fd$n_test, byrow = TRUE)
    } else {
      # Chunk draws for memory efficiency on large test sets
      f_mat <- matrix(0.0, nrow = as.integer(n_draws), ncol = fd$n_test)
      chunk_sz <- 250L
      for (i0 in seq.int(1L, as.integer(n_draws), by = chunk_sz)) {
        i1 <- min(as.integer(n_draws), i0 + chunk_sz - 1L)
        th_c <- torch::torch_tensor(draws$theta[i0:i1, , drop = FALSE], dtype = torch::torch_float32(), device = "cpu")
        out_c <- forward_symbolic_mpm_functional(model, x_te_t, th_c, pmap)$squeeze(dim = 3L)$cpu()
        f_mat[i0:i1, ] <- as.matrix(out_c)
      }
    }
  })

  if (identical(fd$task_type, "binary classification")) {
    f_mat[!is.finite(f_mat)] <- 0.5
    f_mat <- pmin(pmax(f_mat, 1e-6), 1.0 - 1e-6)
    p_bar <- colMeans(f_mat)
    return(list(k_free = k_free, cls = calc_classification_metrics(fd$y_te_raw, p_bar)))
  }

  # Regression: unscale draws and predictive noise variance to raw physical units
  y_mu <- fd$y_mu
  y_sd <- fd$y_sd
  f_mat[!is.finite(f_mat)] <- 0.0
  mu_draw_raw <- y_mu + y_sd * f_mat
  sig_draw_raw <- y_sd * sqrt(pmax(as.numeric(draws$sigma2[, 1L]), 1e-16))
  y_pred_raw <- colMeans(mu_draw_raw)

  # Posterior predictive samples y* = mu^(s) + eps^(s)
  eps_mat <- matrix(stats::rnorm(as.integer(n_draws) * fd$n_test), nrow = as.integer(n_draws), ncol = fd$n_test)
  y_rep_raw <- mu_draw_raw + eps_mat * sig_draw_raw
  pi_lo_raw <- apply(y_rep_raw, 2L, stats::quantile, probs = 0.025, names = FALSE, na.rm = TRUE)
  pi_hi_raw <- apply(y_rep_raw, 2L, stats::quantile, probs = 0.975, names = FALSE, na.rm = TRUE)

  # Gaussian-mixture MC test NLL in raw physical units
  y_te_mat <- matrix(fd$y_te_raw, nrow = as.integer(n_draws), ncol = fd$n_test, byrow = TRUE)
  log_p_mat <- stats::dnorm(y_te_mat, mean = mu_draw_raw, sd = sig_draw_raw, log = TRUE)
  nll_per_obs <- vapply(seq_len(fd$n_test), function(j) {
    lp <- log_p_mat[, j]
    m_lp <- max(lp)
    -(m_lp + log(mean(exp(lp - m_lp))))
  }, numeric(1))
  test_nll_raw <- mean(nll_per_obs)

  list(
    k_free = k_free,
    reg = calc_regression_metrics(
      y_true_raw = fd$y_te_raw,
      y_pred_raw = y_pred_raw,
      y_sd_tr = y_sd,
      pi_lo_raw = pi_lo_raw,
      pi_hi_raw = pi_hi_raw,
      test_nll = test_nll_raw
    )
  )
}

run_symbolic_or_relu_lbbnn <- function(fd, method = c("Symbolic-LBBNN", "ReLU-LBBNN"), seed = 1L) {
  method <- match.arg(method)
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, method)
  is_sym <- identical(method, "Symbolic-LBBNN")
  p <- fd$p

  set.seed(as.integer(seed))
  torch::torch_manual_seed(as.integer(seed))
  torch::torch_set_num_threads(1L)

  ds_tr <- torch::tensor_dataset(
    torch::torch_tensor(fd$X_tr, dtype = torch::torch_float32(), device = "cpu"),
    torch::torch_tensor(as.numeric(fd$y_tr), dtype = torch::torch_float32(), device = "cpu")
  )
  bs <- min(256L, fd$n_train)
  dl_tr <- torch::dataloader(ds_tr, batch_size = bs, shuffle = TRUE)

  if (is_sym) {
    layer_acts <- list(
      list(clog = p, id = 4L, sin = 2L, sqrt = 2L),
      list(exp = 4L, square = 3L, id = 3L, inv = 2L)
    )
    sizes <- c(p, p + 8L, 12L, 1L)
    base_p <- min(0.25, 3.5 / max(1.0, as.numeric(p)))
    priors <- compute_symbolic_priors(
      sizes = sizes,
      layer_activations = layer_acts,
      base_prior = base_p,
      depth_decay = 0.40,
      complexity_weight = 0.30,
      input_skip = TRUE
    )
  } else {
    layer_acts <- NULL
    sizes <- c(p, min(24L, p + 8L), 12L, 1L)
    base_p <- min(0.25, 3.5 / max(1.0, as.numeric(p)))
    priors <- rep(base_p, length(sizes) - 1L)
  }

  n_l <- length(sizes) - 1L
  inits <- matrix(rep(c(-0.5, 1.5), n_l), nrow = 2L, ncol = n_l)
  model_factory <- if (is_sym) {
    function() {
      lbbnn_symbolic_net(
        problem_type = fd$task_type,
        sizes = sizes,
        prior = priors,
        std = rep(5.0, n_l),
        inclusion_inits = inits,
        activations = layer_acts,
        input_skip = TRUE,
        flow = FALSE,
        device = "cpu",
        use_concrete = FALSE,
        rho_init = -3.5
      )
    }
  } else {
    function() {
      lbbnn_net(
        problem_type = fd$task_type,
        sizes = sizes,
        prior = priors,
        std = rep(5.0, n_l),
        inclusion_inits = inits,
        input_skip = TRUE,
        flow = FALSE,
        device = "cpu",
        activations = NULL,
        use_concrete = FALSE,
        rho_init = -3.5
      )
    }
  }

  fit <- fit_symbolic_lbbnn_multistart(
    model_factory = model_factory,
    train_dl = dl_tr,
    n_restarts = 3L,
    seed = as.integer(seed),
    epochs = if (is_sym) 600L else 400L,
    debias_epochs = 150L,
    lr = 0.02,
    lambda_lr_mult = 2.5,
    lr_schedule = "cosine",
    burnin_frac = 0.0,
    kl_warmup_frac = 0.30,
    elbo_mc_draws = 20L,
    var_mode = "jeffreys_profile",
    prior_sd_post = 5.0,
    post_mode = if (is_sym) "unified_laplace_prune" else "fixed_mask_map",
    post_uq_method = if (is_sym) "fullcov_vi" else "meanfield_vi",
    snap_rationals = is_sym,
    select_by = "stage2_laplace",
    verbose = FALSE
  )
  m <- fit$model
  nested_ok <- check_strict_mpm_nesting(m)
  st <- compute_lbbnn_active_vars_and_edges(m, p)
  ev <- eval_lbbnn_fullcov_predictive(m, fd, n_draws = 1000L)

  row$ok <- TRUE
  row$active_vars <- length(st$vars_idx)
  row$active_terms <- if (is_sym) st$active_terms else NA_integer_
  row$active_edges <- st$active_edges
  row$k_free <- ev$k_free
  row$nested_ok <- nested_ok

  if (identical(fd$task_type, "regression")) {
    row$test_rmse <- ev$reg$test_rmse
    row$test_rel_rmse <- ev$reg$test_rel_rmse
    row$test_mae <- ev$reg$test_mae
    row$test_r2 <- ev$reg$test_r2
    row$pi95_cov <- ev$reg$pi95_cov
    row$pi95_width <- ev$reg$pi95_width
    row$test_nll <- ev$reg$test_nll
  } else {
    row$test_acc <- ev$cls$test_acc
    row$test_auroc <- ev$cls$test_auroc
    row$test_brier <- ev$cls$test_brier
    row$test_logloss <- ev$cls$test_logloss
    row$test_nll <- ev$cls$test_nll
    row$ece_10bin <- ev$cls$ece_10bin
  }

  if (is_sym) {
    sym <- tryCatch(extract_symbolic_mpm(m, var_names = fd$var_names), error = function(e) NULL)
    f_raw <- if (!is.null(sym) && !is.null(sym$formula_str) && length(sym$formula_str) >= 1L) as.character(sym$formula_str[1L]) else ""
    row$formula_str <- substr(map_formula_var_names(f_raw, fd$var_names, fd$orig_names), 1L, 500L)
  } else {
    row$formula_str <- "Piecewise-linear LeakyReLU LBBNN"
  }
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

# Shared Student-t plug-in predictive NLL & 95% PI helper (training-fold variance only; zero leakage)
calc_gaussian_plugin_uq <- function(y_tr_std, pred_tr_std, y_te_raw, y_pred_raw, y_sd, df_eff, se_epist_std = 0.0) {
  y_tr_std <- as.numeric(y_tr_std)
  pred_tr_std <- as.numeric(pred_tr_std)
  y_te_raw <- as.numeric(y_te_raw)
  y_pred_raw <- as.numeric(y_pred_raw)
  if (length(pred_tr_std) != length(y_tr_std) || any(!is.finite(pred_tr_std))) {
    pred_tr_std[!is.finite(pred_tr_std)] <- mean(y_tr_std)
  }
  if (any(!is.finite(y_pred_raw))) {
    y_pred_raw[!is.finite(y_pred_raw)] <- mean(y_te_raw)
  }
  n_tr <- length(y_tr_std)
  df_eff_clean <- if (is.finite(df_eff) && df_eff > 0.0) as.numeric(df_eff) else 0.0
  df_res <- max(5.0, as.numeric(n_tr - df_eff_clean - 1.0))
  sig2_eps_std <- max(sum((y_tr_std - pred_tr_std)^2) / df_res, 1e-8)
  se_ep <- as.numeric(se_epist_std)
  if (length(se_ep) == 1L) se_ep <- rep(se_ep, length(y_te_raw))
  se_ep[!is.finite(se_ep)] <- 0.0
  sd_pred_raw <- as.numeric(y_sd) * sqrt(pmax(se_ep^2 + sig2_eps_std * (1.0 + (df_eff_clean + 1.0) / n_tr), 1e-12))
  nu <- min(df_res, 200.0)
  z <- (y_te_raw - y_pred_raw) / sd_pred_raw
  test_nll <- -mean(stats::dt(z, df = nu, log = TRUE) - log(sd_pred_raw))
  q_t <- stats::qt(0.975, df = nu)
  list(
    test_nll = test_nll,
    pi_lo_raw = y_pred_raw - q_t * sd_pred_raw,
    pi_hi_raw = y_pred_raw + q_t * sd_pred_raw
  )
}

run_fbms_uci <- function(fd, seed = 1L) {
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, "FBMS-BGNLM")
  set.seed(as.integer(seed))
  is_cls <- identical(fd$task_type, "binary classification")
  fam <- if (is_cls) "binomial" else "gaussian"
  tr_bank <- c("p0", "p2", "p3", "p05", "pm1", "pm05", "troot", "sin_deg", "sigmoid")
  p <- fd$p
  df_tr <- data.frame(y = fd$y_tr, fd$X_tr)
  colnames(df_tr) <- c("y", fd$var_names)
  df_te <- as.data.frame(fd$X_te)
  colnames(df_te) <- fd$var_names

  params_fb <- FBMS::gen.params.gmjmcmc(p)
  params_fb$feat$pop.max <- max(25L, min(50L, p + 15L))
  probs_fb <- FBMS::gen.probs.gmjmcmc(tr_bank)

  # Suppress internal parallel spawning and verbose ASCII bars inside worker
  fit_fb <- NULL
  utils::capture.output(
    {
      fit_fb <- FBMS::fbms(
        formula = y ~ .,
        data = df_tr,
        method = "gmjmcmc.parallel",
        family = fam,
        transforms = tr_bank,
        probs = probs_fb,
        params = params_fb,
        beta_prior = list(type = "Jeffreys-BIC"),
        N = 200L,
        P = 15L,
        runs = 2L,
        cores = 1L
      )
    },
    type = "output"
  )

  # Extract MPM active features (marginal inclusion prob >= 0.5) before UQ df_eff
  sm <- NULL
  utils::capture.output(
    {
      sm <- tryCatch(summary(fit_fb, tol = 0.5), error = function(e) NULL)
    },
    type = "output"
  )
  f_strs <- character(0)
  if (!is.null(sm) && is.data.frame(sm) && nrow(sm) > 0L) {
    f_col <- intersect(c("feats.strings", "Feature", "feature"), names(sm))[1L]
    p_col <- intersect(c("marg.probs", "Probability", "prob"), names(sm))[1L]
    if (!is.na(f_col) && !is.na(p_col)) {
      keep <- which(as.numeric(sm[[p_col]]) >= 0.5)
      if (length(keep) > 0L) f_strs <- as.character(sm[[f_col]][keep])
    } else if (!is.na(f_col)) {
      f_strs <- as.character(sm[[f_col]])
    }
  }
  if (length(f_strs) == 0L && !is.null(fit_fb$best.m) && !is.null(fit_fb$populations)) {
    # Fallback via direct MPM extraction from gmjmcmc_merged
    mp <- tryCatch(FBMS::get.mpm.model(fit_fb), error = function(e) NULL)
    if (!is.null(mp) && !is.null(mp$feats)) {
      f_strs <- as.character(mp$feats)
    }
  }

  pr <- predict(fit_fb, x = df_te)
  raw_pred <- as.numeric(pr$aggr$mean)
  # CRITICAL: FBMS binomial predict()$aggr$mean returns logits, NOT probabilities!
  if (is_cls) {
    p_hat <- stats::plogis(pmin(pmax(raw_pred, -25.0), 25.0))
    m <- calc_classification_metrics(fd$y_te_raw, p_hat)
    row$test_acc <- m$test_acc
    row$test_auroc <- m$test_auroc
    row$test_brier <- m$test_brier
    row$test_logloss <- m$test_logloss
    row$test_nll <- m$test_nll
    row$ece_10bin <- m$ece_10bin
  } else {
    y_pred_raw <- fd$y_mu + fd$y_sd * raw_pred
    pr_tr <- tryCatch(predict(fit_fb, x = df_tr[, fd$var_names, drop = FALSE]), error = function(e) NULL)
    pred_tr_std <- if (!is.null(pr_tr)) as.numeric(pr_tr$aggr$mean) else rep(mean(fd$y_tr), length(fd$y_tr))
    se_epist_std <- rep(0.0, length(fd$y_te_raw))
    if (!is.null(pr$aggr$quantiles) && is.matrix(pr$aggr$quantiles) && nrow(pr$aggr$quantiles) >= 3L && ncol(pr$aggr$quantiles) == length(fd$y_te_raw)) {
      se_epist_std <- pmax(0.0, as.numeric(pr$aggr$quantiles[3L, ] - pr$aggr$quantiles[1L, ]) / (2.0 * 1.959964))
      se_epist_std[!is.finite(se_epist_std)] <- 0.0
    }
    uq <- calc_gaussian_plugin_uq(
      y_tr_std = fd$y_tr,
      pred_tr_std = pred_tr_std,
      y_te_raw = fd$y_te_raw,
      y_pred_raw = y_pred_raw,
      y_sd = fd$y_sd,
      df_eff = length(f_strs),
      se_epist_std = se_epist_std
    )
    m <- calc_regression_metrics(
      fd$y_te_raw, y_pred_raw,
      y_sd_tr = fd$y_sd,
      pi_lo_raw = uq$pi_lo_raw, pi_hi_raw = uq$pi_hi_raw, test_nll = uq$test_nll
    )
    row$test_rmse <- m$test_rmse
    row$test_rel_rmse <- m$test_rel_rmse
    row$test_mae <- m$test_mae
    row$test_r2 <- m$test_r2
    row$pi95_cov <- m$pi95_cov
    row$pi95_width <- m$pi95_width
    row$test_nll <- m$test_nll
  }
  f_joined <- paste(f_strs, collapse = " + ")
  v_hits <- which(vapply(fd$var_names, function(nm) {
    idx_num <- sub("^x", "", nm)
    grepl(paste0("(^|[^A-Za-z0-9_])(", nm, "|x\\.", idx_num, ")([^A-Za-z0-9_]|$)"), f_joined)
  }, logical(1)))

  row$ok <- TRUE
  row$active_vars <- length(v_hits)
  row$active_terms <- length(f_strs)
  row$formula_str <- substr(map_formula_var_names(f_joined, fd$var_names, fd$orig_names), 1L, 500L)
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

run_sr_pair_uci <- function(fd, methods_wanted, seed = 1L) {
  wanted <- intersect(methods_wanted, c("SR-PySR", "SR-Operon"))
  if (length(wanted) == 0L) {
    return(NULL)
  }
  is_cls <- identical(fd$task_type, "binary classification")

  tmp_in <- tempfile(fileext = ".json")
  tmp_out <- tempfile(fileext = ".json")
  on.exit(
    {
      unlink(tmp_in)
      unlink(tmp_out)
    },
    add = TRUE
  )

  payload <- list(tasks = list(list(
    task_id = paste(fd$dataset, fd$fold, sep = ":"),
    task_type = fd$task_type,
    seed = as.integer(seed),
    X_train = fd$X_tr,
    y_train = as.numeric(fd$y_tr),
    X_test = fd$X_te,
    col_names = fd$var_names,
    pysr_niterations = 50L,
    pysr_populations = 15L,
    pysr_maxsize = 25L,
    operon_generations = 80L,
    operon_population_size = 250L,
    operon_max_length = 25L
  )))
  jsonlite::write_json(payload, tmp_in, auto_unbox = TRUE, matrix = "rowmajor")
  st <- system2(
    UCI_PYTHON_BIN,
    args = c(
      "tests_current/run_uci_native_sr.py", "--input", tmp_in, "--output", tmp_out,
      "--methods", paste(wanted, collapse = ",")
    ),
    stdout = FALSE, stderr = FALSE
  )
  out_rows <- list()
  if (st != 0L || !file.exists(tmp_out)) {
    for (mn in wanted) {
      r <- empty_result_row(fd, mn)
      r$error_msg <- sprintf("run_uci_native_sr.py exited %d", st)
      out_rows[[mn]] <- r
    }
    return(do.call(rbind, out_rows))
  }
  parsed <- jsonlite::fromJSON(tmp_out, simplifyVector = FALSE)
  for (rr in parsed$results) {
    mn <- as.character(rr$method)
    row <- empty_result_row(fd, mn)
    row$ok <- isTRUE(rr$ok)
    row$error_msg <- as.character(rr$error)
    row$active_vars <- length(unique(as.integer(unlist(rr$vars_idx))))
    row$active_terms <- as.integer(rr$n_terms)
    row$runtime_sec <- as.numeric(rr$runtime_sec)
    row$formula_str <- substr(map_formula_var_names(as.character(rr$formula), fd$var_names, fd$orig_names), 1L, 500L)
    pred_v <- as.numeric(unlist(rr$pred_test))
    if (is_cls) {
      m <- calc_classification_metrics(fd$y_te_raw, pred_v)
      row$test_acc <- m$test_acc
      row$test_auroc <- m$test_auroc
      row$test_brier <- m$test_brier
      row$test_logloss <- m$test_logloss
      row$test_nll <- m$test_nll
      row$ece_10bin <- m$ece_10bin
    } else {
      y_pred_raw <- fd$y_mu + fd$y_sd * pred_v
      pred_tr_v <- if (!is.null(rr$pred_train)) as.numeric(unlist(rr$pred_train)) else rep(mean(fd$y_tr), length(fd$y_tr))
      uq <- calc_gaussian_plugin_uq(
        y_tr_std = fd$y_tr, pred_tr_std = pred_tr_v,
        y_te_raw = fd$y_te_raw, y_pred_raw = y_pred_raw,
        y_sd = fd$y_sd, df_eff = row$active_terms, se_epist_std = 0.0
      )
      m <- calc_regression_metrics(
        fd$y_te_raw, y_pred_raw,
        y_sd_tr = fd$y_sd,
        pi_lo_raw = uq$pi_lo_raw, pi_hi_raw = uq$pi_hi_raw, test_nll = uq$test_nll
      )
      row$test_rmse <- m$test_rmse
      row$test_rel_rmse <- m$test_rel_rmse
      row$test_mae <- m$test_mae
      row$test_r2 <- m$test_r2
      row$pi95_cov <- m$pi95_cov
      row$pi95_width <- m$pi95_width
      row$test_nll <- m$test_nll
    }
    out_rows[[mn]] <- row
  }
  do.call(rbind, out_rows)
}

run_mars_uci <- function(fd, seed = 1L) {
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, "MARS")
  set.seed(as.integer(seed))
  is_cls <- identical(fd$task_type, "binary classification")
  fit <- if (is_cls) {
    earth::earth(x = fd$X_tr, y = as.integer(fd$y_tr), degree = 2L, glm = list(family = stats::binomial))
  } else {
    earth::earth(x = fd$X_tr, y = as.numeric(fd$y_tr), degree = 2L)
  }
  pred_te <- as.numeric(predict(fit, newdata = fd$X_te, type = "response"))
  ev <- earth::evimp(fit)
  v_idx <- if (!is.null(ev) && nrow(ev) > 0L) as.integer(ev[, "col"]) else integer(0)
  row$ok <- TRUE
  row$active_vars <- length(unique(v_idx))
  row$active_terms <- max(0L, as.integer(nrow(fit$dirs)) - 1L)
  row$formula_str <- "Piecewise degree-2 hinge splines"
  if (is_cls) {
    m <- calc_classification_metrics(fd$y_te_raw, pred_te)
    row$test_acc <- m$test_acc
    row$test_auroc <- m$test_auroc
    row$test_brier <- m$test_brier
    row$test_logloss <- m$test_logloss
    row$test_nll <- m$test_nll
    row$ece_10bin <- m$ece_10bin
  } else {
    y_pred_raw <- fd$y_mu + fd$y_sd * pred_te
    pred_tr <- as.numeric(predict(fit, newdata = fd$X_tr, type = "response"))
    uq <- calc_gaussian_plugin_uq(
      y_tr_std = fd$y_tr, pred_tr_std = pred_tr,
      y_te_raw = fd$y_te_raw, y_pred_raw = y_pred_raw,
      y_sd = fd$y_sd, df_eff = row$active_terms, se_epist_std = 0.0
    )
    m <- calc_regression_metrics(
      fd$y_te_raw, y_pred_raw,
      y_sd_tr = fd$y_sd,
      pi_lo_raw = uq$pi_lo_raw, pi_hi_raw = uq$pi_hi_raw, test_nll = uq$test_nll
    )
    row$test_rmse <- m$test_rmse
    row$test_rel_rmse <- m$test_rel_rmse
    row$test_mae <- m$test_mae
    row$test_r2 <- m$test_r2
    row$pi95_cov <- m$pi95_cov
    row$pi95_width <- m$pi95_width
    row$test_nll <- m$test_nll
  }
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

run_gam_uci <- function(fd, seed = 1L) {
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, "GAM")
  set.seed(as.integer(seed))
  is_cls <- identical(fd$task_type, "binary classification")
  df_tr <- data.frame(y = fd$y_tr, fd$X_tr)
  colnames(df_tr) <- c("y", fd$var_names)
  df_te <- as.data.frame(fd$X_te)
  colnames(df_te) <- fd$var_names

  # Use smaller basis cap on high-p datasets so REML stays well-posed & fast
  k_cap <- if (fd$p >= 25L) 5L else 6L
  terms_rhs <- vapply(seq_len(fd$p), function(j) {
    nm <- fd$var_names[j]
    nu <- length(unique(fd$X_tr[, j]))
    if (isTRUE(fd$is_binary[j]) || nu <= 4L) {
      nm
    } else {
      sprintf("s(%s, k = %d, bs = 'tp')", nm, min(k_cap, max(3L, nu - 1L)))
    }
  }, character(1))
  gam_form <- stats::as.formula(paste("y ~", paste(terms_rhs, collapse = " + ")))
  fam <- if (is_cls) stats::binomial() else stats::gaussian()

  fit <- mgcv::gam(gam_form, data = df_tr, family = fam, select = TRUE, method = "REML")
  pr_te <- predict(fit, newdata = df_te, type = "response", se.fit = TRUE)
  pred_te <- as.numeric(pr_te$fit)
  sm <- summary(fit)
  n_act_vars <- 0L
  tot_edf <- 0.0
  if (!is.null(sm$edf) && length(sm$edf) > 0L) {
    n_act_vars <- n_act_vars + sum(sm$edf > 0.5)
    tot_edf <- tot_edf + sum(sm$edf)
  }
  if (!is.null(sm$p.pv) && length(sm$p.pv) > 1L) {
    p_lin <- sm$p.pv[-1L]
    n_act_vars <- n_act_vars + sum(p_lin < 0.05, na.rm = TRUE)
    tot_edf <- tot_edf + sum(p_lin < 0.05, na.rm = TRUE)
  }
  row$ok <- TRUE
  row$active_vars <- as.integer(n_act_vars)
  row$active_terms <- as.integer(round(tot_edf))
  row$formula_str <- "Additive thin-plate splines (select=TRUE)"
  if (is_cls) {
    m <- calc_classification_metrics(fd$y_te_raw, pred_te)
    row$test_acc <- m$test_acc
    row$test_auroc <- m$test_auroc
    row$test_brier <- m$test_brier
    row$test_logloss <- m$test_logloss
    row$test_nll <- m$test_nll
    row$ece_10bin <- m$ece_10bin
  } else {
    y_pred_raw <- fd$y_mu + fd$y_sd * pred_te
    se_fit_std <- as.numeric(pr_te$se.fit)
    se_fit_std[!is.finite(se_fit_std)] <- 0.0
    sig2_gam <- max(as.numeric(fit$sig2), 1e-8)
    sd_pred_raw <- fd$y_sd * sqrt(pmax(se_fit_std^2 + sig2_gam, 1e-12))
    nu_gam <- max(5.0, min(200.0, as.numeric(fit$df.residual)))
    z_gam <- (fd$y_te_raw - y_pred_raw) / sd_pred_raw
    test_nll_gam <- -mean(stats::dt(z_gam, df = nu_gam, log = TRUE) - log(sd_pred_raw))
    q_t <- stats::qt(0.975, df = nu_gam)
    m <- calc_regression_metrics(
      fd$y_te_raw, y_pred_raw,
      y_sd_tr = fd$y_sd,
      pi_lo_raw = y_pred_raw - q_t * sd_pred_raw,
      pi_hi_raw = y_pred_raw + q_t * sd_pred_raw,
      test_nll = test_nll_gam
    )
    row$test_rmse <- m$test_rmse
    row$test_rel_rmse <- m$test_rel_rmse
    row$test_mae <- m$test_mae
    row$test_r2 <- m$test_r2
    row$pi95_cov <- m$pi95_cov
    row$pi95_width <- m$pi95_width
    row$test_nll <- m$test_nll
  }
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

run_lasso_uci <- function(fd, seed = 1L) {
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, "Lasso")
  set.seed(as.integer(seed))
  is_cls <- identical(fd$task_type, "binary classification")
  fam <- if (is_cls) "binomial" else "gaussian"
  cv_fit <- glmnet::cv.glmnet(fd$X_tr, fd$y_tr, family = fam, alpha = 1.0, nfolds = 5L)
  pred_te <- as.numeric(predict(cv_fit, newx = fd$X_te, s = "lambda.1se", type = "response"))
  coefs <- as.numeric(stats::coef(cv_fit, s = "lambda.1se"))
  w_vec <- coefs[-1L]
  v_idx <- which(abs(w_vec) > 1e-6)
  f_terms <- if (length(v_idx) > 0L) {
    paste(sprintf("%.3f*%s", w_vec[v_idx], fd$orig_names[v_idx]), collapse = " + ")
  } else {
    "0"
  }
  row$ok <- TRUE
  row$active_vars <- length(v_idx)
  row$active_terms <- length(v_idx)
  row$formula_str <- substr(sprintf("%.3f + %s", coefs[1L], f_terms), 1L, 500L)
  if (is_cls) {
    m <- calc_classification_metrics(fd$y_te_raw, pred_te)
    row$test_acc <- m$test_acc
    row$test_auroc <- m$test_auroc
    row$test_brier <- m$test_brier
    row$test_logloss <- m$test_logloss
    row$test_nll <- m$test_nll
    row$ece_10bin <- m$ece_10bin
  } else {
    y_pred_raw <- fd$y_mu + fd$y_sd * pred_te
    pred_tr <- as.numeric(predict(cv_fit, newx = fd$X_tr, s = "lambda.1se", type = "response"))
    uq <- calc_gaussian_plugin_uq(
      y_tr_std = fd$y_tr, pred_tr_std = pred_tr,
      y_te_raw = fd$y_te_raw, y_pred_raw = y_pred_raw,
      y_sd = fd$y_sd, df_eff = row$active_terms, se_epist_std = 0.0
    )
    m <- calc_regression_metrics(
      fd$y_te_raw, y_pred_raw,
      y_sd_tr = fd$y_sd,
      pi_lo_raw = uq$pi_lo_raw, pi_hi_raw = uq$pi_hi_raw, test_nll = uq$test_nll
    )
    row$test_rmse <- m$test_rmse
    row$test_rel_rmse <- m$test_rel_rmse
    row$test_mae <- m$test_mae
    row$test_r2 <- m$test_r2
    row$pi95_cov <- m$pi95_cov
    row$pi95_width <- m$pi95_width
    row$test_nll <- m$test_nll
  }
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

run_rf_uci <- function(fd, seed = 1L) {
  t0 <- proc.time()[[3]]
  row <- empty_result_row(fd, "RandomForest")
  set.seed(as.integer(seed))
  is_cls <- identical(fd$task_type, "binary classification")
  df_tr <- data.frame(y = if (is_cls) factor(fd$y_tr, levels = c(0, 1)) else fd$y_tr, fd$X_tr)
  colnames(df_tr) <- c("y", fd$var_names)
  df_te <- as.data.frame(fd$X_te)
  colnames(df_te) <- fd$var_names
  rf_fit <- ranger::ranger(
    y ~ .,
    data = df_tr, num.trees = 300L,
    probability = is_cls, importance = "permutation",
    num.threads = 1L, seed = as.integer(seed)
  )
  pr <- predict(rf_fit, data = df_te)
  imp <- rf_fit$variable.importance
  v_idx <- if (length(imp) > 0L && max(imp, na.rm = TRUE) > 0) which(imp > 0.10 * max(imp, na.rm = TRUE)) else integer(0)
  row$ok <- TRUE
  row$active_vars <- length(v_idx)
  row$active_terms <- NA_integer_
  row$formula_str <- "Black-box ensemble (300 trees)"
  if (is_cls) {
    p_hat <- as.numeric(pr$predictions[, "1"])
    m <- calc_classification_metrics(fd$y_te_raw, p_hat)
    row$test_acc <- m$test_acc
    row$test_auroc <- m$test_auroc
    row$test_brier <- m$test_brier
    row$test_logloss <- m$test_logloss
    row$test_nll <- m$test_nll
    row$ece_10bin <- m$ece_10bin
  } else {
    y_pred_raw <- fd$y_mu + fd$y_sd * as.numeric(pr$predictions)
    oob_var_std <- max(as.numeric(rf_fit$prediction.error), 1e-8)
    sd_pred_raw <- fd$y_sd * sqrt(oob_var_std)
    test_nll_rf <- -mean(stats::dnorm(fd$y_te_raw, mean = y_pred_raw, sd = sd_pred_raw, log = TRUE))
    m <- calc_regression_metrics(
      fd$y_te_raw, y_pred_raw,
      y_sd_tr = fd$y_sd,
      pi_lo_raw = y_pred_raw - 1.959964 * sd_pred_raw,
      pi_hi_raw = y_pred_raw + 1.959964 * sd_pred_raw,
      test_nll = test_nll_rf
    )
    row$test_rmse <- m$test_rmse
    row$test_rel_rmse <- m$test_rel_rmse
    row$test_mae <- m$test_mae
    row$test_r2 <- m$test_r2
    row$pi95_cov <- m$pi95_cov
    row$pi95_width <- m$pi95_width
    row$test_nll <- m$test_nll
  }
  row$runtime_sec <- as.numeric(proc.time()[[3]] - t0)
  row
}

run_one_fold_methods <- function(ds_name, fold_k, method_vec) {
  ds_obj <- load_uci_dataset(ds_name)
  fd <- prepare_uci_fold_data(ds_obj, fold_k)
  seed <- as.integer(UCI_FOLD_SEED + match(ds_name, UCI_ALL_DATASETS) * 100L + fold_k)
  out <- list()

  safe_run <- function(m_label, fn) {
    tryCatch(fn(), error = function(e) {
      r <- empty_result_row(fd, m_label)
      r$error_msg <- substr(conditionMessage(e), 1L, 300L)
      r
    })
  }

  if ("Symbolic-LBBNN" %in% method_vec) {
    out[["Symbolic-LBBNN"]] <- safe_run("Symbolic-LBBNN", function() run_symbolic_or_relu_lbbnn(fd, "Symbolic-LBBNN", seed = seed))
  }
  if ("ReLU-LBBNN" %in% method_vec) {
    out[["ReLU-LBBNN"]] <- safe_run("ReLU-LBBNN", function() run_symbolic_or_relu_lbbnn(fd, "ReLU-LBBNN", seed = seed))
  }
  if ("FBMS-BGNLM" %in% method_vec) {
    out[["FBMS-BGNLM"]] <- safe_run("FBMS-BGNLM", function() run_fbms_uci(fd, seed = seed))
  }
  sr_wanted <- intersect(method_vec, c("SR-PySR", "SR-Operon"))
  if (length(sr_wanted) > 0L) {
    sr_df <- tryCatch(run_sr_pair_uci(fd, sr_wanted, seed = seed), error = function(e) {
      do.call(rbind, lapply(sr_wanted, function(mn) {
        r <- empty_result_row(fd, mn)
        r$error_msg <- substr(conditionMessage(e), 1L, 300L)
        r
      }))
    })
    if (!is.null(sr_df)) {
      for (i in seq_len(nrow(sr_df))) out[[sr_df$method[i]]] <- sr_df[i, , drop = FALSE]
    }
  }
  if ("MARS" %in% method_vec) out[["MARS"]] <- safe_run("MARS", function() run_mars_uci(fd, seed = seed))
  if ("GAM" %in% method_vec) out[["GAM"]] <- safe_run("GAM", function() run_gam_uci(fd, seed = seed))
  if ("Lasso" %in% method_vec) out[["Lasso"]] <- safe_run("Lasso", function() run_lasso_uci(fd, seed = seed))
  if ("RandomForest" %in% method_vec) out[["RandomForest"]] <- safe_run("RandomForest", function() run_rf_uci(fd, seed = seed))

  do.call(rbind, out)
}

UCI_METHOD_GROUPS <- list(
  "Symbolic-LBBNN" = "Symbolic-LBBNN",
  "ReLU-LBBNN"     = "ReLU-LBBNN",
  "FBMS-BGNLM"     = "FBMS-BGNLM",
  "SR"             = c("SR-PySR", "SR-Operon"),
  "Classical"      = c("MARS", "GAM", "Lasso", "RandomForest")
)

UCI_DATASET_ORDER <- c(
  "abalone", "breast_cancer", "gallstone", "airfoil",
  "concrete", "raisin", "pima_diabetes", "energy"
)

run_task_group <- function(ds_name, fold_k, group, method_vec, tasks_dir, progress_log) {
  t_g0 <- proc.time()[[3]]
  ds_obj <- load_uci_dataset(ds_name)
  fd <- prepare_uci_fold_data(ds_obj, fold_k)
  seed <- as.integer(UCI_FOLD_SEED + match(ds_name, UCI_ALL_DATASETS) * 100L + fold_k)
  grp_methods <- intersect(UCI_METHOD_GROUPS[[group]], method_vec)
  if (length(grp_methods) == 0L) {
    return(NULL)
  }

  run_with_retry <- function(m_label, fn) {
    last_err <- ""
    for (att in 1:2) {
      res <- tryCatch(fn(), error = function(e) {
        r <- empty_result_row(fd, m_label)
        r$error_msg <- substr(conditionMessage(e), 1L, 300L)
        r
      })
      if (isTRUE(res$ok)) {
        return(res)
      }
      last_err <- res$error_msg
      gc(verbose = FALSE)
    }
    r_fail <- empty_result_row(fd, m_label)
    r_fail$error_msg <- last_err
    r_fail
  }

  out <- list()
  if ("Symbolic-LBBNN" %in% grp_methods) {
    out[["Symbolic-LBBNN"]] <- run_with_retry("Symbolic-LBBNN", function() run_symbolic_or_relu_lbbnn(fd, "Symbolic-LBBNN", seed = seed))
  }
  if ("ReLU-LBBNN" %in% grp_methods) {
    out[["ReLU-LBBNN"]] <- run_with_retry("ReLU-LBBNN", function() run_symbolic_or_relu_lbbnn(fd, "ReLU-LBBNN", seed = seed))
  }
  if ("FBMS-BGNLM" %in% grp_methods) {
    out[["FBMS-BGNLM"]] <- run_with_retry("FBMS-BGNLM", function() run_fbms_uci(fd, seed = seed))
  }
  sr_wanted <- intersect(grp_methods, c("SR-PySR", "SR-Operon"))
  if (length(sr_wanted) > 0L) {
    sr_df <- NULL
    for (att in 1:2) {
      sr_df <- tryCatch(run_sr_pair_uci(fd, sr_wanted, seed = seed), error = function(e) {
        do.call(rbind, lapply(sr_wanted, function(mn) {
          r <- empty_result_row(fd, mn)
          r$error_msg <- substr(conditionMessage(e), 1L, 300L)
          r
        }))
      })
      if (!is.null(sr_df) && all(sr_df$ok)) break
      gc(verbose = FALSE)
    }
    if (!is.null(sr_df)) {
      for (i in seq_len(nrow(sr_df))) out[[sr_df$method[i]]] <- sr_df[i, , drop = FALSE]
    }
  }
  if ("MARS" %in% grp_methods) out[["MARS"]] <- run_with_retry("MARS", function() run_mars_uci(fd, seed = seed))
  if ("GAM" %in% grp_methods) out[["GAM"]] <- run_with_retry("GAM", function() run_gam_uci(fd, seed = seed))
  if ("Lasso" %in% grp_methods) out[["Lasso"]] <- run_with_retry("Lasso", function() run_lasso_uci(fd, seed = seed))
  if ("RandomForest" %in% grp_methods) out[["RandomForest"]] <- run_with_retry("RandomForest", function() run_rf_uci(fd, seed = seed))

  res_df <- do.call(rbind, out)
  rownames(res_df) <- NULL

  # Preserve any previously saved methods in this group if only a subset was re-run
  rds_path <- file.path(tasks_dir, sprintf("%s__f%d__%s.rds", ds_name, as.integer(fold_k), group))
  dir.create(tasks_dir, recursive = TRUE, showWarnings = FALSE)
  save_df <- res_df
  if (file.exists(rds_path)) {
    old_df <- tryCatch(readRDS(rds_path), error = function(e) NULL)
    if (!is.null(old_df) && is.data.frame(old_df) && nrow(old_df) > 0L) {
      keep_old <- !(old_df$method %in% res_df$method)
      if (any(keep_old)) {
        save_df <- rbind(old_df[keep_old, , drop = FALSE], res_df)
        save_df <- save_df[order(match(save_df$method, ALL_UCI_METHODS)), , drop = FALSE]
        rownames(save_df) <- NULL
      }
    }
  }
  tmp_rds <- sprintf("%s.tmp.%d", rds_path, Sys.getpid())
  saveRDS(save_df, tmp_rds)
  if (!isTRUE(file.rename(tmp_rds, rds_path))) {
    saveRDS(save_df, rds_path)
    unlink(tmp_rds)
  }

  elapsed <- as.numeric(proc.time()[[3]] - t_g0)
  n_ok <- sum(res_df$ok, na.rm = TRUE)
  is_cls <- identical(fd$task_type, "binary classification")
  key_str <- if (is_cls) {
    vals <- res_df$test_auroc[is.finite(res_df$test_auroc)]
    if (length(vals) > 0L) sprintf("auroc=%.3f", mean(vals)) else "auroc=NA"
  } else {
    vals <- res_df$test_rmse[is.finite(res_df$test_rmse)]
    if (length(vals) > 0L) sprintf("rmse=%.3f", mean(vals)) else "rmse=NA"
  }
  log_line <- sprintf(
    "%s | %s | f%d | %s | %d/%d | %.1fs | %s\n",
    format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
    ds_name, as.integer(fold_k), group, n_ok, nrow(res_df), elapsed, key_str
  )
  cat(log_line, file = progress_log, append = TRUE)
  res_df
}

merge_task_results <- function(out_dir, tasks_dir, raw_dir) {
  dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)
  rds_files <- list.files(tasks_dir, pattern = "\\.rds$", full.names = TRUE)
  if (length(rds_files) == 0L) {
    cat("No task RDS files found to merge.\n")
    return(invisible(NULL))
  }
  dfs <- lapply(rds_files, function(f) tryCatch(readRDS(f), error = function(e) NULL))
  dfs <- Filter(function(x) !is.null(x) && is.data.frame(x) && nrow(x) > 0L, dfs)
  if (length(dfs) == 0L) {
    cat("No valid task data frames found to merge.\n")
    return(invisible(NULL))
  }
  comb <- do.call(rbind, dfs)
  keys <- paste(comb$dataset, comb$fold, comb$method, sep = "::")
  if (anyDuplicated(keys)) {
    comb <- comb[!duplicated(keys, fromLast = TRUE), , drop = FALSE]
  }
  comb <- comb[order(
    match(comb$dataset, UCI_ALL_DATASETS),
    as.integer(comb$fold),
    match(comb$method, ALL_UCI_METHODS)
  ), , drop = FALSE]
  rownames(comb) <- NULL

  for (ds_name in unique(comb$dataset)) {
    sub_ds <- comb[comb$dataset == ds_name, , drop = FALSE]
    ds_csv <- file.path(raw_dir, sprintf("%s_10folds.csv", ds_name))
    utils::write.csv(sub_ds, ds_csv, row.names = FALSE)
  }
  out_comb <- file.path(out_dir, "uci_all_720runs.csv")
  utils::write.csv(comb, out_comb, row.names = FALSE)
  cat(sprintf(
    "\nSaved combined results: %s (%d rows, %d ok, %d task files)\n",
    out_comb, nrow(comb), sum(comb$ok, na.rm = TRUE), length(rds_files)
  ))
  invisible(comb)
}

main <- function() {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  dir.create(opts$out_dir, recursive = TRUE, showWarnings = FALSE)
  raw_dir <- file.path(opts$out_dir, "raw")
  tasks_dir <- file.path(opts$out_dir, "tasks")
  progress_log <- file.path(opts$out_dir, "progress.log")
  dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(tasks_dir, recursive = TRUE, showWarnings = FALSE)

  if (isTRUE(opts$merge_only)) {
    merge_task_results(opts$out_dir, tasks_dir, raw_dir)
    return(invisible(NULL))
  }

  cat("=== Caching / verifying 8 UCI datasets ===\n")
  ds_sum <- cache_all_uci_datasets(datasets = UCI_ALL_DATASETS, cache_dir = file.path(opts$out_dir, "data_cache"))
  print(ds_sum, row.names = FALSE)
  utils::write.csv(ds_sum, file.path(opts$out_dir, "uci_datasets_overview.csv"), row.names = FALSE)
  if (isTRUE(opts$cache_only)) {
    return(invisible(NULL))
  }

  cat(sprintf(
    "\n=== Running UCI suite | datasets: %s | folds: %s | workers: %d | methods: %s ===\n",
    paste(opts$dataset_vec, collapse = ","),
    paste(opts$fold_vec, collapse = ","),
    opts$workers,
    paste(opts$method_vec, collapse = ",")
  ))

  # Build pending (dataset, fold, group) queue ordered longest-first
  group_order <- names(UCI_METHOD_GROUPS)
  ds_ordered <- c(
    intersect(UCI_DATASET_ORDER, opts$dataset_vec),
    setdiff(opts$dataset_vec, UCI_DATASET_ORDER)
  )
  pending_tasks <- list()
  for (grp in group_order) {
    grp_methods <- intersect(UCI_METHOD_GROUPS[[grp]], opts$method_vec)
    if (length(grp_methods) == 0L) next
    for (ds_name in ds_ordered) {
      for (fk in opts$fold_vec) {
        rds_path <- file.path(tasks_dir, sprintf("%s__f%d__%s.rds", ds_name, as.integer(fk), grp))
        done_ok <- FALSE
        if (!isTRUE(opts$force) && !isTRUE(opts$overwrite_methods) && file.exists(rds_path)) {
          old_df <- tryCatch(readRDS(rds_path), error = function(e) NULL)
          if (!is.null(old_df) && is.data.frame(old_df) && nrow(old_df) > 0L) {
            sub_ok <- old_df[old_df$method %in% grp_methods, , drop = FALSE]
            done_ok <- all(grp_methods %in% sub_ok$method) && all(isTRUE(sub_ok$ok) | (!is.na(sub_ok$ok) & as.logical(sub_ok$ok)))
          }
        }
        if (!done_ok) {
          pending_tasks[[length(pending_tasks) + 1L]] <- list(
            dataset = ds_name,
            fold = as.integer(fk),
            group = grp
          )
        }
      }
    }
  }

  cat(sprintf("Pending tasks: %d (existing RDS files: %d)\n", length(pending_tasks), length(list.files(tasks_dir, pattern = "\\.rds$"))))
  if (length(pending_tasks) == 0L) {
    cat("All requested (dataset, fold, group) tasks already complete; merging.\n")
    merge_task_results(opts$out_dir, tasks_dir, raw_dir)
    return(invisible(NULL))
  }

  t_all <- proc.time()[[3]]
  run_safe_task <- function(tk) {
    tryCatch(
      run_task_group(tk$dataset, tk$fold, tk$group, opts$method_vec, tasks_dir, progress_log),
      error = function(e) {
        msg <- sprintf(
          "%s | %s | f%d | %s | CRASH | 0.0s | %s\n",
          format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
          tk$dataset, as.integer(tk$fold), tk$group, substr(conditionMessage(e), 1L, 120L)
        )
        cat(msg, file = progress_log, append = TRUE)
        NULL
      }
    )
  }

  if (length(pending_tasks) == 1L || opts$workers <= 1L) {
    pkgload::load_all(".", quiet = TRUE)
    torch::torch_set_num_threads(1L)
    lapply(pending_tasks, run_safe_task)
  } else {
    n_cl <- min(length(pending_tasks), as.integer(opts$workers))
    cl <- parallel::makeCluster(n_cl, type = "PSOCK")
    on.exit({ try(parallel::stopCluster(cl), silent = TRUE); gc(verbose = FALSE) }, add = TRUE)
    parallel::clusterEvalQ(cl, {
      Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", JULIA_NUM_THREADS = "1")
      suppressPackageStartupMessages({
        library(pkgload)
        library(torch)
        library(FBMS)
        library(glmnet)
        library(earth)
        library(mgcv)
        library(ranger)
        library(pROC)
        library(jsonlite)
      })
      pkgload::load_all(".", quiet = TRUE)
      torch::torch_set_num_threads(1L)
      source("tests_current/uci_benchmark_helpers.R")
      NULL
    })
    parallel::clusterExport(
      cl,
      varlist = c(
        "ALL_UCI_METHODS", "UCI_METHOD_GROUPS", "UCI_DATASET_ORDER",
        "compute_lbbnn_active_vars_and_edges", "check_strict_mpm_nesting",
        "empty_result_row", "calc_gaussian_plugin_uq", "eval_lbbnn_fullcov_predictive",
        "run_symbolic_or_relu_lbbnn", "run_fbms_uci", "run_sr_pair_uci",
        "run_mars_uci", "run_gam_uci", "run_lasso_uci", "run_rf_uci",
        "run_one_fold_methods", "run_task_group", "opts", "tasks_dir", "progress_log"
      ),
      envir = environment()
    )
    parallel::parLapplyLB(cl, pending_tasks, run_safe_task, chunk.size = 1L)
    parallel::stopCluster(cl)
    on.exit(NULL)
    rm(cl)
    gc(verbose = FALSE)
  }

  cat(sprintf("All %d pending tasks finished in %.1fs\n", length(pending_tasks), proc.time()[[3]] - t_all))
  merge_task_results(opts$out_dir, tasks_dir, raw_dir)
}

if (sys.nframe() == 0L) {
  main()
}
