# ==============================================================================
# inst/scripts/option_a_final_helpers.R
# Shared helpers for Phase 1 Gate, Phase 2 Final 4x100-Seed Suite + UQ Audit,
# and Phase 3 Matched 10-Seed Stage-I vs. Stage-II Ablation.
# ==============================================================================

write_csv_atomic <- function(df, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- paste0(path, ".tmp.", Sys.getpid())
  utils::write.csv(df, tmp, row.names = FALSE)
  ok <- file.rename(tmp, path)
  if (!isTRUE(ok)) {
    utils::write.csv(df, path, row.names = FALSE)
    unlink(tmp)
  }
  invisible(path)
}

generate_sindy3d_data <- function(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = 1L) {
  set.seed(seed)
  n_tot <- n + n_test
  X_all <- matrix(stats::runif(n_tot * p, min = -pi, max = pi), nrow = n_tot, ncol = p)
  var_names <- paste0("x", seq_len(p))
  colnames(X_all) <- var_names

  y1_clean <- -X_all[, 2] - X_all[, 3] + 1.5 * sin(X_all[, 1])
  y2_clean <- X_all[, 1] + 0.2 * X_all[, 2]
  y3_clean <- 0.4 + X_all[, 1] * X_all[, 3] - 5.7 * X_all[, 3]
  Y_clean <- cbind(dx1 = y1_clean, dx2 = y2_clean, dx3 = y3_clean)

  Y_obs <- Y_clean + matrix(stats::rnorm(n_tot * 3L, mean = 0.0, sd = sigma), nrow = n_tot, ncol = 3L)

  idx_tr <- seq_len(n)
  idx_te <- seq.int(n + 1L, n_tot)
  list(
    x_train = X_all[idx_tr, , drop = FALSE],
    y_train = Y_obs[idx_tr, , drop = FALSE],
    y_clean_train = Y_clean[idx_tr, , drop = FALSE],
    x_test = X_all[idx_te, , drop = FALSE],
    y_test = Y_obs[idx_te, , drop = FALSE],
    y_clean_test = Y_clean[idx_te, , drop = FALSE],
    var_names = var_names,
    true_support = list(c(1L, 2L, 3L), c(1L, 2L), c(1L, 3L))
  )
}

extract_vars_from_formula <- function(f_str, p = 6L) {
  if (is.na(f_str) || !nzchar(f_str)) return(integer(0))
  hits <- integer(0)
  for (j in seq_len(p)) {
    pat <- paste0("(^|[^a-zA-Z0-9_])x", j, "([^0-9]|$)")
    if (grepl(pat, f_str)) hits <- c(hits, j)
  }
  sort(unique(hits))
}

verify_v12_split_parity <- function() {
  source("inst/benchmarks/bench_kepler.R", local = FALSE)
  source("inst/benchmarks/bench_nonlinear.R", local = FALSE)

  exprs <- parse("inst/benchmarks/bench_sindy_3d.R")
  env_s <- new.env(parent = baseenv())
  found_s <- FALSE
  for (ex in exprs) {
    if (is.call(ex) && (identical(ex[[1]], as.name("<-")) || identical(ex[[1]], as.name("="))) &&
        identical(as.character(ex[[2]]), "generate_sindy3d_data")) {
      eval(ex, envir = env_s)
      found_s <- TRUE
      break
    }
  }
  stopifnot(found_s)

  for (s in c(1L, 50L, 100L)) {
    d1 <- generate_kepler_data(n = 400L, n_test = 200L, p = 10L, sigma = 0.005, seed = s)
    stopifnot(nrow(d1$x_train) == 400L, nrow(d1$x_test) == 200L, ncol(d1$x_train) == 10L)

    d2 <- load_exoplanet_benchmark(seed = s)
    stopifnot(nrow(d2$x_train) == 704L, nrow(d2$x_test) == 235L, ncol(d2$x_train) == 8L)

    d3 <- generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = s)
    stopifnot(nrow(d3$x_train) == 500L, nrow(d3$x_test) == 300L, ncol(d3$x_train) == 10L)

    ds_loc <- generate_sindy3d_data(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = s)
    ds_ref <- env_s$generate_sindy3d_data(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = s)
    stopifnot(identical(ds_loc, ds_ref))
  }

  req_csvs <- c(
    "results_baselines/kepler/raw_kepler_baselines.csv",
    "results_baselines/kepler_real/raw_kepler_real_baselines.csv",
    "results_baselines/nonlinear/raw_nonlinear_baselines.csv",
    "results_baselines/sindy_3d/raw_sindy_3d_baselines.csv"
  )
  for (p in req_csvs) {
    stopifnot(file.exists(p))
    df <- utils::read.csv(p, stringsAsFactors = FALSE)
    stopifnot(nrow(df) == 900L)
  }
  stopifnot(file.exists("results_baselines/nonlinear/raw_friedman_3layer.csv"))
  df3 <- utils::read.csv("results_baselines/nonlinear/raw_friedman_3layer.csv", stringsAsFactors = FALSE)
  stopifnot(nrow(df3) == 100L)
  invisible(TRUE)
}

verify_strict_mpm_nesting <- function(model) {
  stopifnot(!is.null(model$raw_state))
  for (i in seq_along(model$layers$children)) {
    m_now <- as.matrix(model$layers$children[[i]]$alpha_active_path$detach()$cpu()) > 0.5
    m_raw <- model$raw_state$layers[[i]]$alpha_active_path > 0.5
    if (!all(m_now <= m_raw)) {
      stop(sprintf("Strict MPM nesting violated at hidden layer %d", i))
    }
  }
  out_now <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  out_raw <- model$raw_state$out_layer$alpha_active_path > 0.5
  if (!all(out_now <= out_raw)) {
    stop("Strict MPM nesting violated at out_layer")
  }
  TRUE
}

count_active_exp_l2 <- function(model) {
  if (length(model$layers$children) < 2L) return(0L)
  l2 <- model$layers$children[[2L]]
  if (is.null(l2$act_vec)) return(0L)
  exp_rows <- which(l2$act_vec == "exp")
  if (length(exp_rows) == 0L) return(0L)
  l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu()) > 0.5
  as.integer(sum(rowSums(l2_act[exp_rows, , drop = FALSE]) > 0L))
}

clear_snapped_rationals <- function(model) {
  for (li in seq_along(model$layers$children)) {
    l_li <- model$layers$children[[li]]
    l_li$snapped_rationals <- list()
  }
  model$out_layer$snapped_rationals <- list()
  invisible(NULL)
}

get_c0_benchmark_spec <- function(benchmark, seed, std_val = 5.0) {
  if (benchmark == "kepler") {
    dat <- generate_kepler_data(n = 400L, n_test = 200L, p = 10L, sigma = 0.005, seed = seed)
    sizes <- c(10L, 16L, 12L, 1L)
    layer_acts <- list(list(clog = 10L, id = 4L, sin = 2L), list(exp = 6L, id = 4L, square = 2L))
    priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, depth_decay = 0.4, complexity_weight = 0.3, input_skip = TRUE)
    stds <- rep(std_val, 3L)
    inc_init <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  } else if (benchmark == "kepler_real") {
    dat <- load_exoplanet_benchmark(seed = seed)
    sizes <- c(8L, 14L, 12L, 1L)
    layer_acts <- list(list(clog = 8L, id = 4L, sin = 2L), list(exp = 6L, id = 4L, square = 2L))
    priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, depth_decay = 0.4, complexity_weight = 0.3, input_skip = TRUE)
    stds <- rep(std_val, 3L)
    inc_init <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  } else if (benchmark == "friedman_3layer") {
    dat <- generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = seed)
    dat$var_names <- paste0("x", seq_len(ncol(dat$x_train)))
    sizes <- c(10L, 12L, 8L, 8L, 1L)
    layer_acts <- list(
      list(clog = 10L, id = 2L),
      list(exp = 4L, square = 2L, id = 2L),
      list(sin = 3L, square = 2L, id = 3L)
    )
    priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, depth_decay = 0.3, complexity_weight = 0.25, input_skip = TRUE)
    stds <- rep(std_val, 4L)
    inc_init <- matrix(rep(c(-0.5, 1.5), 4L), nrow = 2L, ncol = 4L)
  } else if (benchmark == "sindy_3d") {
    dat <- generate_sindy3d_data(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = seed)
    sizes <- c(6L, 20L, 15L, 3L)
    layer_acts <- list(
      list(clog = 6L, id = 4L, sin = 4L, square = 6L),
      list(exp = 3L, id = 4L, square = 6L, sin = 2L)
    )
    priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.20, depth_decay = 0.4, complexity_weight = 0.35, input_skip = TRUE)
    stds <- rep(std_val, 3L)
    inc_init <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  } else {
    stop("Unknown benchmark: ", benchmark)
  }

  model_factory <- function() {
    lbbnn_symbolic_net(
      problem_type = "regression",
      sizes = sizes,
      prior = priors,
      std = stds,
      inclusion_inits = inc_init,
      activations = layer_acts,
      input_skip = TRUE,
      flow = FALSE,
      device = "cpu",
      use_concrete = FALSE,
      rho_init = -3.5
    )
  }
  list(dat = dat, sizes = sizes, layer_acts = layer_acts, model_factory = model_factory)
}

evaluate_benchmark_state <- function(model, benchmark, dat, x_te_t) {
  p_eff <- ncol(dat$x_train)
  sym <- extract_symbolic_mpm(model, var_names = dat$var_names, digits = 3, simplify = TRUE)
  torch::with_no_grad({
    if (benchmark == "sindy_3d") {
      pred <- as.matrix(model(x_te_t, MPM = TRUE)$cpu())
    } else {
      pred <- as.numeric(model(x_te_t, MPM = TRUE)$squeeze()$cpu())
    }
  })

  if (benchmark %in% c("kepler", "kepler_real")) {
    l1 <- model$layers$children[[1L]]
    l2 <- model$layers$children[[2L]]
    l1_act <- as.matrix(l1$alpha_active_path$detach()$cpu()) > 0.5
    l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu()) > 0.5
    out_act <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
    d1 <- nrow(l1_act); d2 <- nrow(l2_act)
    reach1 <- l1_act[, seq_len(p_eff), drop = FALSE]
    reach2 <- ((l2_act[, seq_len(d1), drop = FALSE] %*% reach1) +
               l2_act[, (d1 + 1L):(d1 + p_eff), drop = FALSE]) > 0
    v_sym <- which(as.numeric((out_act[1L, seq_len(d2), drop = FALSE] %*% reach2) +
                              out_act[1L, (d2 + 1L):(d2 + p_eff), drop = FALSE]) > 0)

    clog_rows <- which(l1$act_vec == "clog")
    exp_rows <- which(l2$act_vec == "exp")
    c1 <- clog_rows[1L]; c2 <- clog_rows[2L]
    other_clog_cols <- setdiff(clog_rows, c(c1, c2))
    active_exp_rows <- intersect(exp_rows, which(out_act[1L, seq_len(d2)] > 0.5))
    exact_exp_hits <- active_exp_rows[vapply(active_exp_rows, function(r) {
      l2_act[r, c1] && l2_act[r, c2] && sum(l2_act[r, -c(c1, c2)]) == 0L
    }, logical(1))]
    co_included <- identical(v_sym, c(1L, 2L)) && length(exact_exp_hits) >= 1L

    out_w_abs <- abs(as.numeric(as.matrix(model$out_layer$weight_mean$detach()$cpu())[1L, seq_len(d2)]))
    exp_err <- if (length(active_exp_rows) > 0L) {
      r_active <- active_exp_rows[which.max(out_w_abs[active_exp_rows])]
      w_mat <- as.matrix(l2$weight_mean$detach()$cpu())
      w1 <- if (l2_act[r_active, c1]) w_mat[r_active, c1] else 0.0
      w2 <- if (l2_act[r_active, c2]) w_mat[r_active, c2] else 0.0
      w_other <- if (length(other_clog_cols) > 0L) {
        ifelse(l2_act[r_active, other_clog_cols], w_mat[r_active, other_clog_cols], 0.0)
      } else {
        numeric(0)
      }
      abs(w1 - 1.0 / 3.0) + abs(w2 - 2.0 / 3.0) + sum(abs(w_other))
    } else {
      1.0
    }

    tol_law <- if (benchmark == "kepler") 1e-3 else 1e-2
    var_tpr <- mean(c(1L, 2L) %in% v_sym)
    var_fpr <- mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_sym)
    support_rec <- as.integer(co_included)
    exact_rec <- as.integer(co_included && is.finite(exp_err) && exp_err < tol_law)
    strict_ex <- NA_integer_
    func_ex <- NA_integer_
    clean_r2 <- NA_real_
    test_rmse <- sqrt(mean((pred - dat$y_test)^2))
    sst <- sum((dat$y_test - mean(dat$y_test))^2)
    test_r2 <- if (sst <= 0) 0.0 else 1.0 - sum((dat$y_test - pred)^2) / sst
    n_terms <- length(setdiff(names(sym$basis_terms), "(Intercept)"))
    f_str <- sym$formula_str
  } else if (benchmark == "friedman_3layer") {
    f_str <- sym$formula_str
    ev <- evaluate_friedman_symbolic(f_str, pred, dat$x_test)
    var_tpr <- ev$var_tpr
    var_fpr <- ev$var_fpr
    support_rec <- ev$support_recovery
    strict_ex <- ev$strict_exact
    func_ex <- ev$functional_exact
    exact_rec <- strict_ex
    clean_r2 <- ev$clean_r2
    test_rmse <- sqrt(mean((pred - dat$y_test)^2))
    sst <- sum((dat$y_test - mean(dat$y_test))^2)
    test_r2 <- if (sst <= 0) 0.0 else 1.0 - sum((dat$y_test - pred)^2) / sst
    n_terms <- length(setdiff(names(sym$basis_terms), "(Intercept)"))
    exp_err <- NA_real_
  } else if (benchmark == "sindy_3d") {
    S_hat <- lapply(1:3, function(r) extract_vars_from_formula(sym$formula_str[r], p = p_eff))
    true_S <- dat$true_support
    tp <- 0L; fp <- 0L
    for (r in 1:3) {
      s_r <- sort(unique(as.integer(S_hat[[r]])))
      tp <- tp + sum(s_r %in% true_S[[r]])
      fp <- fp + sum(!(s_r %in% true_S[[r]]))
    }
    var_tpr <- tp / 7.0
    var_fpr <- fp / 11.0
    support_rec <- as.integer(tp == 7L && fp == 0L)
    r2_clean_vec <- vapply(1:3, function(r) {
      denom <- sum((dat$y_clean_test[, r] - mean(dat$y_clean_test[, r]))^2)
      val <- if (denom <= 0) 0.0 else 1.0 - sum((dat$y_clean_test[, r] - pred[, r])^2) / denom
      if (!is.finite(val)) -Inf else val
    }, numeric(1))
    clean_r2 <- min(r2_clean_vec)
    exact_rec <- as.integer(support_rec == 1L && all(r2_clean_vec > 0.9985))
    strict_ex <- NA_integer_
    func_ex <- NA_integer_
    test_rmse <- sqrt(mean((pred - dat$y_test)^2))
    r2_obs_vec <- vapply(1:3, function(r) {
      denom <- sum((dat$y_test[, r] - mean(dat$y_test[, r]))^2)
      val <- if (denom <= 0) 0.0 else 1.0 - sum((dat$y_test[, r] - pred[, r])^2) / denom
      if (!is.finite(val)) 0.0 else val
    }, numeric(1))
    test_r2 <- mean(r2_obs_vec)
    n_terms <- sum(vapply(sym$basis_terms, function(bt) {
      length(setdiff(names(bt), "(Intercept)"))
    }, integer(1)))
    f_str <- paste(sym$formula_str, collapse = " || ")
    exp_err <- NA_real_
  } else {
    stop("Unknown benchmark: ", benchmark)
  }

  list(
    edges = nrow(sym$active_paths_df),
    terms = as.integer(n_terms),
    active_exp = count_active_exp_l2(model),
    var_tpr = var_tpr,
    var_fpr = var_fpr,
    support_recovery = support_rec,
    exact_recovery = exact_rec,
    strict_exact = strict_ex,
    functional_exact = func_ex,
    clean_r2 = clean_r2,
    exp_err = exp_err,
    test_rmse = test_rmse,
    test_r2 = test_r2,
    formula = f_str
  )
}

compute_hidden_reachability <- function(model, p_eff) {
  n_hid <- length(model$layers$children)
  reach <- vector("list", n_hid)
  for (l_idx in seq_len(n_hid)) {
    act_l <- as.matrix(model$layers$children[[l_idx]]$alpha_active_path$detach()$cpu()) > 0.5
    if (l_idx == 1L) {
      reach[[l_idx]] <- act_l[, seq_len(p_eff), drop = FALSE]
    } else {
      n_prev <- nrow(reach[[l_idx - 1L]])
      reach[[l_idx]] <- ((act_l[, seq_len(n_prev), drop = FALSE] %*% reach[[l_idx - 1L]]) +
                         act_l[, (n_prev + 1L):(n_prev + p_eff), drop = FALSE]) > 0
    }
  }
  reach
}

compute_beta_ci95_cov <- function(model, benchmark, dat, post_eval) {
  rp <- model$readout_posterior
  if (is.null(rp) || is.null(rp$equations) || benchmark == "kepler_real") {
    return(NA_real_)
  }
  p_eff <- ncol(dat$x_train)
  n_hid <- length(model$layers$children)
  n_last <- as.integer(model$layers$children[[n_hid]]$out_features)
  reach <- compute_hidden_reachability(model, p_eff)
  R_last <- reach[[n_hid]]

  check_ci <- function(eq_df, col_i, target_val) {
    idx <- which(eq_df$col_idx == col_i)
    if (length(idx) != 1L) return(NA_real_)
    lo <- as.numeric(eq_df$ci_low[idx])
    hi <- as.numeric(eq_df$ci_high[idx])
    if (!is.finite(lo) || !is.finite(hi)) return(NA_real_)
    as.numeric(lo <= target_val && target_val <= hi)
  }

  if (benchmark == "kepler") {
    if (!identical(as.integer(post_eval$exact_recovery), 1L)) return(NA_real_)
    eq1 <- rp$equations[[1L]]
    l2 <- model$layers$children[[2L]]
    exp_rows <- which(l2$act_vec == "exp")
    act_exp <- intersect(exp_rows, eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last])
    if (length(act_exp) != 1L) return(NA_real_)
    b_exp <- as.numeric(l2$bias_mean[act_exp[1L]]$detach()$cpu())
    if (!is.finite(b_exp) || abs(b_exp) >= 1e-6) return(NA_real_)
    return(check_ci(eq1, act_exp[1L], 1.0))
  }

  if (benchmark == "friedman_3layer") {
    if (!identical(as.integer(post_eval$support_recovery), 1L)) return(NA_real_)
    eq1 <- rp$equations[[1L]]
    hid_cols <- eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last]
    hid_vars <- if (length(hid_cols) > 0L) which(colSums(R_last[hid_cols, , drop = FALSE]) > 0) else integer(0)
    hits <- numeric(0)
    for (pair in list(c(4L, 10.0), c(5L, 5.0))) {
      v <- as.integer(pair[1L]); tv <- pair[2L]
      if (!(v %in% hid_vars)) {
        hc <- check_ci(eq1, n_last + v, tv)
        if (is.finite(hc)) hits <- c(hits, hc)
      }
    }
    return(if (length(hits) > 0L) mean(hits) else NA_real_)
  }

  if (benchmark == "sindy_3d") {
    if (!identical(as.integer(post_eval$exact_recovery), 1L)) return(NA_real_)
    hits <- numeric(0)
    l2 <- model$layers$children[[2L]]
    d1 <- as.integer(model$layers$children[[1L]]$out_features)
    l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu()) > 0.5
    l2_w <- as.matrix(l2$weight_mean$detach()$cpu())
    l2_b <- as.numeric(l2$bias_mean$detach()$cpu())

    # Eq 1: dx1 = -x2 - x3 + 1.5*sin(x1)
    eq1 <- rp$equations[[1L]]
    hid1 <- eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last]
    hid_vars1 <- if (length(hid1) > 0L) which(colSums(R_last[hid1, , drop = FALSE]) > 0) else integer(0)
    if (!(2L %in% hid_vars1)) {
      hc <- check_ci(eq1, n_last + 2L, -1.0)
      if (is.finite(hc)) hits <- c(hits, hc)
    }
    if (!(3L %in% hid_vars1)) {
      hc <- check_ci(eq1, n_last + 3L, -1.0)
      if (is.finite(hc)) hits <- c(hits, hc)
    }
    sin_rows_eq1 <- hid1[l2$act_vec[hid1] == "sin"]
    if (length(sin_rows_eq1) == 1L) {
      rs <- sin_rows_eq1[1L]
      ac_s <- which(l2_act[rs, ])
      if (length(ac_s) == 1L && ac_s[1L] == (d1 + 1L) && abs(l2_b[rs]) < 1e-5) {
        ws <- l2_w[rs, ac_s[1L]]
        if (abs(abs(ws) - 1.0) < 1e-3) {
          hc <- check_ci(eq1, rs, sign(ws) * 1.5)
          if (is.finite(hc)) hits <- c(hits, hc)
        }
      }
    }

    # Eq 2: dx2 = x1 + 0.2*x2
    eq2 <- rp$equations[[2L]]
    hid2 <- eq2$col_idx[eq2$col_idx > 0L & eq2$col_idx <= n_last]
    hid_vars2 <- if (length(hid2) > 0L) which(colSums(R_last[hid2, , drop = FALSE]) > 0) else integer(0)
    if (!(1L %in% hid_vars2)) {
      hc <- check_ci(eq2, n_last + 1L, 1.0)
      if (is.finite(hc)) hits <- c(hits, hc)
    }
    if (!(2L %in% hid_vars2)) {
      hc <- check_ci(eq2, n_last + 2L, 0.2)
      if (is.finite(hc)) hits <- c(hits, hc)
    }
    return(if (length(hits) > 0L) mean(hits) else NA_real_)
  }

  NA_real_
}

compute_uq_metrics <- function(model, benchmark, dat, x_te_t, post_eval) {
  rp <- model$readout_posterior
  if (is.null(rp) || is.null(rp$cov_info)) {
    stop("readout_posterior$cov_info is missing")
  }
  cov_info <- rp$cov_info
  q_out <- length(cov_info)
  torch::with_no_grad({
    F_te <- as.matrix(extract_mpm_features(model, x_te_t)$detach()$cpu())
  })
  y_te_mat <- if (q_out == 1L) matrix(as.numeric(dat$y_test), ncol = 1L) else as.matrix(dat$y_test)
  f_true_mat <- if (benchmark == "kepler") {
    matrix((dat$x_test[, 1]^(1.0 / 3.0)) * (dat$x_test[, 2]^(2.0 / 3.0)), ncol = 1L)
  } else if (benchmark == "friedman_3layer") {
    matrix(
      10.0 * sin(pi * dat$x_test[, 1] * dat$x_test[, 2]) +
        20.0 * (dat$x_test[, 3] - 0.5)^2 +
        10.0 * dat$x_test[, 4] +
        5.0 * dat$x_test[, 5],
      ncol = 1L
    )
  } else if (benchmark == "sindy_3d") {
    as.matrix(dat$y_clean_test)
  } else {
    NULL
  }

  cov_vec <- numeric(q_out)
  wid_vec <- numeric(q_out)
  nll_vec <- numeric(q_out)
  mcov_vec <- rep(NA_real_, q_out)
  mwid_vec <- rep(NA_real_, q_out)
  sig_vec <- numeric(q_out)

  for (r in seq_len(q_out)) {
    ci <- cov_info[[r]]
    X_te_r <- if (length(ci$act_cols) > 0L) F_te[, ci$act_cols, drop = FALSE] else matrix(nrow = nrow(F_te), ncol = 0L)
    if (isTRUE(ci$use_int)) X_te_r <- cbind(1.0, X_te_r)
    mu_r <- as.numeric(X_te_r %*% ci$beta)
    lev_r <- pmax(0.0, rowSums((X_te_r %*% ci$V_mat) * X_te_r))
    s2_r <- ci$sigma2_hat
    df_r <- ci$df
    t_crit <- stats::qt(0.975, df = df_r)

    s_pred <- sqrt(pmax(s2_r * (1.0 + lev_r), 1e-24))
    y_r <- y_te_mat[, r]
    cov_vec[r] <- mean(abs(y_r - mu_r) <= t_crit * s_pred)
    wid_vec[r] <- mean(2.0 * t_crit * s_pred)
    nll_vec[r] <- mean(-stats::dt((y_r - mu_r) / s_pred, df = df_r, log = TRUE) + log(s_pred))
    sig_vec[r] <- ci$sigma_eps

    if (!is.null(f_true_mat)) {
      s_mean <- sqrt(pmax(s2_r * lev_r, 1e-24))
      mcov_vec[r] <- mean(abs(f_true_mat[, r] - mu_r) <= t_crit * s_mean)
      mwid_vec[r] <- mean(2.0 * t_crit * s_mean)
    }
  }

  list(
    pi95_cov = mean(cov_vec),
    pi95_cov_q1 = if (q_out == 3L) cov_vec[1L] else NA_real_,
    pi95_cov_q2 = if (q_out == 3L) cov_vec[2L] else NA_real_,
    pi95_cov_q3 = if (q_out == 3L) cov_vec[3L] else NA_real_,
    pi95_width = mean(wid_vec),
    test_nll = mean(nll_vec),
    ci95_mean_cov = if (!is.null(f_true_mat)) mean(mcov_vec) else NA_real_,
    ci95_mean_width = if (!is.null(f_true_mat)) mean(mwid_vec) else NA_real_,
    sigma_hat_post = mean(sig_vec),
    beta_ci95_cov = compute_beta_ci95_cov(model, benchmark, dat, post_eval)
  )
}

compute_conditional_posterior_uq <- function(model, benchmark, dat, x_te_t, post_eval, n_draws = 2000L) {
  cp <- model$conditional_posterior
  if (is.null(cp) || is.null(cp$sample_fn)) {
    stop("model$conditional_posterior$sample_fn is missing")
  }
  pmap <- cp$param_map
  k_free <- as.integer(cp$k_free)
  q_out <- as.integer(model$sizes[length(model$sizes)])
  n_te <- nrow(dat$x_test)
  y_te_mat <- if (q_out == 1L) matrix(as.numeric(dat$y_test), ncol = 1L) else as.matrix(dat$y_test)

  f_true_mat <- if (benchmark == "kepler") {
    matrix((dat$x_test[, 1]^(1.0 / 3.0)) * (dat$x_test[, 2]^(2.0 / 3.0)), ncol = 1L)
  } else if (benchmark == "friedman_3layer") {
    matrix(
      10.0 * sin(pi * dat$x_test[, 1] * dat$x_test[, 2]) +
        20.0 * (dat$x_test[, 3] - 0.5)^2 +
        10.0 * dat$x_test[, 4] +
        5.0 * dat$x_test[, 5],
      ncol = 1L
    )
  } else if (benchmark == "sindy_3d") {
    as.matrix(dat$y_clean_test)
  } else {
    NULL
  }

  draws <- cp$sample_fn(n_draws)
  theta_all <- draws$theta
  sig2_all <- draws$sigma2

  F_draws <- array(0.0, dim = c(n_draws, n_te, q_out))
  torch::with_no_grad({
    if (k_free == 0L) {
      f0 <- as.matrix(forward_symbolic_mpm_functional(model, x_te_t, NULL, pmap)$cpu())
      for (s in seq_len(n_draws)) {
        F_draws[s, , ] <- f0
      }
    } else {
      chunk_sz <- 250L
      starts <- seq.int(1L, n_draws, by = chunk_sz)
      for (st in starts) {
        en <- min(n_draws, st + chunk_sz - 1L)
        th_t <- torch::torch_tensor(theta_all[st:en, , drop = FALSE], dtype = torch::torch_float32(), device = pmap$device)
        out_c <- forward_symbolic_mpm_functional(model, x_te_t, th_t, pmap)
        F_draws[st:en, , ] <- as.array(out_c$cpu())
      }
    }
  })

  F_bar <- matrix(0.0, nrow = n_te, ncol = q_out)
  cov_vec <- numeric(q_out)
  wid_vec <- numeric(q_out)
  nll_vec <- numeric(q_out)
  mcov_vec <- rep(NA_real_, q_out)
  mwid_vec <- rep(NA_real_, q_out)
  sig_hat_vec <- numeric(q_out)

  for (r in seq_len(q_out)) {
    F_r <- matrix(F_draws[, , r], nrow = n_draws, ncol = n_te)
    F_bar[, r] <- colMeans(F_r)

    sig2_draws <- pmax(as.numeric(sig2_all[, r]), 1e-24)
    sig_draws <- sqrt(sig2_draws)
    sig_hat_vec[r] <- sqrt(cp$invgamma_b[r] / pmax(cp$invgamma_a[r] - 1.0, 1e-6))

    eps_mat <- matrix(stats::rnorm(n_draws * n_te), nrow = n_draws, ncol = n_te)
    Y_pred_r <- F_r + sweep(eps_mat, 1L, sig_draws, `*`)
    pi_q <- apply(Y_pred_r, 2L, stats::quantile, probs = c(0.025, 0.975), names = FALSE)
    y_obs_r <- y_te_mat[, r]
    cov_vec[r] <- mean(y_obs_r >= pi_q[1L, ] & y_obs_r <= pi_q[2L, ])
    wid_vec[r] <- mean(pi_q[2L, ] - pi_q[1L, ])

    sig2_mat <- matrix(sig2_draws, nrow = n_draws, ncol = n_te)
    y_mat <- matrix(y_obs_r, nrow = n_draws, ncol = n_te, byrow = TRUE)
    log_dens <- -0.5 * (log(2.0 * pi) + log(sig2_mat) + (y_mat - F_r)^2 / sig2_mat)
    m_col <- apply(log_dens, 2L, max)
    lppd_i <- m_col + log(colMeans(exp(sweep(log_dens, 2L, m_col, `-`))))
    nll_vec[r] <- mean(-lppd_i)

    if (!is.null(f_true_mat)) {
      ci_q <- apply(F_r, 2L, stats::quantile, probs = c(0.025, 0.975), names = FALSE)
      ft_r <- f_true_mat[, r]
      mcov_vec[r] <- mean(ft_r >= ci_q[1L, ] & ft_r <= ci_q[2L, ])
      mwid_vec[r] <- mean(ci_q[2L, ] - ci_q[1L, ])
    }
  }

  vi_test_rmse <- sqrt(mean((F_bar - y_te_mat)^2))

  vi_beta_cov <- NA_real_
  rp <- model$readout_posterior
  if (!is.null(rp) && !is.null(rp$equations) && benchmark != "kepler_real" && k_free > 0L) {
    p_eff <- ncol(dat$x_train)
    n_hid <- length(model$layers$children)
    out_layer_idx <- n_hid + 1L
    n_last <- as.integer(model$layers$children[[n_hid]]$out_features)
    reach <- compute_hidden_reachability(model, p_eff)
    R_last <- reach[[n_hid]]
    meta <- pmap$meta

    check_vi_ci <- function(r_out, c_in, target_val) {
      idx <- which(meta$layer == out_layer_idx & meta$kind == "weight" & meta$row == r_out & meta$col == c_in)
      if (length(idx) != 1L) return(NA_real_)
      fi <- meta$flat_idx[idx]
      b_vec <- theta_all[, fi]
      qs <- stats::quantile(b_vec, probs = c(0.025, 0.975), names = FALSE)
      if (!all(is.finite(qs))) return(NA_real_)
      as.numeric(qs[1L] <= target_val && target_val <= qs[2L])
    }

    if (benchmark == "kepler" && identical(as.integer(post_eval$exact_recovery), 1L)) {
      eq1 <- rp$equations[[1L]]
      l2 <- model$layers$children[[2L]]
      exp_rows <- which(l2$act_vec == "exp")
      act_exp <- intersect(exp_rows, eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last])
      if (length(act_exp) == 1L) {
        b_exp <- as.numeric(l2$bias_mean[act_exp[1L]]$detach()$cpu())
        if (is.finite(b_exp) && abs(b_exp) < 1e-6) {
          vi_beta_cov <- check_vi_ci(1L, act_exp[1L], 1.0)
        }
      }
    } else if (benchmark == "friedman_3layer" && identical(as.integer(post_eval$support_recovery), 1L)) {
      eq1 <- rp$equations[[1L]]
      hid_cols <- eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last]
      hid_vars <- if (length(hid_cols) > 0L) which(colSums(R_last[hid_cols, , drop = FALSE]) > 0) else integer(0)
      hits <- numeric(0)
      for (pair in list(c(4L, 10.0), c(5L, 5.0))) {
        v <- as.integer(pair[1L]); tv <- pair[2L]
        if (!(v %in% hid_vars)) {
          hc <- check_vi_ci(1L, n_last + v, tv)
          if (is.finite(hc)) hits <- c(hits, hc)
        }
      }
      if (length(hits) > 0L) vi_beta_cov <- mean(hits)
    } else if (benchmark == "sindy_3d" && identical(as.integer(post_eval$exact_recovery), 1L)) {
      hits <- numeric(0)
      l2 <- model$layers$children[[2L]]
      d1 <- as.integer(model$layers$children[[1L]]$out_features)
      l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu()) > 0.5
      l2_w <- as.matrix(l2$weight_mean$detach()$cpu())
      l2_b <- as.numeric(l2$bias_mean$detach()$cpu())

      eq1 <- rp$equations[[1L]]
      hid1 <- eq1$col_idx[eq1$col_idx > 0L & eq1$col_idx <= n_last]
      hid_vars1 <- if (length(hid1) > 0L) which(colSums(R_last[hid1, , drop = FALSE]) > 0) else integer(0)
      if (!(2L %in% hid_vars1)) {
        hc <- check_vi_ci(1L, n_last + 2L, -1.0)
        if (is.finite(hc)) hits <- c(hits, hc)
      }
      if (!(3L %in% hid_vars1)) {
        hc <- check_vi_ci(1L, n_last + 3L, -1.0)
        if (is.finite(hc)) hits <- c(hits, hc)
      }
      sin_rows_eq1 <- hid1[l2$act_vec[hid1] == "sin"]
      if (length(sin_rows_eq1) == 1L) {
        rs <- sin_rows_eq1[1L]
        ac_s <- which(l2_act[rs, ])
        if (length(ac_s) == 1L && ac_s[1L] == (d1 + 1L) && abs(l2_b[rs]) < 1e-5) {
          ws <- l2_w[rs, ac_s[1L]]
          if (abs(abs(ws) - 1.0) < 1e-3) {
            hc <- check_vi_ci(1L, rs, sign(ws) * 1.5)
            if (is.finite(hc)) hits <- c(hits, hc)
          }
        }
      }

      eq2 <- rp$equations[[2L]]
      hid2 <- eq2$col_idx[eq2$col_idx > 0L & eq2$col_idx <= n_last]
      hid_vars2 <- if (length(hid2) > 0L) which(colSums(R_last[hid2, , drop = FALSE]) > 0) else integer(0)
      if (!(1L %in% hid_vars2)) {
        hc <- check_vi_ci(2L, n_last + 1L, 1.0)
        if (is.finite(hc)) hits <- c(hits, hc)
      }
      if (!(2L %in% hid_vars2)) {
        hc <- check_vi_ci(2L, n_last + 2L, 0.2)
        if (is.finite(hc)) hits <- c(hits, hc)
      }
      if (length(hits) > 0L) vi_beta_cov <- mean(hits)
    }
  }

  list(
    k_free = k_free,
    test_rmse_vi = vi_test_rmse,
    pi95_cov = mean(cov_vec),
    pi95_cov_q1 = if (q_out == 3L) cov_vec[1L] else NA_real_,
    pi95_cov_q2 = if (q_out == 3L) cov_vec[2L] else NA_real_,
    pi95_cov_q3 = if (q_out == 3L) cov_vec[3L] else NA_real_,
    pi95_width = mean(wid_vec),
    test_nll = mean(nll_vec),
    ci95_mean_cov = if (!is.null(f_true_mat)) mean(mcov_vec) else NA_real_,
    ci95_mean_width = if (!is.null(f_true_mat)) mean(mwid_vec) else NA_real_,
    sigma_hat_post = mean(sig_hat_vec),
    beta_ci95_cov = vi_beta_cov
  )
}

run_option_a_final_seed <- function(benchmark,
                                    seed,
                                    git_sha = "UNCOMMITTED",
                                    std_val = 5.0,
                                    lambda_lr_mult = 2.5,
                                    post_uq_method = "fullcov_vi") {
  spec <- get_c0_benchmark_spec(benchmark = benchmark, seed = seed, std_val = std_val)
  dat <- spec$dat

  x_tr_t <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = "cpu")
  y_tr_t <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = "cpu")
  x_te_t <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = "cpu")
  train_dl <- torch::dataloader(
    torch::tensor_dataset(x_tr_t, y_tr_t),
    batch_size = min(128L, nrow(dat$x_train)),
    shuffle = TRUE
  )

  t0 <- proc.time()[[3]]
  ms <- fit_symbolic_lbbnn_multistart(
    model_factory = spec$model_factory,
    epochs = 600L,
    lr = 0.02,
    lambda_lr_mult = lambda_lr_mult,
    lr_schedule = "cosine",
    train_dl = train_dl,
    device = "cpu",
    n_restarts = 3L,
    seed = seed,
    kl_warmup_frac = 0.30,
    burnin_frac = 0.00,
    elbo_mc_draws = 20L,
    select_by = "stage2_laplace",
    debias_epochs = 150L,
    prior_sd_post = std_val,
    snap_rationals = TRUE,
    var_mode = "jeffreys_profile",
    post_mode = "unified_laplace_prune",
    post_uq_method = post_uq_method,
    verbose = FALSE
  )
  sec_elapsed <- proc.time()[[3]] - t0
  model <- ms$model
  nested_post <- isTRUE(verify_strict_mpm_nesting(model))

  # 1. Final Post-Snap Evaluation & Held-Out UQ Audit (Conditional Posterior + Legacy Student-t)
  post_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)
  uq_ll <- compute_uq_metrics(model, benchmark, dat, x_te_t, post_eval)
  if (!is.null(model$conditional_posterior) && !identical(post_uq_method, "none")) {
    t_uq0 <- proc.time()[[3]]
    uq <- compute_conditional_posterior_uq(model, benchmark, dat, x_te_t, post_eval, n_draws = 2000L)
    vi_post_sec <- as.numeric(model$conditional_posterior$fit_sec) + (proc.time()[[3]] - t_uq0)
  } else {
    uq <- c(list(k_free = NA_integer_, test_rmse_vi = post_eval$test_rmse), uq_ll)
    vi_post_sec <- 0.0
  }

  # 2. Pre-Snap Evaluation (Pruned, Before Farey Snapping)
  stopifnot(!is.null(model$presnap_state))
  restore_mpm_state(model, model$presnap_state)
  clear_snapped_rationals(model)
  nested_pre <- isTRUE(verify_strict_mpm_nesting(model))
  pre_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)

  # 3. Stage-1 Raw MPM Evaluation (Using raw_mpm_snapshot directly;
  # notice Stage 1 RawMPM ablation uses select_by = "stage1_elbo" while this logs
  # the raw MPM of the Stage-2 winning restart)
  stopifnot(!is.null(model$raw_mpm_snapshot))
  restore_mpm_state(model, model$raw_mpm_snapshot)
  clear_snapped_rationals(model)
  model$set_debias_mode(FALSE, deterministic_mpm = TRUE)
  raw_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)

  data.frame(
    benchmark = benchmark,
    seed = as.integer(seed),
    config_id = "C0",
    git_sha = as.character(git_sha),
    best_restart = as.integer(ms$best_restart),
    k_free = as.integer(uq$k_free),
    raw_edges = as.integer(raw_eval$edges),
    raw_terms = as.integer(raw_eval$terms),
    raw_exp_n = as.integer(raw_eval$active_exp),
    raw_var_tpr = as.numeric(raw_eval$var_tpr),
    raw_var_fpr = as.numeric(raw_eval$var_fpr),
    pre_edges = as.integer(pre_eval$edges),
    pre_terms = as.integer(pre_eval$terms),
    pre_active_exp = as.integer(pre_eval$active_exp),
    pre_var_tpr = as.numeric(pre_eval$var_tpr),
    pre_var_fpr = as.numeric(pre_eval$var_fpr),
    pre_support_recovery = as.integer(pre_eval$support_recovery),
    edges = as.integer(post_eval$edges),
    terms = as.integer(post_eval$terms),
    active_exp = as.integer(post_eval$active_exp),
    nested_ok = isTRUE(nested_post && nested_pre),
    var_tpr = as.numeric(post_eval$var_tpr),
    var_fpr = as.numeric(post_eval$var_fpr),
    support_recovery = as.integer(post_eval$support_recovery),
    exact_pre = as.integer(pre_eval$exact_recovery),
    exact_post = as.integer(post_eval$exact_recovery),
    strict_exact_pre = as.integer(pre_eval$strict_exact),
    strict_exact_post = as.integer(post_eval$strict_exact),
    functional_exact_pre = as.integer(pre_eval$functional_exact),
    functional_exact_post = as.integer(post_eval$functional_exact),
    clean_r2_pre = as.numeric(pre_eval$clean_r2),
    clean_r2_post = as.numeric(post_eval$clean_r2),
    exp_err_pre = as.numeric(pre_eval$exp_err),
    exp_err_post = as.numeric(post_eval$exp_err),
    test_rmse_pre = as.numeric(pre_eval$test_rmse),
    test_rmse_post = as.numeric(post_eval$test_rmse),
    test_rmse_vi = as.numeric(uq$test_rmse_vi),
    test_r2_pre = as.numeric(pre_eval$test_r2),
    test_r2_post = as.numeric(post_eval$test_r2),
    pi95_cov = as.numeric(uq$pi95_cov),
    pi95_cov_q1 = as.numeric(uq$pi95_cov_q1),
    pi95_cov_q2 = as.numeric(uq$pi95_cov_q2),
    pi95_cov_q3 = as.numeric(uq$pi95_cov_q3),
    pi95_width = as.numeric(uq$pi95_width),
    test_nll = as.numeric(uq$test_nll),
    ci95_mean_cov = as.numeric(uq$ci95_mean_cov),
    ci95_mean_width = as.numeric(uq$ci95_mean_width),
    sigma_hat_post = as.numeric(uq$sigma_hat_post),
    beta_ci95_cov = as.numeric(uq$beta_ci95_cov),
    ll_pi95_cov = as.numeric(uq_ll$pi95_cov),
    ll_ci95_mean_cov = as.numeric(uq_ll$ci95_mean_cov),
    ll_test_nll = as.numeric(uq_ll$test_nll),
    vi_post_sec = round(vi_post_sec, 2),
    sec = round(sec_elapsed, 2),
    formula_pre = as.character(pre_eval$formula),
    formula_post = as.character(post_eval$formula),
    stringsAsFactors = FALSE
  )
}

run_final_wave_seeds <- function(benchmark,
                                 seeds_vec,
                                 csv_path,
                                 git_sha = "UNCOMMITTED",
                                 n_workers = 5L,
                                 wave_size = 5L,
                                 std_val = 5.0,
                                 lambda_lr_mult = 2.5) {
  seeds_vec <- sort(unique(as.integer(seeds_vec)))
  existing_df <- if (file.exists(csv_path)) {
    tryCatch(utils::read.csv(csv_path, stringsAsFactors = FALSE), error = function(e) NULL)
  } else {
    NULL
  }

  wave_starts <- seq.int(1L, length(seeds_vec), by = as.integer(wave_size))
  for (wi in seq_along(wave_starts)) {
    w_s <- wave_starts[wi]
    w_e <- min(length(seeds_vec), w_s + as.integer(wave_size) - 1L)
    w_seeds <- seeds_vec[w_s:w_e]

    done_seeds <- integer(0)
    if (!is.null(existing_df) && nrow(existing_df) > 0L) {
      sub_done <- existing_df[
        existing_df$benchmark == benchmark &
          !is.na(existing_df$nested_ok) & as.logical(existing_df$nested_ok) &
          is.finite(existing_df$test_rmse_post) &
          is.finite(existing_df$pi95_cov),
        ,
        drop = FALSE
      ]
      done_seeds <- as.integer(sub_done$seed)
    }
    todo_seeds <- setdiff(w_seeds, done_seeds)
    if (length(todo_seeds) == 0L) {
      next
    }

    t_w <- proc.time()[[3]]
    cl <- parallel::makePSOCKcluster(min(as.integer(n_workers), length(todo_seeds)))
    res_list <- tryCatch({
      parallel::clusterEvalQ(cl, {
        Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")
        suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
        torch::torch_set_num_threads(1L)
        source("inst/benchmarks/bench_kepler.R", local = FALSE)
        source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
        source("inst/scripts/option_a_final_helpers.R", local = FALSE)
        TRUE
      })
      parallel::parLapplyLB(
        cl, todo_seeds,
        function(s_val, bm, gsha, sv, lrm) {
          last_err <- NULL
          for (att in 1:2) {
            gc(verbose = FALSE)
            out_att <- tryCatch(
              run_option_a_final_seed(
                benchmark = bm, seed = s_val, git_sha = gsha,
                std_val = sv, lambda_lr_mult = lrm
              ),
              error = function(e) e
            )
            if (!inherits(out_att, "error")) return(out_att)
            last_err <- out_att
          }
          stop(last_err)
        },
        bm = benchmark, gsha = git_sha, sv = std_val, lrm = lambda_lr_mult
      )
    }, finally = {
      try(parallel::stopCluster(cl), silent = TRUE)
      gc(verbose = FALSE)
    })

    wave_df <- do.call(rbind, res_list)
    stopifnot(all(as.logical(wave_df$nested_ok)))
    if (!is.null(existing_df) && nrow(existing_df) > 0L) {
      keep_old <- !(existing_df$benchmark == benchmark & existing_df$seed %in% wave_df$seed)
      existing_df <- rbind(existing_df[keep_old, , drop = FALSE], wave_df)
    } else {
      existing_df <- wave_df
    }
    existing_df <- existing_df[order(existing_df$benchmark, existing_df$seed), , drop = FALSE]
    write_csv_atomic(existing_df, csv_path)

    sub_bm <- existing_df[existing_df$benchmark == benchmark, , drop = FALSE]
    message(sprintf(
      "[%s | wave %d/%d] done seeds=%s in %.1fs (cum %d/%d | supp=%.2f | ex_post=%.2f | pi95=%.3f | rmse=%.4f)",
      benchmark, wi, length(wave_starts),
      paste(todo_seeds, collapse = ","), proc.time()[[3]] - t_w,
      nrow(sub_bm), length(seeds_vec),
      mean(sub_bm$support_recovery), mean(sub_bm$exact_post),
      mean(sub_bm$pi95_cov), mean(sub_bm$test_rmse_post)
    ))
    flush.console()
  }
  existing_df
}
