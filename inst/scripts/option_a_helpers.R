# ==============================================================================
# inst/scripts/option_a_helpers.R
# Shared helpers for Option A self-refinement gate (seeds 1:5) and
# 100-seed continuous production runs across:
#   kepler, kepler_real, friedman_3layer, sindy_3d.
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

  # Extract generate_sindy3d_data cleanly from bench_sindy_3d.R without loading FBMS/etc.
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

run_option_a_seed <- function(benchmark,
                              seed,
                              config_id,
                              burnin_frac,
                              kl_warmup_frac,
                              std_val = 5.0,
                              lambda_lr_mult = 2.5) {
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

  x_tr_t <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = "cpu")
  y_tr_t <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = "cpu")
  x_te_t <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = "cpu")
  train_dl <- torch::dataloader(
    torch::tensor_dataset(x_tr_t, y_tr_t),
    batch_size = min(128L, nrow(dat$x_train)),
    shuffle = TRUE
  )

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

  t0 <- proc.time()[[3]]
  ms <- fit_symbolic_lbbnn_multistart(
    model_factory = model_factory,
    epochs = 600L,
    lr = 0.02,
    lambda_lr_mult = lambda_lr_mult,
    lr_schedule = "cosine",
    train_dl = train_dl,
    device = "cpu",
    n_restarts = 3L,
    seed = seed,
    kl_warmup_frac = kl_warmup_frac,
    burnin_frac = burnin_frac,
    elbo_mc_draws = 20L,
    select_by = "stage2_laplace",
    debias_epochs = 150L,
    prior_sd_post = std_val,
    snap_rationals = TRUE,
    var_mode = "jeffreys_profile",
    post_mode = "unified_laplace_prune",
    verbose = FALSE
  )
  sec_elapsed <- proc.time()[[3]] - t0
  model <- ms$model
  nested_post <- isTRUE(verify_strict_mpm_nesting(model))

  # 1. Post-snap pruned evaluation
  post_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)

  # 2. Pre-snap pruned evaluation
  stopifnot(!is.null(model$presnap_state))
  restore_mpm_state(model, model$presnap_state)
  clear_snapped_rationals(model)
  nested_pre <- isTRUE(verify_strict_mpm_nesting(model))
  pre_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)

  # 3. Stage-1 Raw MPM evaluation
  stopifnot(!is.null(model$raw_mpm_snapshot))
  restore_mpm_state(model, model$raw_mpm_snapshot)
  clear_snapped_rationals(model)
  model$set_debias_mode(FALSE, deterministic_mpm = TRUE)
  raw_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)

  data.frame(
    benchmark = benchmark,
    seed = as.integer(seed),
    config_id = config_id,
    burnin_frac = as.numeric(burnin_frac),
    kl_warmup_frac = as.numeric(kl_warmup_frac),
    std = as.numeric(std_val),
    lambda_lr_mult = as.numeric(lambda_lr_mult),
    best_restart = as.integer(ms$best_restart),
    raw_edges = as.integer(raw_eval$edges),
    raw_terms = as.integer(raw_eval$terms),
    raw_exp_n = as.integer(raw_eval$active_exp),
    raw_var_tpr = as.numeric(raw_eval$var_tpr),
    raw_var_fpr = as.numeric(raw_eval$var_fpr),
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
    test_r2_pre = as.numeric(pre_eval$test_r2),
    test_r2_post = as.numeric(post_eval$test_r2),
    sec = round(sec_elapsed, 2),
    formula_pre = as.character(pre_eval$formula),
    formula_post = as.character(post_eval$formula),
    stringsAsFactors = FALSE
  )
}

run_wave_seeds <- function(benchmark,
                           seeds_vec,
                           config_id,
                           burnin_frac,
                           kl_warmup_frac,
                           csv_path,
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
          existing_df$config_id == config_id &
          !is.na(existing_df$nested_ok) & as.logical(existing_df$nested_ok) &
          is.finite(existing_df$test_rmse_post),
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
        source("inst/scripts/option_a_helpers.R", local = FALSE)
        TRUE
      })
      parallel::parLapplyLB(
        cl, todo_seeds,
        function(s_val, bm, cid, bf, kwf, sv, lrm) {
          last_err <- NULL
          for (att in 1:2) {
            gc(verbose = FALSE)
            out_att <- tryCatch(
              run_option_a_seed(
                benchmark = bm, seed = s_val, config_id = cid,
                burnin_frac = bf, kl_warmup_frac = kwf,
                std_val = sv, lambda_lr_mult = lrm
              ),
              error = function(e) e
            )
            if (!inherits(out_att, "error")) return(out_att)
            last_err <- out_att
          }
          stop(last_err)
        },
        bm = benchmark, cid = config_id, bf = burnin_frac, kwf = kl_warmup_frac,
        sv = std_val, lrm = lambda_lr_mult
      )
    }, finally = {
      try(parallel::stopCluster(cl), silent = TRUE)
      gc(verbose = FALSE)
    })

    wave_df <- do.call(rbind, res_list)
    stopifnot(all(as.logical(wave_df$nested_ok)))
    if (!is.null(existing_df) && nrow(existing_df) > 0L) {
      keep_old <- !(existing_df$benchmark == benchmark & existing_df$config_id == config_id & existing_df$seed %in% wave_df$seed)
      existing_df <- rbind(existing_df[keep_old, , drop = FALSE], wave_df)
    } else {
      existing_df <- wave_df
    }
    existing_df <- existing_df[order(existing_df$benchmark, existing_df$config_id, existing_df$seed), , drop = FALSE]
    write_csv_atomic(existing_df, csv_path)

    sub_bm <- existing_df[existing_df$benchmark == benchmark & existing_df$config_id == config_id, , drop = FALSE]
    message(sprintf(
      "[%s | %s | wave %d/%d] done seeds=%s in %.1fs (cum %d/%d | supp=%.2f | ex_post=%.2f | edges=%.1f | rmse=%.4f)",
      benchmark, config_id, wi, length(wave_starts),
      paste(todo_seeds, collapse = ","), proc.time()[[3]] - t_w,
      nrow(sub_bm), length(seeds_vec),
      mean(sub_bm$support_recovery), mean(sub_bm$exact_post),
      mean(sub_bm$edges), mean(sub_bm$test_rmse_post)
    ))
    flush.console()
  }
  existing_df
}

rescore_c0_from_diagnostics <- function(diag_csv = "results_diagnostics/option_a_5seeds.csv") {
  stopifnot(file.exists(diag_csv))
  source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
  diag <- utils::read.csv(diag_csv, stringsAsFactors = FALSE)
  c0 <- diag[diag$config == "OptionA_LRT_std5", , drop = FALSE]
  stopifnot(nrow(c0) == 20L)

  out_rows <- vector("list", nrow(c0))
  for (i in seq_len(nrow(c0))) {
    r <- c0[i, , drop = FALSE]
    bm <- r$benchmark
    s <- as.integer(r$seed)
    st_pre <- NA_integer_; st_post <- NA_integer_
    fn_pre <- NA_integer_; fn_post <- NA_integer_
    cr2_pre <- NA_real_; cr2_post <- NA_real_
    ex_pre <- as.integer(r$exact_recovery_pre)
    ex_post <- as.integer(r$exact_recovery_post)

    if (bm == "friedman_3layer") {
      dat <- generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = s)
      df_te <- as.data.frame(dat$x_test)
      p_pre <- tryCatch(as.numeric(eval(parse(text = r$formula_pre), envir = df_te)), error = function(e) rep(NA_real_, nrow(df_te)))
      p_post <- tryCatch(as.numeric(eval(parse(text = r$formula_post), envir = df_te)), error = function(e) rep(NA_real_, nrow(df_te)))
      ev_pre <- evaluate_friedman_symbolic(r$formula_pre, p_pre, dat$x_test)
      ev_post <- evaluate_friedman_symbolic(r$formula_post, p_post, dat$x_test)
      st_pre <- ev_pre$strict_exact
      st_post <- ev_post$strict_exact
      fn_pre <- ev_pre$functional_exact
      fn_post <- ev_post$functional_exact
      cr2_pre <- ev_pre$clean_r2
      cr2_post <- ev_post$clean_r2
      ex_pre <- st_pre
      ex_post <- st_post
    } else if (bm == "sindy_3d") {
      ds <- generate_sindy3d_data(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = s)
      df_te <- as.data.frame(ds$x_test)
      eval_sindy_str <- function(f_comb) {
        parts <- trimws(strsplit(f_comb, "||", fixed = TRUE)[[1]])
        vapply(1:3, function(q) {
          pr <- as.numeric(eval(parse(text = parts[q]), envir = df_te))
          if (length(pr) == 1L) pr <- rep(pr, nrow(df_te))
          den <- sum((ds$y_clean_test[, q] - mean(ds$y_clean_test[, q]))^2)
          if (den <= 0 || any(!is.finite(pr))) -Inf else 1.0 - sum((ds$y_clean_test[, q] - pr)^2) / den
        }, numeric(1))
      }
      cr2_pre <- min(eval_sindy_str(r$formula_pre))
      cr2_post <- min(eval_sindy_str(r$formula_post))
    }

    out_rows[[i]] <- data.frame(
      benchmark = bm,
      seed = s,
      config_id = "C0",
      burnin_frac = 0.00,
      kl_warmup_frac = 0.30,
      std = 5.0,
      lambda_lr_mult = 2.5,
      best_restart = as.integer(r$best_restart),
      raw_edges = as.integer(r$raw_edges),
      raw_terms = as.integer(r$raw_terms),
      raw_exp_n = as.integer(r$raw_exp_n),
      raw_var_tpr = as.numeric(r$raw_var_tpr),
      raw_var_fpr = as.numeric(r$raw_var_fpr),
      edges = as.integer(r$edges),
      terms = as.integer(r$terms),
      active_exp = as.integer(r$active_exp),
      nested_ok = TRUE,
      var_tpr = as.numeric(r$var_tpr),
      var_fpr = as.numeric(r$var_fpr),
      support_recovery = as.integer(r$support_recovery),
      exact_pre = ex_pre,
      exact_post = ex_post,
      strict_exact_pre = st_pre,
      strict_exact_post = st_post,
      functional_exact_pre = fn_pre,
      functional_exact_post = fn_post,
      clean_r2_pre = cr2_pre,
      clean_r2_post = cr2_post,
      exp_err_pre = as.numeric(r$exp_err_pre),
      exp_err_post = as.numeric(r$exp_err_post),
      test_rmse_pre = as.numeric(r$test_rmse_pre),
      test_rmse_post = as.numeric(r$test_rmse_post),
      test_r2_pre = as.numeric(r$test_r2_pre),
      test_r2_post = as.numeric(r$test_r2_post),
      sec = as.numeric(r$sec),
      formula_pre = as.character(r$formula_pre),
      formula_post = as.character(r$formula_post),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, out_rows)
}
