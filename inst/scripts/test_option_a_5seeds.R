#!/usr/bin/env Rscript
# =============================================================================
# inst/scripts/test_option_a_5seeds.R
# Fast 5-seed diagnostic benchmark of Option A:
#   Stage I: Pure-LRT (use_concrete = FALSE, rho_init = -3.5) +
#            burnin_frac = 0.0 + lambda_lr_mult = 2.5 + cosine decay
#   Stage II: Unified Single-Prior Top-Down Greedy Laplace Pruning
#             (post_mode = "unified_laplace_prune", zero heuristics)
# Evaluated across the 4 continuous symbolic benchmarks (seeds 1:5).
# =============================================================================

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})

args <- commandArgs(trailingOnly = TRUE)
n_workers <- if (length(args) >= 1L && !is.na(suppressWarnings(as.integer(args[1])))) {
  max(1L, as.integer(args[1]))
} else {
  5L
}

out_dir <- "results_diagnostics"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
raw_csv <- file.path(out_dir, "option_a_5seeds.csv")
sum_csv <- file.path(out_dir, "option_a_summary.csv")

# -----------------------------------------------------------------------------
# Pure-R helper functions needed by PSOCK workers (zero FBMS/external deps)
# -----------------------------------------------------------------------------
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
  invisible(TRUE)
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

evaluate_state <- function(model, benchmark, dat, x_te_t) {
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
    test_rmse <- sqrt(mean((pred - dat$y_test)^2))
    sst <- sum((dat$y_test - mean(dat$y_test))^2)
    test_r2 <- if (sst <= 0) 0.0 else 1.0 - sum((dat$y_test - pred)^2) / sst
    n_terms <- length(setdiff(names(sym$basis_terms), "(Intercept)"))
    f_str <- sym$formula_str
  } else if (benchmark == "friedman_3layer") {
    f_str <- sym$formula_str
    inc_vars <- vapply(paste0("x", seq_len(p_eff)), function(v) {
      grepl(paste0("\\b", v, "\\b"), f_str)
    }, logical(1))
    var_tpr <- mean(inc_vars[1:5])
    var_fpr <- mean(inc_vars[6:p_eff])
    support_rec <- as.integer(var_tpr == 1.0 && var_fpr == 0.0)
    y_clean_te <- 10.0 * sin(pi * dat$x_test[, 1] * dat$x_test[, 2]) +
      20.0 * (dat$x_test[, 3] - 0.5)^2 + 10.0 * dat$x_test[, 4] + 5.0 * dat$x_test[, 5]
    r2_clean <- 1.0 - sum((y_clean_te - pred)^2) / sum((y_clean_te - mean(y_clean_te))^2)
    n_terms <- length(setdiff(names(sym$basis_terms), "(Intercept)"))
    exact_rec <- as.integer(
      var_tpr == 1.0 && var_fpr == 0.0 && is.finite(r2_clean) && r2_clean > 0.995 && n_terms <= 6L &&
        grepl("sin\\(-?(pi|3\\.14[0-9]*) \\* x1 \\* x2", f_str)
    )
    test_rmse <- sqrt(mean((pred - dat$y_test)^2))
    sst <- sum((dat$y_test - mean(dat$y_test))^2)
    test_r2 <- if (sst <= 0) 0.0 else 1.0 - sum((dat$y_test - pred)^2) / sst
    exp_err <- NA_real_
  } else {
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
    exact_rec <- as.integer(support_rec == 1L && all(r2_clean_vec > 0.9985))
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
  }

  list(
    edges = nrow(sym$active_paths_df),
    terms = as.integer(n_terms),
    active_exp = count_active_exp_l2(model),
    var_tpr = var_tpr,
    var_fpr = var_fpr,
    support_recovery = support_rec,
    exact_recovery = exact_rec,
    exp_err = exp_err,
    test_rmse = test_rmse,
    test_r2 = test_r2,
    formula = f_str
  )
}

run_one_case <- function(benchmark, config_name, seed) {
  std_val <- if (config_name == "OptionA_LRT_std5") 5.0 else 10.0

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
    lambda_lr_mult = 2.5,
    lr_schedule = "cosine",
    train_dl = train_dl,
    device = "cpu",
    n_restarts = 3L,
    seed = seed,
    kl_warmup_frac = 0.30,
    burnin_frac = 0.0,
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
  verify_strict_mpm_nesting(model)

  # 1. Post-snap pruned evaluation
  post_eval <- evaluate_state(model, benchmark, dat, x_te_t)

  # 2. Pre-snap pruned evaluation
  stopifnot(!is.null(model$presnap_state))
  restore_mpm_state(model, model$presnap_state)
  clear_snapped_rationals(model)
  pre_eval <- evaluate_state(model, benchmark, dat, x_te_t)

  # 3. Stage-1 Raw MPM evaluation
  stopifnot(!is.null(model$raw_mpm_snapshot))
  restore_mpm_state(model, model$raw_mpm_snapshot)
  clear_snapped_rationals(model)
  model$set_debias_mode(FALSE, deterministic_mpm = TRUE)
  raw_eval <- evaluate_state(model, benchmark, dat, x_te_t)

  data.frame(
    benchmark = benchmark,
    config = config_name,
    seed = as.integer(seed),
    best_restart = as.integer(ms$best_restart),
    raw_edges = as.integer(raw_eval$edges),
    raw_terms = as.integer(raw_eval$terms),
    raw_exp_n = as.integer(raw_eval$active_exp),
    raw_var_tpr = raw_eval$var_tpr,
    raw_var_fpr = raw_eval$var_fpr,
    edges = as.integer(post_eval$edges),
    terms = as.integer(post_eval$terms),
    active_exp = as.integer(post_eval$active_exp),
    var_tpr = post_eval$var_tpr,
    var_fpr = post_eval$var_fpr,
    support_recovery = as.integer(post_eval$support_recovery),
    exact_recovery_pre = as.integer(pre_eval$exact_recovery),
    exact_recovery_post = as.integer(post_eval$exact_recovery),
    exp_err_pre = pre_eval$exp_err,
    exp_err_post = post_eval$exp_err,
    test_rmse_pre = pre_eval$test_rmse,
    test_rmse_post = post_eval$test_rmse,
    test_r2_pre = pre_eval$test_r2,
    test_r2_post = post_eval$test_r2,
    sec = round(sec_elapsed, 2),
    formula_pre = pre_eval$formula,
    formula_post = post_eval$formula,
    stringsAsFactors = FALSE
  )
}

benchmarks <- c("kepler", "kepler_real", "friedman_3layer", "sindy_3d")
configs <- c("OptionA_LRT_std5", "OptionA_LRT_std10")
seeds <- 1:5

tasks <- expand.grid(seed = seeds, config = configs, benchmark = benchmarks, stringsAsFactors = FALSE)
tasks <- tasks[, c("benchmark", "config", "seed")]

if (sys.nframe() == 0L) {
  message(sprintf("=== Option A 5-Seed Diagnostic: %d tasks across %d PSOCK workers ===", nrow(tasks), n_workers))
  t_all <- proc.time()[[3]]

  existing_df <- if (file.exists(raw_csv)) {
    tryCatch(utils::read.csv(raw_csv, stringsAsFactors = FALSE), error = function(e) NULL)
  } else {
    NULL
  }
  rows_list <- vector("list", nrow(tasks))

  if (n_workers > 1L) {
    for (b_i in benchmarks) {
      for (c_i in configs) {
        idx_sub <- which(tasks$benchmark == b_i & tasks$config == c_i)
        seeds_sub <- tasks$seed[idx_sub]
        if (!is.null(existing_df)) {
          prev_sub <- existing_df[existing_df$benchmark == b_i & existing_df$config == c_i, , drop = FALSE]
          if (nrow(prev_sub) == length(seeds_sub) && setequal(as.integer(prev_sub$seed), as.integer(seeds_sub))) {
            prev_sub <- prev_sub[match(seeds_sub, prev_sub$seed), , drop = FALSE]
            rows_list[idx_sub] <- lapply(seq_len(nrow(prev_sub)), function(k) prev_sub[k, , drop = FALSE])
            message(sprintf("[SKIP/CACHED] %-15s | %-18s (%d seeds)", b_i, c_i, nrow(prev_sub)))
            next
          }
        }
        cl <- parallel::makePSOCKcluster(min(n_workers, length(seeds_sub)))
        res_sub <- tryCatch({
          parallel::clusterEvalQ(cl, {
            Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")
            suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
            torch::torch_set_num_threads(1L)
            source("inst/benchmarks/bench_kepler.R", local = FALSE)
            source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
            TRUE
          })
          parallel::clusterExport(
            cl,
            varlist = c(
              "tasks", "generate_sindy3d_data", "extract_vars_from_formula",
              "verify_strict_mpm_nesting", "count_active_exp_l2",
              "clear_snapped_rationals", "evaluate_state", "run_one_case"
            ),
            envir = environment()
          )
          parallel::parLapplyLB(cl, seeds_sub, function(s_val, bm, cg) {
            last_err <- NULL
            for (att in 1:2) {
              gc(verbose = FALSE)
              out_att <- tryCatch(
                run_one_case(bm, cg, s_val),
                error = function(e) e
              )
              if (!inherits(out_att, "error")) {
                return(out_att)
              }
              last_err <- out_att
            }
            stop(last_err)
          }, bm = b_i, cg = c_i)
        }, finally = {
          try(parallel::stopCluster(cl), silent = TRUE)
        })
        rows_list[idx_sub] <- res_sub
        done_df <- do.call(rbind, rows_list[!vapply(rows_list, is.null, logical(1))])
        utils::write.csv(done_df, raw_csv, row.names = FALSE)
        sub_df <- do.call(rbind, res_sub)
        message(sprintf(
          "[DONE] %-15s | %-18s | raw(e=%.1f,t=%.1f,fpr=%.3f) -> post(e=%.1f,t=%.1f,exp=%.1f,supp=%.2f,ex_pre=%.2f,ex_post=%.2f,rmse=%.4f,r2=%.4f) (%.1fs avg)",
          b_i, c_i,
          mean(sub_df$raw_edges), mean(sub_df$raw_terms), mean(sub_df$raw_var_fpr),
          mean(sub_df$edges), mean(sub_df$terms), mean(sub_df$active_exp),
          mean(sub_df$support_recovery), mean(sub_df$exact_recovery_pre), mean(sub_df$exact_recovery_post),
          mean(sub_df$test_rmse_post), mean(sub_df$test_r2_post), mean(sub_df$sec)
        ))
      }
    }
  } else {
    torch::torch_set_num_threads(1L)
    source("inst/benchmarks/bench_kepler.R", local = FALSE)
    source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
    rows_list <- lapply(seq_len(nrow(tasks)), function(idx) {
      r <- tasks[idx, ]
      run_one_case(r$benchmark, r$config, r$seed)
    })
  }

  raw_df <- do.call(rbind, rows_list)
  utils::write.csv(raw_df, raw_csv, row.names = FALSE)

  sum_rows <- list()
  for (b_i in benchmarks) {
    for (c_i in configs) {
      d <- raw_df[raw_df$benchmark == b_i & raw_df$config == c_i, , drop = FALSE]
      sum_rows[[length(sum_rows) + 1L]] <- data.frame(
        benchmark = b_i,
        config = c_i,
        n = nrow(d),
        raw_edges_mean = mean(d$raw_edges),
        raw_terms_mean = mean(d$raw_terms),
        raw_exp_n_mean = mean(d$raw_exp_n),
        raw_var_tpr_mean = mean(d$raw_var_tpr),
        raw_var_fpr_mean = mean(d$raw_var_fpr),
        edges_mean = mean(d$edges),
        edges_sd = stats::sd(d$edges),
        terms_mean = mean(d$terms),
        terms_sd = stats::sd(d$terms),
        active_exp_mean = mean(d$active_exp),
        var_tpr_mean = mean(d$var_tpr),
        var_fpr_mean = mean(d$var_fpr),
        support_recovery_mean = mean(d$support_recovery),
        exact_recovery_pre_mean = mean(d$exact_recovery_pre),
        exact_recovery_post_mean = mean(d$exact_recovery_post),
        exp_err_pre_mean = if (all(is.na(d$exp_err_pre))) NA_real_ else mean(d$exp_err_pre, na.rm = TRUE),
        exp_err_post_mean = if (all(is.na(d$exp_err_post))) NA_real_ else mean(d$exp_err_post, na.rm = TRUE),
        test_rmse_pre_mean = mean(d$test_rmse_pre),
        test_rmse_post_mean = mean(d$test_rmse_post),
        test_rmse_post_sd = stats::sd(d$test_rmse_post),
        test_r2_pre_mean = mean(d$test_r2_pre),
        test_r2_post_mean = mean(d$test_r2_post),
        test_r2_post_sd = stats::sd(d$test_r2_post),
        sec_mean = mean(d$sec),
        stringsAsFactors = FALSE
      )
    }
  }
  sum_df <- do.call(rbind, sum_rows)
  utils::write.csv(sum_df, sum_csv, row.names = FALSE)
  message(sprintf("=== Finished all %d Option A runs in %.1fs | Saved %s & %s ===", nrow(raw_df), proc.time()[[3]] - t_all, raw_csv, sum_csv))
}
