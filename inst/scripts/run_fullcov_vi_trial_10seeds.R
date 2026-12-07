#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(torch)
  library(parallel)
})

source("inst/benchmarks/bench_kepler.R", local = FALSE)
source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
source("inst/scripts/option_a_final_helpers.R", local = FALSE)

compute_fullcov_vi_uq <- function(model, benchmark, dat, x_te_t, post_eval, n_draws = 2000L) {
  vi <- model$fullcov_vi_posterior
  if (is.null(vi)) {
    stop("model$fullcov_vi_posterior is missing")
  }
  pmap <- vi$param_map
  k_free <- as.integer(vi$k_free)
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

  F_draws <- array(0.0, dim = c(n_draws, n_te, q_out))
  torch::with_no_grad({
    if (k_free == 0L) {
      f0 <- as.matrix(forward_symbolic_mpm_functional(model, x_te_t, NULL, pmap)$cpu())
      for (s in seq_len(n_draws)) {
        F_draws[s, , ] <- f0
      }
    } else {
      mu_mat <- matrix(vi$mu, nrow = n_draws, ncol = k_free, byrow = TRUE)
      xi_mat <- matrix(stats::rnorm(n_draws * k_free), nrow = n_draws, ncol = k_free)
      theta_all <- mu_mat + xi_mat %*% t(vi$L)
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

    a_r <- vi$invgamma_a[r]
    b_r <- vi$invgamma_b[r]
    g_draws <- stats::rgamma(n_draws, shape = a_r, rate = b_r)
    sig2_draws <- 1.0 / pmax(g_draws, 1e-24)
    sig_draws <- sqrt(sig2_draws)
    sig_hat_vec[r] <- sqrt(b_r / pmax(a_r - 1.0, 1e-6))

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

  # Beta 95% CI coverage via identical structural matching as compute_beta_ci95_cov()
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
    z975 <- stats::qnorm(0.975)

    check_vi_ci <- function(r_out, c_in, target_val) {
      idx <- which(meta$layer == out_layer_idx & meta$kind == "weight" & meta$row == r_out & meta$col == c_in)
      if (length(idx) != 1L) return(NA_real_)
      fi <- meta$flat_idx[idx]
      mu_b <- vi$mu[fi]
      sd_b <- sqrt(max(vi$Sigma[fi, fi], 0.0))
      if (!is.finite(mu_b) || !is.finite(sd_b)) return(NA_real_)
      as.numeric(abs(target_val - mu_b) <= z975 * sd_b)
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
    vi_test_rmse = vi_test_rmse,
    vi_pi95_cov = mean(cov_vec),
    vi_pi95_cov_q1 = if (q_out == 3L) cov_vec[1L] else NA_real_,
    vi_pi95_cov_q2 = if (q_out == 3L) cov_vec[2L] else NA_real_,
    vi_pi95_cov_q3 = if (q_out == 3L) cov_vec[3L] else NA_real_,
    vi_pi95_width = mean(wid_vec),
    vi_test_nll = mean(nll_vec),
    vi_ci95_mean_cov = if (!is.null(f_true_mat)) mean(mcov_vec) else NA_real_,
    vi_ci95_mean_width = if (!is.null(f_true_mat)) mean(mwid_vec) else NA_real_,
    vi_beta_ci95_cov = vi_beta_cov,
    vi_sigma_hat = mean(sig_hat_vec)
  )
}

run_trial_seed <- function(benchmark, seed, std_val = 5.0, lambda_lr_mult = 2.5) {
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
    verbose = FALSE
  )
  base_sec <- proc.time()[[3]] - t0
  model <- ms$model
  nested_ok <- isTRUE(verify_strict_mpm_nesting(model))
  stopifnot(nested_ok)

  post_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)
  uq <- compute_uq_metrics(model, benchmark, dat, x_te_t, post_eval)

  # Snapshot immutable MPM fields to assert fullcov_vi leaves them intact
  out_w_before <- as.matrix(model$out_layer$weight_mean$detach()$cpu())
  out_act_before <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu())

  set.seed(10000L + as.integer(seed))
  torch::torch_manual_seed(10000L + as.integer(seed))
  t_vi0 <- proc.time()[[3]]
  vi <- post_train_fullcov_vi(
    LBBNN = model,
    train_dl = train_dl,
    prior_sd = std_val,
    steps = 400L,
    mc_draws = 32L,
    lr = 0.01,
    device = "cpu"
  )
  vi_fit_sec <- proc.time()[[3]] - t_vi0
  vi_uq <- compute_fullcov_vi_uq(model, benchmark, dat, x_te_t, post_eval, n_draws = 2000L)
  vi_post_sec <- proc.time()[[3]] - t_vi0

  stopifnot(
    identical(as.matrix(model$out_layer$weight_mean$detach()$cpu()), out_w_before),
    identical(as.matrix(model$out_layer$alpha_active_path$detach()$cpu()), out_act_before)
  )

  eh <- vi$elbo_history[is.finite(vi$elbo_history)]
  elbo_start <- if (length(eh) > 0L) eh[1L] else NA_real_
  elbo_end <- if (length(eh) > 0L) eh[length(eh)] else NA_real_

  data.frame(
    benchmark = benchmark,
    seed = as.integer(seed),
    nested_ok = nested_ok,
    k_free = as.integer(vi$k_free),
    edges = as.integer(post_eval$edges),
    terms = as.integer(post_eval$terms),
    support_recovery = as.integer(post_eval$support_recovery),
    exact_recovery = as.integer(post_eval$exact_recovery),
    test_rmse = as.numeric(post_eval$test_rmse),
    pi95_cov = as.numeric(uq$pi95_cov),
    pi95_width = as.numeric(uq$pi95_width),
    test_nll = as.numeric(uq$test_nll),
    ci95_mean_cov = as.numeric(uq$ci95_mean_cov),
    ci95_mean_width = as.numeric(uq$ci95_mean_width),
    beta_ci95_cov = as.numeric(uq$beta_ci95_cov),
    sigma_hat_post = as.numeric(uq$sigma_hat_post),
    vi_test_rmse = as.numeric(vi_uq$vi_test_rmse),
    vi_pi95_cov = as.numeric(vi_uq$vi_pi95_cov),
    vi_pi95_width = as.numeric(vi_uq$vi_pi95_width),
    vi_test_nll = as.numeric(vi_uq$vi_test_nll),
    vi_ci95_mean_cov = as.numeric(vi_uq$vi_ci95_mean_cov),
    vi_ci95_mean_width = as.numeric(vi_uq$vi_ci95_mean_width),
    vi_beta_ci95_cov = as.numeric(vi_uq$vi_beta_ci95_cov),
    vi_sigma_hat = as.numeric(vi_uq$vi_sigma_hat),
    elbo_start = as.numeric(elbo_start),
    elbo_end = as.numeric(elbo_end),
    vi_fit_sec = round(vi_fit_sec, 2),
    vi_post_sec = round(vi_post_sec, 2),
    base_sec = round(base_sec, 2),
    stringsAsFactors = FALSE
  )
}

run_trial_main <- function() {
  out_dir <- "results_fullcov_vi_trial_10seeds"
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  csv_path <- file.path(out_dir, "trial_10seeds.csv")
  sum_path <- file.path(out_dir, "summary_10seeds.csv")
  rep_path <- file.path(out_dir, "TRIAL_REPORT.md")

  benchmarks <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
  seeds_vec <- 1:10
  n_workers <- 5L
  wave_size <- 5L

  existing_df <- if (file.exists(csv_path)) {
    tryCatch(utils::read.csv(csv_path, stringsAsFactors = FALSE), error = function(e) NULL)
  } else {
    NULL
  }

  for (bm in benchmarks) {
    wave_starts <- seq.int(1L, length(seeds_vec), by = wave_size)
    for (wi in seq_along(wave_starts)) {
      w_s <- wave_starts[wi]
      w_e <- min(length(seeds_vec), w_s + wave_size - 1L)
      w_seeds <- seeds_vec[w_s:w_e]

      done_seeds <- integer(0)
      if (!is.null(existing_df) && nrow(existing_df) > 0L) {
        sub_done <- existing_df[
          existing_df$benchmark == bm &
            !is.na(existing_df$nested_ok) & as.logical(existing_df$nested_ok) &
            is.finite(existing_df$vi_pi95_cov) &
            is.finite(existing_df$vi_test_nll),
          ,
          drop = FALSE
        ]
        done_seeds <- as.integer(sub_done$seed)
      }
      todo_seeds <- setdiff(w_seeds, done_seeds)
      if (length(todo_seeds) == 0L) next

      t_w <- proc.time()[[3]]
      cl <- parallel::makePSOCKcluster(min(n_workers, length(todo_seeds)))
      res_list <- tryCatch({
        parallel::clusterEvalQ(cl, {
          Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")
          suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
          torch::torch_set_num_threads(1L)
          source("inst/scripts/run_fullcov_vi_trial_10seeds.R", local = FALSE)
          TRUE
        })
        parallel::parLapplyLB(
          cl, todo_seeds,
          function(s_val, b_name) {
            last_err <- NULL
            for (att in 1:2) {
              gc(verbose = FALSE)
              out_att <- tryCatch(run_trial_seed(benchmark = b_name, seed = s_val), error = function(e) e)
              if (!inherits(out_att, "error")) return(out_att)
              last_err <- out_att
            }
            stop(last_err)
          },
          b_name = bm
        )
      }, finally = {
        try(parallel::stopCluster(cl), silent = TRUE)
        gc(verbose = FALSE)
      })

      wave_df <- do.call(rbind, res_list)
      stopifnot(all(as.logical(wave_df$nested_ok)))
      if (!is.null(existing_df) && nrow(existing_df) > 0L) {
        keep_old <- !(existing_df$benchmark == bm & existing_df$seed %in% wave_df$seed)
        existing_df <- rbind(existing_df[keep_old, , drop = FALSE], wave_df)
      } else {
        existing_df <- wave_df
      }
      existing_df <- existing_df[order(existing_df$benchmark, existing_df$seed), , drop = FALSE]
      write_csv_atomic(existing_df, csv_path)
      message(sprintf("[%s | wave %d/%d] seeds=%s done in %.1fs",
                      bm, wi, length(wave_starts), paste(todo_seeds, collapse = ","), proc.time()[[3]] - t_w))
    }
  }

  df <- utils::read.csv(csv_path, stringsAsFactors = FALSE)
  stopifnot(nrow(df) == 40L, all(as.logical(df$nested_ok)))

  mean_na <- function(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
  sum_rows <- lapply(benchmarks, function(bm) {
    sub <- df[df$benchmark == bm, , drop = FALSE]
    data.frame(
      benchmark = bm,
      n = nrow(sub),
      k_free_mean = mean_na(sub$k_free),
      exact_rec = mean_na(sub$exact_recovery),
      ll_pi95_cov = mean_na(sub$pi95_cov),
      vi_pi95_cov = mean_na(sub$vi_pi95_cov),
      ll_pi95_width = mean_na(sub$pi95_width),
      vi_pi95_width = mean_na(sub$vi_pi95_width),
      ll_test_nll = mean_na(sub$test_nll),
      vi_test_nll = mean_na(sub$vi_test_nll),
      ll_ci95_mean_cov = mean_na(sub$ci95_mean_cov),
      vi_ci95_mean_cov = mean_na(sub$vi_ci95_mean_cov),
      ll_ci95_mean_width = mean_na(sub$ci95_mean_width),
      vi_ci95_mean_width = mean_na(sub$vi_ci95_mean_width),
      ll_beta_ci95_cov = mean_na(sub$beta_ci95_cov),
      vi_beta_ci95_cov = mean_na(sub$vi_beta_ci95_cov),
      ll_sigma_hat = mean_na(sub$sigma_hat_post),
      vi_sigma_hat = mean_na(sub$vi_sigma_hat),
      ll_test_rmse = mean_na(sub$test_rmse),
      vi_test_rmse = mean_na(sub$vi_test_rmse),
      vi_fit_sec_mean = mean_na(sub$vi_fit_sec),
      vi_post_sec_mean = mean_na(sub$vi_post_sec),
      stringsAsFactors = FALSE
    )
  })
  sum_df <- do.call(rbind, sum_rows)
  write_csv_atomic(sum_df, sum_path)

  # Decision gate checks
  fr_row <- sum_df[sum_df$benchmark == "friedman_3layer", , drop = FALSE]
  gate_a <- is.finite(fr_row$vi_ci95_mean_cov) && fr_row$vi_ci95_mean_cov >= 0.88
  gate_b <- all(abs(sum_df$vi_pi95_cov - 0.95) <= 0.04) && all(sum_df$vi_test_nll <= sum_df$ll_test_nll + 0.05)
  gate_c <- all(sum_df$vi_post_sec_mean < 5.0)
  verdict <- if (gate_a && gate_b && gate_c) "PASS (Scale to 100 seeds)" else "PARTIAL / REVIEW NEEDED"

  lines <- c(
    "# Full-Covariance Cholesky Weight-Only VI Post-Training (10-Seed Matched Trial)",
    "",
    sprintf("- **Total paired seeds evaluated:** %d (4 benchmarks x 10 seeds, all `nested_ok == TRUE`)", nrow(df)),
    sprintf("- **Prior parity:** Exact same $\\sigma_w = 5.0$ and Jeffreys $p(\\sigma_{\\epsilon,r}^2) \\propto 1/\\sigma_{\\epsilon,r}^2$ as Phase I & Phase II"),
    sprintf("- **VI budget:** 400 Adam steps, 32 antithetic MC draws, 2,000 posterior predictive evaluation draws"),
    "",
    "## Side-by-Side UQ Comparison (Last-Layer Student-t vs. Full-Covariance VI)",
    "",
    "| Benchmark | $k_{\\text{free}}$ | Method | PI95 Cov | PI95 Width | Test NLL | Epistemic Mean CI95 Cov | Beta CI95 Cov | $\\hat{\\sigma}$ | Test RMSE | VI Sec (Fit / Total) |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
  )
  fmt <- function(v, d = 3) if (is.na(v)) "---" else sprintf(paste0("%.", d, "f"), v)
  for (i in seq_len(nrow(sum_df))) {
    r <- sum_df[i, ]
    lines <- c(
      lines,
      sprintf("| %s | %.1f | Last-Layer Student-t | %s | %s | %s | %s | %s | %s | %s | --- |",
              r$benchmark, r$k_free_mean, fmt(r$ll_pi95_cov), fmt(r$ll_pi95_width, 4), fmt(r$ll_test_nll, 4),
              fmt(r$ll_ci95_mean_cov), fmt(r$ll_beta_ci95_cov), fmt(r$ll_sigma_hat, 4), fmt(r$ll_test_rmse, 4)),
      sprintf("| %s | %.1f | Full-Cov Cholesky VI | %s | %s | %s | %s | %s | %s | %s | %.2fs / %.2fs |",
              r$benchmark, r$k_free_mean, fmt(r$vi_pi95_cov), fmt(r$vi_pi95_width, 4), fmt(r$vi_test_nll, 4),
              fmt(r$vi_ci95_mean_cov), fmt(r$vi_beta_ci95_cov), fmt(r$vi_sigma_hat, 4), fmt(r$vi_test_rmse, 4),
              r$vi_fit_sec_mean, r$vi_post_sec_mean)
    )
  }

  lines <- c(
    lines,
    "",
    "## Decision Gate Summary",
    sprintf("- **(a) Friedman epistemic mean CI95 coverage:** %.3f (Last-Layer baseline %.3f) -> **%s**",
            fr_row$vi_ci95_mean_cov, fr_row$ll_ci95_mean_cov, if (gate_a) "PASS" else "BELOW TARGET"),
    sprintf("- **(b) Nominal ~95%% PI coverage & equal/better Test NLL across all 4 tasks:** min VI PI95=%.3f, max=%.3f -> **%s**",
            min(sum_df$vi_pi95_cov), max(sum_df$vi_pi95_cov), if (gate_b) "PASS" else "CHECK NLL/COV"),
    sprintf("- **(c) Overhead < 5s per seed:** max mean total VI time = %.2fs (fit = %.2fs) -> **%s**",
            max(sum_df$vi_post_sec_mean), max(sum_df$vi_fit_sec_mean), if (gate_c) "PASS" else "EXCEEDS 5s"),
    sprintf("- **Overall Gate Verdict:** **%s**", verdict)
  )

  writeLines(lines, rep_path)
  message("Wrote trial outputs to ", out_dir)
  print(sum_df)
  invisible(sum_df)
}

if (sys.nframe() == 0L) {
  run_trial_main()
}
