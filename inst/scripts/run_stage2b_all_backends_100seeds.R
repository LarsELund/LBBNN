#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_stage2b_all_backends_100seeds.R
# Phase 2: Strictly paired 5-backend Stage II-b conditional posterior evaluation
# across all 400 cached Stage II-a models (4 benchmarks x 100 seeds x 5 backends).
#
# Usage:
#   Rscript inst/scripts/run_stage2b_all_backends_100seeds.R [benchmark|all] [seeds_spec] [n_workers]
# Examples:
#   Rscript inst/scripts/run_stage2b_all_backends_100seeds.R all 1 4       # smoke test
#   Rscript inst/scripts/run_stage2b_all_backends_100seeds.R all 1:100 5   # full 2,000 runs
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

parse_seeds_spec <- function(spec) {
  if (grepl("^[0-9]+:[0-9]+$", spec)) {
    parts <- as.integer(strsplit(spec, ":", fixed = TRUE)[[1L]])
    return(seq.int(parts[1L], parts[2L]))
  }
  as.integer(strsplit(spec, ",", fixed = TRUE)[[1L]])
}

args <- commandArgs(trailingOnly = TRUE)
target_bm <- if (length(args) >= 1L) args[1L] else "all"
seeds_spec <- if (length(args) >= 2L) args[2L] else "1:100"
n_workers <- if (length(args) >= 3L) as.integer(args[3L]) else 5L

all_bms <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
bms_to_run <- if (identical(target_bm, "all")) all_bms else {
  stopifnot(target_bm %in% all_bms)
  target_bm
}
seeds_vec <- sort(unique(parse_seeds_spec(seeds_spec)))
all_backends <- c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})
source("inst/benchmarks/bench_kepler.R", local = FALSE)
source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
source("inst/scripts/option_a_final_helpers.R", local = FALSE)
source("inst/scripts/stage2_cache_helpers.R", local = FALSE)

base_dir <- "results_stage2b_uq_100seeds"
out_csv <- file.path(base_dir, "stage2b_all_backends_2000runs.csv")
sum_csv <- file.path(base_dir, "stage2b_summary_by_task.csv")
dir.create(base_dir, recursive = TRUE, showWarnings = FALSE)

eval_one_stage2b_seed <- function(benchmark, seed, base_dir, backends = c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace")) {
  pt_p <- file.path(base_dir, "models", benchmark, sprintf("seed_%03d_model.pt", as.integer(seed)))
  rds_p <- file.path(base_dir, "models", benchmark, sprintf("seed_%03d_meta.rds", as.integer(seed)))
  if (!file.exists(pt_p) || !file.exists(rds_p)) {
    stop(sprintf("Missing cached Stage II-a model for %s seed %d", benchmark, as.integer(seed)))
  }

  rows <- vector("list", length(backends))
  for (bi in seq_along(backends)) {
    backend <- backends[bi]
    loaded <- load_stage2a_model(pt_p, rds_p)
    model <- loaded$model
    meta <- loaded$meta
    dat <- meta$dat
    post_eval <- meta$post_eval

    b_seed <- 10000L * as.integer(seed) + as.integer(bi)
    set.seed(b_seed)
    torch::torch_manual_seed(b_seed)

    x_tr_t <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = "cpu")
    y_tr_t <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = "cpu")
    x_te_t <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = "cpu")
    train_dl <- torch::dataloader(
      torch::tensor_dataset(x_tr_t, y_tr_t),
      batch_size = min(128L, nrow(dat$x_train)),
      shuffle = FALSE
    )

    row_res <- tryCatch({
      model$conditional_posterior <- NULL
      model$fullcov_vi_posterior <- NULL
      if (identical(backend, "readout_laplace")) {
        model$readout_posterior <- NULL
      }

      t_fit0 <- proc.time()[[3]]
      cp <- post_train_conditional_posterior(
        LBBNN = model,
        train_dl = train_dl,
        method = backend,
        prior_sd = 5.0,
        steps = 300L,
        mc_draws = 24L,
        lr = 0.01,
        device = "cpu"
      )
      fit_sec <- as.numeric(proc.time()[[3]] - t_fit0)

      t_ev0 <- proc.time()[[3]]
      if (identical(backend, "readout_laplace")) {
        uq <- compute_uq_metrics(model, benchmark, dat, x_te_t, post_eval)
        test_rmse_b <- as.numeric(post_eval$test_rmse)
        hess_jit <- FALSE
        min_eig <- NA_real_
      } else {
        uq <- compute_conditional_posterior_uq(model, benchmark, dat, x_te_t, post_eval, n_draws = 2000L)
        test_rmse_b <- as.numeric(uq$test_rmse_vi)
        hess_jit <- isTRUE(cp$hessian_jitter_used)
        min_eig <- if (!is.null(cp$min_hessian_eig)) as.numeric(cp$min_hessian_eig) else NA_real_
      }
      eval_sec <- as.numeric(proc.time()[[3]] - t_ev0)

      conv_ok <- is.finite(uq$pi95_cov) && is.finite(uq$test_nll) && is.finite(uq$pi95_width) && is.finite(test_rmse_b)
      data.frame(
        benchmark = benchmark,
        seed = as.integer(seed),
        backend = backend,
        k_free = as.integer(meta$k_free),
        support_recovery = as.integer(post_eval$support_recovery),
        exact_recovery = as.integer(post_eval$exact_recovery),
        strict_exact = as.integer(post_eval$strict_exact),
        converged_ok = isTRUE(conv_ok),
        hessian_jitter_used = isTRUE(hess_jit),
        min_hessian_eig = min_eig,
        test_rmse = test_rmse_b,
        test_nll = as.numeric(uq$test_nll),
        pi95_cov = as.numeric(uq$pi95_cov),
        pi95_cov_q1 = as.numeric(uq$pi95_cov_q1),
        pi95_cov_q2 = as.numeric(uq$pi95_cov_q2),
        pi95_cov_q3 = as.numeric(uq$pi95_cov_q3),
        pi95_width = as.numeric(uq$pi95_width),
        pi95_abs_err = abs(as.numeric(uq$pi95_cov) - 0.95),
        ci95_mean_cov = as.numeric(uq$ci95_mean_cov),
        ci95_mean_width = as.numeric(uq$ci95_mean_width),
        beta_ci95_cov = as.numeric(uq$beta_ci95_cov),
        sigma_hat_post = as.numeric(uq$sigma_hat_post),
        post_fit_sec = round(fit_sec, 4),
        post_eval_sec = round(eval_sec, 4),
        stringsAsFactors = FALSE
      )
    }, error = function(e) {
      warning(sprintf("Stage2b error [%s seed=%d backend=%s]: %s", benchmark, as.integer(seed), backend, e$message))
      data.frame(
        benchmark = benchmark,
        seed = as.integer(seed),
        backend = backend,
        k_free = as.integer(meta$k_free),
        support_recovery = as.integer(post_eval$support_recovery),
        exact_recovery = as.integer(post_eval$exact_recovery),
        strict_exact = as.integer(post_eval$strict_exact),
        converged_ok = FALSE,
        hessian_jitter_used = NA,
        min_hessian_eig = NA_real_,
        test_rmse = NA_real_,
        test_nll = NA_real_,
        pi95_cov = NA_real_,
        pi95_cov_q1 = NA_real_,
        pi95_cov_q2 = NA_real_,
        pi95_cov_q3 = NA_real_,
        pi95_width = NA_real_,
        pi95_abs_err = NA_real_,
        ci95_mean_cov = NA_real_,
        ci95_mean_width = NA_real_,
        beta_ci95_cov = NA_real_,
        sigma_hat_post = NA_real_,
        post_fit_sec = NA_real_,
        post_eval_sec = NA_real_,
        stringsAsFactors = FALSE
      )
    })
    rows[[bi]] <- row_res
  }
  do.call(rbind, rows)
}

existing_df <- if (file.exists(out_csv)) {
  tryCatch(utils::read.csv(out_csv, stringsAsFactors = FALSE), error = function(e) NULL)
} else {
  NULL
}

for (bm in bms_to_run) {
  wave_size <- max(1L, 2L * n_workers)
  wave_starts <- seq.int(1L, length(seeds_vec), by = wave_size)

  for (wi in seq_along(wave_starts)) {
    w_s <- wave_starts[wi]
    w_e <- min(length(seeds_vec), w_s + wave_size - 1L)
    w_seeds <- seeds_vec[w_s:w_e]

    todo_seeds <- integer(0)
    for (s_val in w_seeds) {
      has_all <- FALSE
      if (!is.null(existing_df) && nrow(existing_df) > 0L) {
        sub_s <- existing_df[
          existing_df$benchmark == bm &
            existing_df$seed == s_val &
            !is.na(existing_df$converged_ok) &
            as.logical(existing_df$converged_ok),
          ,
          drop = FALSE
        ]
        has_all <- all(all_backends %in% sub_s$backend)
      }
      if (!has_all) {
        todo_seeds <- c(todo_seeds, s_val)
      }
    }
    if (length(todo_seeds) == 0L) next

    t_w <- proc.time()[[3]]
    if (length(todo_seeds) == 1L || n_workers <= 1L) {
      res_list <- lapply(todo_seeds, function(sv) {
        eval_one_stage2b_seed(bm, sv, base_dir, all_backends)
      })
    } else {
      cl <- parallel::makePSOCKcluster(min(n_workers, length(todo_seeds)))
      res_list <- tryCatch({
        parallel::clusterEvalQ(cl, {
          Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")
          suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
          torch::torch_set_num_threads(1L)
          source("inst/benchmarks/bench_kepler.R", local = FALSE)
          source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
          source("inst/scripts/option_a_final_helpers.R", local = FALSE)
          source("inst/scripts/stage2_cache_helpers.R", local = FALSE)
          TRUE
        })
        parallel::clusterExport(cl, varlist = c("eval_one_stage2b_seed", "all_backends"), envir = .GlobalEnv)
        parallel::parLapplyLB(
          cl, todo_seeds,
          function(sv, b, d, bs) eval_one_stage2b_seed(b, sv, d, bs),
          b = bm, d = base_dir, bs = all_backends
        )
      }, finally = {
        try(parallel::stopCluster(cl), silent = TRUE)
        gc(verbose = FALSE)
      })
    }

    wave_df <- do.call(rbind, res_list)
    if (!is.null(existing_df) && nrow(existing_df) > 0L) {
      keep <- !(existing_df$benchmark == bm & existing_df$seed %in% wave_df$seed)
      existing_df <- rbind(existing_df[keep, , drop = FALSE], wave_df)
    } else {
      existing_df <- wave_df
    }
    existing_df <- existing_df[order(existing_df$benchmark, existing_df$seed, match(existing_df$backend, all_backends)), , drop = FALSE]
    write_csv_atomic(existing_df, out_csv)

    sub_bm <- existing_df[existing_df$benchmark == bm & existing_df$seed %in% seeds_vec, , drop = FALSE]
    n_conv <- sum(as.logical(sub_bm$converged_ok), na.rm = TRUE)
    message(sprintf(
      "[Stage2b 5-Backends | %s | wave %d/%d] seeds=%s in %.1fs (%d/%d rows converged)",
      bm, wi, length(wave_starts), paste(todo_seeds, collapse = ","),
      proc.time()[[3]] - t_w, n_conv, length(seeds_vec) * length(all_backends)
    ))
    flush.console()
  }
}

# Build descriptive summary across completed data
df_all <- utils::read.csv(out_csv, stringsAsFactors = FALSE)
sum_rows <- list()
for (bm in all_bms) {
  for (bk in all_backends) {
    s <- df_all[df_all$benchmark == bm & df_all$backend == bk, , drop = FALSE]
    if (nrow(s) == 0L) next
    n_tot <- nrow(s)
    s_supp <- s[!is.na(s$support_recovery) & s$support_recovery == 1L, , drop = FALSE]
    s_ex <- if (bm == "friedman_3layer") {
      s[!is.na(s$strict_exact) & s$strict_exact == 1L, , drop = FALSE]
    } else {
      s[!is.na(s$exact_recovery) & s$exact_recovery == 1L, , drop = FALSE]
    }
    sum_rows[[length(sum_rows) + 1L]] <- data.frame(
      benchmark = bm,
      backend = bk,
      n = n_tot,
      converged_rate = mean(as.logical(s$converged_ok), na.rm = TRUE),
      hessian_jitter_rate = if (all(is.na(s$hessian_jitter_used))) NA_real_ else mean(as.logical(s$hessian_jitter_used), na.rm = TRUE),
      k_free_mean = mean(s$k_free, na.rm = TRUE),
      sigma_hat_mean = mean(s$sigma_hat_post, na.rm = TRUE),
      pi95_cov_mean = mean(s$pi95_cov, na.rm = TRUE),
      pi95_cov_sd = stats::sd(s$pi95_cov, na.rm = TRUE),
      pi95_abs_err_mean = mean(s$pi95_abs_err, na.rm = TRUE),
      pi95_width_mean = mean(s$pi95_width, na.rm = TRUE),
      test_nll_mean = mean(s$test_nll, na.rm = TRUE),
      test_nll_sd = stats::sd(s$test_nll, na.rm = TRUE),
      test_rmse_mean = mean(s$test_rmse, na.rm = TRUE),
      ci95_mean_cov = if (all(is.na(s$ci95_mean_cov))) NA_real_ else mean(s$ci95_mean_cov, na.rm = TRUE),
      ci95_mean_cov_support = if (nrow(s_supp) > 0L && !all(is.na(s_supp$ci95_mean_cov))) mean(s_supp$ci95_mean_cov, na.rm = TRUE) else NA_real_,
      support_n = nrow(s_supp),
      ci95_mean_cov_exact = if (nrow(s_ex) > 0L && !all(is.na(s_ex$ci95_mean_cov))) mean(s_ex$ci95_mean_cov, na.rm = TRUE) else NA_real_,
      exact_n = nrow(s_ex),
      ci95_mean_width = if (all(is.na(s$ci95_mean_width))) NA_real_ else mean(s$ci95_mean_width, na.rm = TRUE),
      beta_ci95_cov = if (all(is.na(s$beta_ci95_cov))) NA_real_ else mean(s$beta_ci95_cov, na.rm = TRUE),
      beta_ci95_n = sum(is.finite(s$beta_ci95_cov)),
      post_fit_sec_mean = mean(s$post_fit_sec, na.rm = TRUE),
      post_eval_sec_mean = mean(s$post_eval_sec, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }
}
sum_df <- do.call(rbind, sum_rows)
write_csv_atomic(sum_df, sum_csv)
message("Saved Stage II-b summary to ", sum_csv)
