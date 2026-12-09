#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/cache_stage2a_models_100seeds.R
# Phase 1: Fit and deterministically serialize all 400 Stage II-a pruned &
# Farey-snapped LBBNN models (4 continuous benchmarks x 100 seeds) with
# post_uq_method = "none" so any Stage II-b posterior backend can be run paired.
#
# Usage:
#   Rscript inst/scripts/cache_stage2a_models_100seeds.R [benchmark|all] [seeds_spec] [n_workers]
# Examples:
#   Rscript inst/scripts/cache_stage2a_models_100seeds.R all 1 4       # smoke test
#   Rscript inst/scripts/cache_stage2a_models_100seeds.R all 1:100 8   # full 400 cache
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
n_workers <- if (length(args) >= 3L) as.integer(args[3L]) else 8L

all_bms <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
bms_to_run <- if (identical(target_bm, "all")) all_bms else {
  stopifnot(target_bm %in% all_bms)
  target_bm
}
seeds_vec <- sort(unique(parse_seeds_spec(seeds_spec)))

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})
source("inst/benchmarks/bench_kepler.R", local = FALSE)
source("inst/benchmarks/bench_nonlinear.R", local = FALSE)
source("inst/scripts/option_a_final_helpers.R", local = FALSE)
source("inst/scripts/stage2_cache_helpers.R", local = FALSE)

verify_v12_split_parity()

git_sha <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE)[1L], error = function(e) "UNCOMMITTED")
base_dir <- "results_stage2b_uq_100seeds"
index_csv <- file.path(base_dir, "stage2a_cache_index.csv")
dir.create(base_dir, recursive = TRUE, showWarnings = FALSE)

cache_one_stage2a_seed <- function(benchmark, seed, git_sha, base_dir, std_val = 5.0, lambda_lr_mult = 2.5) {
  model_pt <- file.path(base_dir, "models", benchmark, sprintf("seed_%03d_model.pt", as.integer(seed)))
  meta_rds <- file.path(base_dir, "models", benchmark, sprintf("seed_%03d_meta.rds", as.integer(seed)))

  # Resume check: verify load works if both files exist
  if (file.exists(model_pt) && file.exists(meta_rds)) {
    chk <- tryCatch(load_stage2a_model(model_pt, meta_rds), error = function(e) NULL)
    if (!is.null(chk) && isTRUE(chk$meta$nested_ok) && !is.null(chk$meta$post_eval)) {
      pe <- chk$meta$post_eval
      return(data.frame(
        benchmark = benchmark,
        seed = as.integer(seed),
        git_sha = as.character(chk$meta$git_sha),
        k_free = as.integer(chk$meta$k_free),
        nested_ok = as.logical(chk$meta$nested_ok),
        best_restart = as.integer(chk$meta$best_restart),
        edges = as.integer(pe$edges),
        terms = as.integer(pe$terms),
        var_tpr = as.numeric(pe$var_tpr),
        var_fpr = as.numeric(pe$var_fpr),
        support_recovery = as.integer(pe$support_recovery),
        exact_recovery = as.integer(pe$exact_recovery),
        strict_exact = as.integer(pe$strict_exact),
        functional_exact = as.integer(pe$functional_exact),
        exp_err = as.numeric(pe$exp_err),
        test_rmse = as.numeric(pe$test_rmse),
        test_r2 = as.numeric(pe$test_r2),
        stage2a_sec = as.numeric(chk$meta$stage2a_sec),
        roundtrip_err = 0.0,
        formula = as.character(pe$formula),
        stringsAsFactors = FALSE
      ))
    }
  }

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
    post_uq_method = "none",
    verbose = FALSE
  )
  stage2a_sec <- as.numeric(proc.time()[[3]] - t0)
  model <- ms$model
  nested_ok <- isTRUE(verify_strict_mpm_nesting(model))
  stopifnot(nested_ok)

  post_eval <- evaluate_benchmark_state(model, benchmark, dat, x_te_t)
  pmap_before <- build_mpm_param_map(model)
  k_free <- as.integer(pmap_before$k_free)
  theta_before <- as.numeric(pmap_before$theta_init)

  torch::with_no_grad({
    pred_before <- if (benchmark == "sindy_3d") {
      as.matrix(model(x_te_t, MPM = TRUE)$cpu())
    } else {
      as.numeric(model(x_te_t, MPM = TRUE)$squeeze()$cpu())
    }
  })

  # Snapshot pre/raw stats AFTER computing Stage II-a predictions without mutating model
  meta_list <- list(
    benchmark = benchmark,
    seed = as.integer(seed),
    std_val = std_val,
    git_sha = git_sha,
    k_free = k_free,
    nested_ok = nested_ok,
    best_restart = as.integer(ms$best_restart),
    stage2a_sec = round(stage2a_sec, 2),
    post_eval = post_eval,
    dat = dat
  )
  save_stage2a_model(model, model_pt, meta_rds, meta_list)

  # Strict round-trip fidelity verification
  reloaded <- load_stage2a_model(model_pt, meta_rds)
  stopifnot(isTRUE(verify_strict_mpm_nesting(reloaded$model)))
  pmap_after <- build_mpm_param_map(reloaded$model)
  stopifnot(identical(k_free, as.integer(pmap_after$k_free)))
  theta_err <- if (k_free > 0L) max(abs(theta_before - as.numeric(pmap_after$theta_init))) else 0.0
  torch::with_no_grad({
    pred_after <- if (benchmark == "sindy_3d") {
      as.matrix(reloaded$model(x_te_t, MPM = TRUE)$cpu())
    } else {
      as.numeric(reloaded$model(x_te_t, MPM = TRUE)$squeeze()$cpu())
    }
  })
  pred_err <- max(abs(pred_before - pred_after))
  roundtrip_err <- max(pred_err, theta_err)
  stopifnot(is.finite(roundtrip_err), roundtrip_err < 1e-6)

  data.frame(
    benchmark = benchmark,
    seed = as.integer(seed),
    git_sha = as.character(git_sha),
    k_free = k_free,
    nested_ok = nested_ok,
    best_restart = as.integer(ms$best_restart),
    edges = as.integer(post_eval$edges),
    terms = as.integer(post_eval$terms),
    var_tpr = as.numeric(post_eval$var_tpr),
    var_fpr = as.numeric(post_eval$var_fpr),
    support_recovery = as.integer(post_eval$support_recovery),
    exact_recovery = as.integer(post_eval$exact_recovery),
    strict_exact = as.integer(post_eval$strict_exact),
    functional_exact = as.integer(post_eval$functional_exact),
    exp_err = as.numeric(post_eval$exp_err),
    test_rmse = as.numeric(post_eval$test_rmse),
    test_r2 = as.numeric(post_eval$test_r2),
    stage2a_sec = round(stage2a_sec, 2),
    roundtrip_err = roundtrip_err,
    formula = as.character(post_eval$formula),
    stringsAsFactors = FALSE
  )
}

existing_idx <- if (file.exists(index_csv)) {
  tryCatch(utils::read.csv(index_csv, stringsAsFactors = FALSE), error = function(e) NULL)
} else {
  NULL
}

for (bm in bms_to_run) {
  wave_size <- max(1L, n_workers)
  wave_starts <- seq.int(1L, length(seeds_vec), by = wave_size)

  for (wi in seq_along(wave_starts)) {
    w_s <- wave_starts[wi]
    w_e <- min(length(seeds_vec), w_s + wave_size - 1L)
    w_seeds <- seeds_vec[w_s:w_e]

    # Quick skip check only when BOTH index row AND files exist on disk
    todo_seeds <- integer(0)
    for (s_val in w_seeds) {
      pt_p <- file.path(base_dir, "models", bm, sprintf("seed_%03d_model.pt", s_val))
      rds_p <- file.path(base_dir, "models", bm, sprintf("seed_%03d_meta.rds", s_val))
      in_idx <- !is.null(existing_idx) && any(
        existing_idx$benchmark == bm &
          existing_idx$seed == s_val &
          !is.na(existing_idx$nested_ok) &
          as.logical(existing_idx$nested_ok)
      )
      if (!(file.exists(pt_p) && file.exists(rds_p) && in_idx)) {
        todo_seeds <- c(todo_seeds, s_val)
      }
    }
    if (length(todo_seeds) == 0L) next

    t_w <- proc.time()[[3]]
    if (length(todo_seeds) == 1L || n_workers <= 1L) {
      res_list <- lapply(todo_seeds, function(sv) {
        cache_one_stage2a_seed(bm, sv, git_sha, base_dir)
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
        parallel::clusterExport(cl, varlist = "cache_one_stage2a_seed", envir = .GlobalEnv)
        parallel::parLapplyLB(
          cl, todo_seeds,
          function(sv, b, g, d) {
            last_err <- NULL
            for (att in 1:2) {
              gc(verbose = FALSE)
              out_att <- tryCatch(cache_one_stage2a_seed(b, sv, g, d), error = function(e) e)
              if (!inherits(out_att, "error")) return(out_att)
              last_err <- out_att
            }
            stop(last_err)
          },
          b = bm, g = git_sha, d = base_dir
        )
      }, finally = {
        try(parallel::stopCluster(cl), silent = TRUE)
        gc(verbose = FALSE)
      })
    }

    wave_df <- do.call(rbind, res_list)
    stopifnot(all(as.logical(wave_df$nested_ok)), all(wave_df$roundtrip_err < 1e-6))

    if (!is.null(existing_idx) && nrow(existing_idx) > 0L) {
      keep <- !(existing_idx$benchmark == bm & existing_idx$seed %in% wave_df$seed)
      existing_idx <- rbind(existing_idx[keep, , drop = FALSE], wave_df)
    } else {
      existing_idx <- wave_df
    }
    existing_idx <- existing_idx[order(existing_idx$benchmark, existing_idx$seed), , drop = FALSE]
    write_csv_atomic(existing_idx, index_csv)

    sub_bm <- existing_idx[existing_idx$benchmark == bm & existing_idx$seed %in% seeds_vec, , drop = FALSE]
    message(sprintf(
      "[Stage2a Cache | %s | wave %d/%d] seeds=%s in %.1fs (%d/%d | nested=%.2f | supp=%.2f | exact=%.2f | max_rt_err=%.2e)",
      bm, wi, length(wave_starts), paste(todo_seeds, collapse = ","), proc.time()[[3]] - t_w,
      nrow(sub_bm), length(seeds_vec),
      mean(as.logical(sub_bm$nested_ok)), mean(sub_bm$support_recovery),
      mean(sub_bm$exact_recovery), max(sub_bm$roundtrip_err)
    ))
    flush.console()
  }
}
