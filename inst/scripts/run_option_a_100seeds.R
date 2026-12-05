#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_option_a_100seeds.R
# Phase 3: Full 100-Seed Continuous Suite with Winning Universal Option A Config
# Execution Order: kepler -> sindy_3d -> kepler_real -> friedman_3layer
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})
torch::torch_set_num_threads(1L)

source("inst/scripts/option_a_helpers.R", local = FALSE)

out_dir <- "results_option_a_100seeds"
win_rds <- file.path(out_dir, "winning_config.rds")
gate_csv <- file.path(out_dir, "gate_5seeds.csv")

stopifnot(file.exists(win_rds))
win <- readRDS(win_rds)

default_order <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
args <- commandArgs(trailingOnly = TRUE)
target_benchmarks <- if (length(args) >= 1L) {
  bad <- setdiff(args, default_order)
  if (length(bad) > 0L) stop("Unknown benchmark(s): ", paste(bad, collapse = ", "))
  args
} else {
  default_order
}

message("=== Verifying V12 data-generation & split parity ===")
verify_v12_split_parity()

message(sprintf(
  "=== Running Option A 100-Seed Suite | winner=%s (burnin=%.2f, kl_warmup=%.2f, std=%.1f, lambda_lr_mult=%.1f) ===",
  win$config_id, win$burnin_frac, win$kl_warmup_frac, win$std, win$lambda_lr_mult
))

gate_df <- if (file.exists(gate_csv)) {
  tryCatch(utils::read.csv(gate_csv, stringsAsFactors = FALSE), error = function(e) NULL)
} else {
  NULL
}

for (bm in target_benchmarks) {
  csv_path <- file.path(out_dir, paste0(bm, "_option_a_100seeds.csv"))

  # Pre-populate seeds 1:5 only when winner was run directly by run_option_a_seed()
  if ((win$config_id %in% c("C1", "C2a", "C2b")) && !file.exists(csv_path) && !is.null(gate_df)) {
    sub_seed <- gate_df[gate_df$benchmark == bm & gate_df$config_id == win$config_id & gate_df$seed %in% 1:5, , drop = FALSE]
    if (nrow(sub_seed) == 5L && all(as.logical(sub_seed$nested_ok))) {
      write_csv_atomic(sub_seed[order(sub_seed$seed), , drop = FALSE], csv_path)
      message(sprintf("[%s] Pre-populated seeds 1:5 from gate_5seeds.csv (%s)", bm, win$config_id))
    }
  }

  t_bm <- proc.time()[[3]]
  df_bm_all <- run_wave_seeds(
    benchmark = bm,
    seeds_vec = 1:100,
    config_id = win$config_id,
    burnin_frac = win$burnin_frac,
    kl_warmup_frac = win$kl_warmup_frac,
    csv_path = csv_path,
    n_workers = 5L,
    wave_size = 5L,
    std_val = win$std,
    lambda_lr_mult = win$lambda_lr_mult
  )

  df_bm <- df_bm_all[df_bm_all$benchmark == bm & df_bm_all$config_id == win$config_id, , drop = FALSE]
  stopifnot(
    nrow(df_bm) == 100L,
    setequal(as.integer(df_bm$seed), 1:100),
    all(!is.na(df_bm$nested_ok) & as.logical(df_bm$nested_ok)),
    all(is.finite(df_bm$test_rmse_post))
  )

  ex_vec <- if (bm == "friedman_3layer") df_bm$strict_exact_post else df_bm$exact_post
  message(sprintf(
    "[COMPLETE %s | %.1fs] n=%d | nested=100%% | supp=%.3f | exact=%.3f | edges=%.2f | terms=%.2f | rmse=%.4f | r2=%.4f",
    bm, proc.time()[[3]] - t_bm, nrow(df_bm),
    mean(df_bm$support_recovery), mean(ex_vec),
    mean(df_bm$edges), mean(df_bm$terms),
    mean(df_bm$test_rmse_post), mean(df_bm$test_r2_post)
  ))
}
