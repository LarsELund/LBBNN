#!/usr/bin/env Rscript
# ==============================================================================
# tests_current/run_fullcov_vi_final_100seeds.R
# Phase 2: Overnight 4 x 100-seed Continuous Suite with Default Full-Covariance
# Cholesky VI + Exact CAVI q*(sigma_eps^2) Conditional Posterior Post-Training
# Usage: Rscript tests_current/run_fullcov_vi_final_100seeds.R <benchmark|all>
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

args <- commandArgs(trailingOnly = TRUE)
target_bm <- if (length(args) >= 1L) args[1L] else "all"
all_bms <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
if (target_bm == "all") {
  bms_to_run <- all_bms
} else {
  stopifnot(target_bm %in% all_bms)
  bms_to_run <- target_bm
}

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})

source("tests_current/option_a_final_helpers.R", local = FALSE)
verify_v12_split_parity()

git_sha <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE)[1L], error = function(e) "UNCOMMITTED")
out_dir <- "results_fullcov_vi_final_100seeds"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

for (bm in bms_to_run) {
  csv_path <- file.path(out_dir, paste0(bm, "_100seeds.csv"))
  df_res <- run_final_wave_seeds(
    benchmark = bm,
    seeds_vec = 1:100,
    csv_path = csv_path,
    git_sha = git_sha,
    n_workers = 5L,
    wave_size = 5L,
    std_val = 5.0,
    lambda_lr_mult = 2.5
  )
  sub <- df_res[df_res$benchmark == bm, , drop = FALSE]
  stopifnot(
    nrow(sub) == 100L,
    setequal(as.integer(sub$seed), 1:100),
    all(as.logical(sub$nested_ok)),
    all(is.finite(sub$test_rmse_post)),
    all(is.finite(sub$pi95_cov)),
    all(is.finite(sub$test_nll))
  )
  message(sprintf(
    "[FINAL 100-SEED FULLCOV-VI COMPLETE: %s] git_sha=%s | supp=%.3f | exact=%.3f | pi95=%.3f | ci95_mean=%s | nll=%.4f | rmse=%.4f",
    bm, git_sha, mean(sub$support_recovery),
    mean(if (bm == "friedman_3layer") sub$strict_exact_post else sub$exact_post),
    mean(sub$pi95_cov),
    if (all(!is.finite(sub$ci95_mean_cov))) "NA" else sprintf("%.3f", mean(sub$ci95_mean_cov, na.rm = TRUE)),
    mean(sub$test_nll), mean(sub$test_rmse_post)
  ))
}
