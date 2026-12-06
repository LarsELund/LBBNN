#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/validate_snap_fix_gate.R
# Phase 1.3 Gate: Verify fixed snap_bottom_up_laplace() across
# kepler (seeds 1:10) and sindy_3d, kepler_real, friedman_3layer (seeds 1:5).
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})

source("inst/scripts/option_a_final_helpers.R", local = FALSE)
verify_v12_split_parity()

out_dir <- "results_option_a_final_100seeds"
gate_csv <- file.path(out_dir, "snap_fix_gate.csv")
gate_sum_csv <- file.path(out_dir, "snap_fix_gate_summary.csv")
git_sha <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE)[1L], error = function(e) "UNCOMMITTED")

gate_specs <- list(
  kepler = 1:10,
  sindy_3d = 1:5,
  kepler_real = 1:5,
  friedman_3layer = 1:5
)

for (bm in names(gate_specs)) {
  run_final_wave_seeds(
    benchmark = bm,
    seeds_vec = gate_specs[[bm]],
    csv_path = gate_csv,
    git_sha = git_sha,
    n_workers = 5L,
    wave_size = 5L,
    std_val = 5.0,
    lambda_lr_mult = 2.5
  )
}

df <- utils::read.csv(gate_csv, stringsAsFactors = FALSE)
stopifnot(nrow(df) == 25L, all(as.logical(df$nested_ok)))

sum_rows <- list()
for (bm in names(gate_specs)) {
  sub <- df[df$benchmark == bm, , drop = FALSE]
  ex_col <- if (bm == "friedman_3layer") sub$strict_exact_post else sub$exact_post
  sum_rows[[bm]] <- data.frame(
    benchmark = bm,
    n = nrow(sub),
    support_rec = mean(sub$support_recovery),
    exact_pre = mean(sub$exact_pre),
    exact_post = mean(ex_col),
    func_exact_post = if (bm == "friedman_3layer") mean(sub$functional_exact_post) else mean(ex_col),
    mean_var_tpr = mean(sub$var_tpr),
    mean_var_fpr = mean(sub$var_fpr),
    mean_exp_err_pre = if (bm %in% c("kepler", "kepler_real")) mean(sub$exp_err_pre) else NA_real_,
    mean_exp_err_post = if (bm %in% c("kepler", "kepler_real")) mean(sub$exp_err_post) else NA_real_,
    mean_rmse_post = mean(sub$test_rmse_post),
    mean_r2_post = mean(sub$test_r2_post),
    mean_pi95_cov = mean(sub$pi95_cov),
    mean_edges = mean(sub$edges),
    nested_rate = mean(as.logical(sub$nested_ok)),
    stringsAsFactors = FALSE
  )
}
sum_df <- do.call(rbind, sum_rows)
write_csv_atomic(sum_df, gate_sum_csv)
print(sum_df, digits = 4, row.names = FALSE)

checks <- list()
sk <- sum_rows[["kepler"]]
checks[["kepler_supp"]]    <- (sk$support_rec == 1.0)
checks[["kepler_exact"]]   <- (sk$exact_post >= 0.80)
checks[["kepler_exp_err"]] <- (sk$mean_exp_err_post < 0.001)
checks[["kepler_rmse"]]    <- (sk$mean_rmse_post <= 0.0052)

ss <- sum_rows[["sindy_3d"]]
checks[["sindy_exact"]]    <- (ss$exact_post == 1.0)
checks[["sindy_fpr"]]      <- (ss$mean_var_fpr == 0.0)

sr <- sum_rows[["kepler_real"]]
checks[["real_exact"]]     <- (sr$exact_post >= 0.60)
checks[["real_rmse"]]      <- (sr$mean_rmse_post <= 0.020)

sf <- sum_rows[["friedman_3layer"]]
checks[["fried_strict"]]   <- (sf$exact_post >= 0.60)
checks[["fried_fpr"]]      <- (sf$mean_var_fpr == 0.0)

checks[["all_nested"]]     <- all(as.logical(df$nested_ok))
checks[["no_na_core"]]     <- all(
  is.finite(df$edges) & is.finite(df$terms) & is.finite(df$var_tpr) &
    is.finite(df$var_fpr) & is.finite(df$support_recovery) &
    is.finite(df$exact_post) & is.finite(df$test_rmse_post) &
    is.finite(df$test_r2_post) & is.finite(df$pi95_cov) &
    is.finite(df$pi95_width) & is.finite(df$test_nll) &
    is.finite(df$sigma_hat_post)
)

passed <- all(unlist(checks))
if (!isTRUE(passed)) {
  fail_lines <- c(
    "# Phase 1 Gate Failure Report",
    "",
    "Failed checks:",
    paste0("- ", names(checks)[!unlist(checks)]),
    "",
    "## Summary",
    utils::capture.output(print(sum_df, digits = 4, row.names = FALSE)),
    "",
    "## Per-Seed Gate Rows",
    utils::capture.output(print(df[, c("benchmark", "seed", "support_recovery", "exact_pre", "exact_post", "exp_err_post", "test_rmse_post", "edges", "formula_post")], digits = 4, row.names = FALSE))
  )
  writeLines(fail_lines, file.path(out_dir, "GATE_FAILURE_REPORT.md"))
  stop("[GATE FAILED] See ", file.path(out_dir, "GATE_FAILURE_REPORT.md"))
}

message(sprintf(
  "[GATE PASSED] kepler exact=%.2f (exp_err=%.6f), sindy exact=%.2f, kepler_real exact=%.2f, friedman strict=%.2f",
  sk$exact_post, sk$mean_exp_err_post, ss$exact_post, sr$exact_post, sf$exact_post
))
