#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_option_a_gate_5seeds.R
# Phase 2: Bounded Conditional Self-Refinement Gate (Seeds 1:5 x 4 Benchmarks)
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})
torch::torch_set_num_threads(1L)

source("inst/scripts/option_a_helpers.R", local = FALSE)

out_dir <- "results_option_a_100seeds"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
gate_csv <- file.path(out_dir, "gate_5seeds.csv")
gate_sum_csv <- file.path(out_dir, "gate_summary.csv")
win_rds <- file.path(out_dir, "winning_config.rds")
win_csv <- file.path(out_dir, "winning_config.csv")
abort_md <- file.path(out_dir, "MORNING_REPORT.md")

benchmarks <- c("kepler", "kepler_real", "friedman_3layer", "sindy_3d")

summarize_gate_candidate <- function(df_all, cid) {
  d <- df_all[df_all$config_id == cid, , drop = FALSE]
  rows <- lapply(benchmarks, function(bm) {
    sb <- d[d$benchmark == bm, , drop = FALSE]
    ex_col <- if (bm == "friedman_3layer") sb$strict_exact_post else sb$exact_post
    fn_col <- if (bm == "friedman_3layer") sb$functional_exact_post else sb$exact_post
    data.frame(
      config_id = cid,
      benchmark = bm,
      burnin_frac = sb$burnin_frac[1],
      kl_warmup_frac = sb$kl_warmup_frac[1],
      std = sb$std[1],
      lambda_lr_mult = sb$lambda_lr_mult[1],
      n = nrow(sb),
      all_nested_ok = all(!is.na(sb$nested_ok) & as.logical(sb$nested_ok)),
      any_na_rmse = any(!is.finite(sb$test_rmse_post)),
      raw_edges_mean = mean(sb$raw_edges),
      edges_mean = mean(sb$edges),
      raw_terms_mean = mean(sb$raw_terms),
      terms_mean = mean(sb$terms),
      var_tpr_mean = mean(sb$var_tpr),
      var_fpr_mean = mean(sb$var_fpr),
      support_rec_mean = mean(sb$support_recovery),
      exact_post_mean = mean(ex_col),
      strict_exact_post_mean = if (bm == "friedman_3layer") mean(sb$strict_exact_post) else NA_real_,
      functional_exact_post_mean = if (bm == "friedman_3layer") mean(sb$functional_exact_post) else NA_real_,
      exp_err_post_mean = if (bm %in% c("kepler", "kepler_real")) mean(sb$exp_err_post) else NA_real_,
      test_rmse_post_mean = mean(sb$test_rmse_post),
      test_r2_post_mean = mean(sb$test_r2_post),
      sec_mean = mean(sb$sec),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

check_gate1_pass <- function(sum_df) {
  tol <- 1e-9
  row_b <- function(bm) sum_df[sum_df$benchmark == bm, , drop = FALSE]
  rk <- row_b("kepler")
  rr <- row_b("kepler_real")
  rf <- row_b("friedman_3layer")
  rs <- row_b("sindy_3d")
  if (any(c(nrow(rk), nrow(rr), nrow(rf), nrow(rs)) != 1L)) return(FALSE)

  ok_valid <- all(sum_df$n == 5L) && all(sum_df$all_nested_ok) && !any(sum_df$any_na_rmse)
  ok_k <- (rk$support_rec_mean >= 1.0 - tol) && (rk$exact_post_mean >= 0.80 - tol) &&
    (rk$edges_mean <= 6.0 + tol) && (rk$test_rmse_post_mean <= 0.0055 + tol)
  ok_s <- (rs$support_rec_mean >= 1.0 - tol) && (rs$exact_post_mean >= 0.80 - tol) &&
    (rs$var_fpr_mean <= tol) && (rs$test_rmse_post_mean <= 0.052 + tol)
  ok_f <- (rf$var_tpr_mean >= 1.0 - tol) && (rf$var_fpr_mean <= tol) &&
    (rf$strict_exact_post_mean >= 0.60 - tol) && (rf$test_rmse_post_mean <= 1.15 + tol)
  ok_r <- (rr$exact_post_mean >= 0.60 - tol) && (rr$test_rmse_post_mean <= 0.020 + tol)

  list(
    passed = isTRUE(ok_valid && ok_k && ok_s && ok_f && ok_r),
    details = c(valid = ok_valid, kepler = ok_k, sindy_3d = ok_s, friedman_3layer = ok_f, kepler_real = ok_r)
  )
}

score_candidate_row <- function(sum_df) {
  tol <- 1e-9
  row_b <- function(bm) sum_df[sum_df$benchmark == bm, , drop = FALSE]
  rk <- row_b("kepler")
  rr <- row_b("kepler_real")
  rf <- row_b("friedman_3layer")
  rs <- row_b("sindy_3d")

  ok_valid <- all(sum_df$n == 5L) && all(sum_df$all_nested_ok) && !any(sum_df$any_na_rmse)
  eligible <- isTRUE(ok_valid) &&
    (rk$exact_post_mean >= 0.80 - tol) &&
    (rs$exact_post_mean >= 0.80 - tol) &&
    (rf$strict_exact_post_mean >= 0.60 - tol) &&
    (rr$exact_post_mean >= 0.40 - tol)

  composite <- 0.25 * (
    rk$exact_post_mean + rr$exact_post_mean + rf$strict_exact_post_mean + rs$exact_post_mean
  )
  data.frame(
    config_id = sum_df$config_id[1],
    burnin_frac = sum_df$burnin_frac[1],
    kl_warmup_frac = sum_df$kl_warmup_frac[1],
    std = sum_df$std[1],
    lambda_lr_mult = sum_df$lambda_lr_mult[1],
    eligible = eligible,
    composite_score = composite,
    friedman_var_tpr = rf$var_tpr_mean,
    mean_support_recovery = mean(sum_df$support_rec_mean),
    mean_post_edges = mean(sum_df$edges_mean),
    kepler_exact = rk$exact_post_mean,
    kepler_real_exact = rr$exact_post_mean,
    friedman_strict_exact = rf$strict_exact_post_mean,
    friedman_func_exact = rf$functional_exact_post_mean,
    sindy_exact = rs$exact_post_mean,
    stringsAsFactors = FALSE
  )
}

if (sys.nframe() == 0L) {
  message("=== Verifying V12 data-generation & split parity ===")
  verify_v12_split_parity()

  existing_gate <- if (file.exists(gate_csv)) {
    tryCatch(utils::read.csv(gate_csv, stringsAsFactors = FALSE), error = function(e) NULL)
  } else {
    NULL
  }

  # Seed C0 from existing 5-seed diagnostics (re-scored with strict Friedman check)
  need_c0 <- is.null(existing_gate) || sum(existing_gate$config_id == "C0") != 20L
  if (need_c0) {
    c0_df <- rescore_c0_from_diagnostics("results_diagnostics/option_a_5seeds.csv")
    if (!is.null(existing_gate) && nrow(existing_gate) > 0L) {
      existing_gate <- rbind(existing_gate[existing_gate$config_id != "C0", , drop = FALSE], c0_df)
    } else {
      existing_gate <- c0_df
    }
    existing_gate <- existing_gate[order(existing_gate$config_id, existing_gate$benchmark, existing_gate$seed), , drop = FALSE]
    write_csv_atomic(existing_gate, gate_csv)
    message("[Gate] Seeded C0 (20 rows) from results_diagnostics/option_a_5seeds.csv")
  }

  # Gate 1: Run Candidate C1 (burnin_frac = 0.15, kl_warmup_frac = 0.35, lambda_lr_mult = 2.5)
  message("=== Gate 1: Evaluating C1 (burnin=0.15, kl_warmup=0.35, lambda_lr_mult=2.5) across seeds 1:5 ===")
  for (bm in benchmarks) {
    existing_gate <- run_wave_seeds(
      benchmark = bm, seeds_vec = 1:5,
      config_id = "C1", burnin_frac = 0.15, kl_warmup_frac = 0.35,
      csv_path = gate_csv, n_workers = 5L, wave_size = 5L
    )
  }

  sum_c0 <- summarize_gate_candidate(existing_gate, "C0")
  sum_c1 <- summarize_gate_candidate(existing_gate, "C1")
  g1 <- check_gate1_pass(sum_c1)
  message(sprintf("[Gate 1 C1 Check] passed=%s | %s", g1$passed, paste(names(g1$details), g1$details, sep = "=", collapse = ", ")))

  tested_ids <- c("C0", "C1")
  gate1_passed <- isTRUE(g1$passed)

  if (!gate1_passed) {
    rf1 <- sum_c1[sum_c1$benchmark == "friedman_3layer", , drop = FALSE]
    if (rf1$var_tpr_mean < 1.0 - 1e-9) {
      message("=== Gate 2 (Branch 2a): C1 dropped x3; evaluating C2a (burnin=0.25, kl_warmup=0.35) ===")
      c2_id <- "C2a"; c2_bf <- 0.25; c2_kwf <- 0.35
    } else {
      message("=== Gate 2 (Branch 2b): C1 retained x3 cleanly; evaluating C2b (burnin=0.08, kl_warmup=0.30) ===")
      c2_id <- "C2b"; c2_bf <- 0.08; c2_kwf <- 0.30
    }
    for (bm in benchmarks) {
      existing_gate <- run_wave_seeds(
        benchmark = bm, seeds_vec = 1:5,
        config_id = c2_id, burnin_frac = c2_bf, kl_warmup_frac = c2_kwf,
        csv_path = gate_csv, n_workers = 5L, wave_size = 5L
      )
    }
    tested_ids <- c(tested_ids, c2_id)
  }

  sum_list <- lapply(tested_ids, function(cid) summarize_gate_candidate(existing_gate, cid))
  all_sum_df <- do.call(rbind, sum_list)
  write_csv_atomic(all_sum_df, gate_sum_csv)

  cand_scores <- do.call(rbind, lapply(sum_list, score_candidate_row))
  cand_scores$gate1_passed <- (cand_scores$config_id == "C1") & gate1_passed
  write_csv_atomic(cand_scores, win_csv)

  message("\n=== Gate Summary Across Tested Candidates ===")
  print(cand_scores)

  if (gate1_passed) {
    win_row <- cand_scores[cand_scores$config_id == "C1", , drop = FALSE]
  } else {
    elig <- cand_scores[cand_scores$eligible, , drop = FALSE]
    if (nrow(elig) == 0L) {
      lines <- c(
        "# Option A Autonomous Gate — SAFETY ABORT",
        "",
        "No candidate in `{C0, C1, C2}` met the Hard Eligibility Floor (`kepler >= 0.80`, `sindy_3d >= 0.80`, `friedman_3layer strict >= 0.60`, `kepler_real >= 0.40`, `20/20 nested_ok`).",
        "",
        "## Gate Candidate Scores",
        "```",
        utils::capture.output(print(cand_scores)),
        "```",
        "",
        "## Per-Benchmark Gate Details",
        "```",
        utils::capture.output(print(all_sum_df)),
        "```"
      )
      writeLines(lines, abort_md)
      message("[SAFETY ABORT] No eligible universal config found. Wrote ", abort_md)
      quit(status = 2L)
    }
    ord <- order(
      -elig$composite_score,
      -elig$friedman_var_tpr,
      -elig$mean_support_recovery,
      elig$mean_post_edges
    )
    win_row <- elig[ord[1L], , drop = FALSE]
  }

  win_obj <- list(
    config_id = win_row$config_id[1],
    burnin_frac = win_row$burnin_frac[1],
    kl_warmup_frac = win_row$kl_warmup_frac[1],
    std = win_row$std[1],
    lambda_lr_mult = win_row$lambda_lr_mult[1],
    gate1_passed = gate1_passed,
    winner_metrics = win_row,
    all_candidates = cand_scores
  )
  saveRDS(win_obj, win_rds)
  message(sprintf(
    "\n[WINNER SELECTED] %s (burnin=%.2f, kl_warmup=%.2f, std=%.1f, lambda_lr_mult=%.1f, composite=%.4f)",
    win_obj$config_id, win_obj$burnin_frac, win_obj$kl_warmup_frac,
    win_obj$std, win_obj$lambda_lr_mult, win_row$composite_score[1]
  ))
}
