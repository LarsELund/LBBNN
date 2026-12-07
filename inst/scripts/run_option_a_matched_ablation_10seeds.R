#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_option_a_matched_ablation_10seeds.R
# Phase 3: Matched 10-Seed Stage-I vs. Stage-II Ablation (C0 Settings)
# Runs A_Stage1_RawMPM and B_Stage2_FixedMaskMAP once per (benchmark, seed)
# and joins C_UnifiedPrune_PreSnap & D_UnifiedPrune_PostSnap from Phase 2.
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})

source("inst/scripts/option_a_final_helpers.R", local = FALSE)
verify_v12_split_parity()

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1L) args[1L] else "results_option_a_final_100seeds"
abl_raw_csv <- file.path(out_dir, "ablation_c0_ab_raw.csv")
abl_csv <- file.path(out_dir, "ablation_c0_10seeds.csv")
abl_sum_csv <- file.path(out_dir, "ablation_c0_summary.csv")
git_sha <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE)[1L], error = function(e) "UNCOMMITTED")

run_ab_ablation_seed <- function(benchmark, seed, gsha, k_win) {
  spec <- get_c0_benchmark_spec(benchmark = benchmark, seed = seed, std_val = 5.0)
  dat <- spec$dat
  x_tr_t <- torch::torch_tensor(dat$x_train, dtype = torch::torch_float32(), device = "cpu")
  y_tr_t <- torch::torch_tensor(dat$y_train, dtype = torch::torch_float32(), device = "cpu")
  x_te_t <- torch::torch_tensor(dat$x_test, dtype = torch::torch_float32(), device = "cpu")
  train_dl <- torch::dataloader(
    torch::tensor_dataset(x_tr_t, y_tr_t),
    batch_size = min(128L, nrow(dat$x_train)),
    shuffle = TRUE
  )
  train_full <- LBBNN:::extract_dl_tensors(train_dl, device = "cpu")

  t0 <- proc.time()[[3]]
  sub_seed <- as.integer(seed) * 100L + as.integer(k_win)
  set.seed(sub_seed)
  torch::torch_manual_seed(sub_seed)
  m_k <- spec$model_factory()
  s1_k <- LBBNN:::run_stage1_vi(
    epochs = 600L, LBBNN = m_k, lr = 0.02, train_dl = train_dl,
    device = "cpu", kl_warmup_frac = 0.30, var_mode = "jeffreys_profile",
    burnin_frac = 0.00, train_full = train_full, lr_schedule = "cosine",
    elbo_mc_draws = 20L, lambda_lr_mult = 2.5, verbose = FALSE
  )
  t_s1 <- proc.time()[[3]] - t0

  # Stage A: A_Stage1_RawMPM (same Stage-2 winning restart k_win, post_mode = "none")
  m_a_saved <- LBBNN:::snapshot_mpm_state(m_k)
  LBBNN:::run_stage2_post(LBBNN = m_k, train_dl = train_full, device = "cpu", post_mode = "none", post_uq_method = "none")
  nested_a <- isTRUE(verify_strict_mpm_nesting(m_k))
  ev_a <- evaluate_benchmark_state(m_k, benchmark, dat, x_te_t)

  # Stage B: B_Stage2_FixedMaskMAP (same restart k_win, snap_rationals = FALSE, zero structural pruning)
  t_b0 <- proc.time()[[3]]
  LBBNN:::restore_mpm_state(m_k, m_k$raw_mpm_snapshot)
  clear_snapped_rationals(m_k)
  LBBNN:::run_stage2_post(
    LBBNN = m_k, train_dl = train_full, val_dl = train_full,
    device = "cpu", debias_epochs = 150L, snap_rationals = FALSE,
    prior_sd_post = 5.0, var_mode = "jeffreys_profile",
    sigma2_hat = s1_k$sigma2_hat,
    post_mode = "fixed_mask_map", post_uq_method = "none", verbose = FALSE
  )
  t_b <- (proc.time()[[3]] - t_b0) + t_s1
  nested_b <- isTRUE(verify_strict_mpm_nesting(m_k))
  ev_b <- evaluate_benchmark_state(m_k, benchmark, dat, x_te_t)
  stopifnot(identical(as.integer(ev_a$edges), as.integer(ev_b$edges)))

  make_row <- function(stage_lbl, best_r, nested_fl, ev, sec_val) {
    data.frame(
      benchmark = benchmark,
      seed = as.integer(seed),
      stage = stage_lbl,
      git_sha = as.character(gsha),
      best_restart = as.integer(best_r),
      edges = as.integer(ev$edges),
      terms = as.integer(ev$terms),
      active_exp = as.integer(ev$active_exp),
      nested_ok = isTRUE(nested_fl),
      var_tpr = as.numeric(ev$var_tpr),
      var_fpr = as.numeric(ev$var_fpr),
      support_recovery = as.integer(ev$support_recovery),
      strict_exact = as.integer(if (benchmark == "friedman_3layer") ev$strict_exact else ev$exact_recovery),
      functional_exact = as.integer(if (benchmark == "friedman_3layer") ev$functional_exact else ev$exact_recovery),
      exp_err = as.numeric(ev$exp_err),
      test_rmse = as.numeric(ev$test_rmse),
      test_r2 = as.numeric(ev$test_r2),
      sec = round(sec_val, 2),
      formula = as.character(ev$formula),
      stringsAsFactors = FALSE
    )
  }

  rbind(
    make_row("A_Stage1_RawMPM", k_win, nested_a, ev_a, t_s1),
    make_row("B_Stage2_FixedMaskMAP", k_win, nested_b, ev_b, t_b)
  )
}

benchmarks <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")
# Force fresh recomputation of A & B on the exact Stage-2 winning restart
if (file.exists(abl_raw_csv)) unlink(abl_raw_csv)
existing_ab <- NULL

for (bm in benchmarks) {
  d2_bm <- utils::read.csv(file.path(out_dir, paste0(bm, "_100seeds.csv")), stringsAsFactors = FALSE)
  d2_bm <- d2_bm[d2_bm$seed %in% 1:10, , drop = FALSE]
  stopifnot(nrow(d2_bm) == 10L)
  win_map <- stats::setNames(as.integer(d2_bm$best_restart), as.character(d2_bm$seed))

  for (wave in list(1:5, 6:10)) {
    done_s <- integer(0)
    if (!is.null(existing_ab) && nrow(existing_ab) > 0L) {
      sub_done <- existing_ab[
        existing_ab$benchmark == bm &
          existing_ab$stage == "B_Stage2_FixedMaskMAP" &
          as.logical(existing_ab$nested_ok) &
          is.finite(existing_ab$test_rmse),
        ,
        drop = FALSE
      ]
      done_s <- as.integer(sub_done$seed)
    }
    todo_s <- setdiff(wave, done_s)
    if (length(todo_s) == 0L) next

    cl <- parallel::makePSOCKcluster(min(5L, length(todo_s)))
    res_l <- tryCatch({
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
        cl, todo_s,
        function(s_val, bm_val, gsha_val, wmap, fn_run) {
          k_win_s <- as.integer(wmap[[as.character(s_val)]])
          last_err <- NULL
          for (att in 1:2) {
            gc(verbose = FALSE)
            out <- tryCatch(fn_run(bm_val, s_val, gsha_val, k_win_s), error = function(e) e)
            if (!inherits(out, "error")) return(out)
            last_err <- out
          }
          stop(last_err)
        },
        bm_val = bm, gsha_val = git_sha, wmap = win_map, fn_run = run_ab_ablation_seed
      )
    }, finally = {
      try(parallel::stopCluster(cl), silent = TRUE)
      gc(verbose = FALSE)
    })

    w_df <- do.call(rbind, res_l)
    if (!is.null(existing_ab) && nrow(existing_ab) > 0L) {
      keep <- !(existing_ab$benchmark == bm & existing_ab$seed %in% todo_s)
      existing_ab <- rbind(existing_ab[keep, , drop = FALSE], w_df)
    } else {
      existing_ab <- w_df
    }
    existing_ab <- existing_ab[order(existing_ab$benchmark, existing_ab$stage, existing_ab$seed), , drop = FALSE]
    write_csv_atomic(existing_ab, abl_raw_csv)
    message(sprintf("[Ablation AB | %s] completed seeds=%s", bm, paste(todo_s, collapse = ",")))
  }
}

# Join Phase 2 C_UnifiedPrune_PreSnap & D_UnifiedPrune_PostSnap for seeds 1:10
cd_rows <- list()
for (bm in benchmarks) {
  p2_path <- file.path(out_dir, paste0(bm, "_100seeds.csv"))
  stopifnot(file.exists(p2_path))
  d2 <- utils::read.csv(p2_path, stringsAsFactors = FALSE)
  d2 <- d2[d2$seed %in% 1:10, , drop = FALSE]
  stopifnot(nrow(d2) == 10L)

  cd_rows[[length(cd_rows) + 1L]] <- data.frame(
    benchmark = bm,
    seed = as.integer(d2$seed),
    stage = "C_UnifiedPrune_PreSnap",
    git_sha = as.character(d2$git_sha),
    best_restart = as.integer(d2$best_restart),
    edges = as.integer(d2$pre_edges),
    terms = as.integer(d2$pre_terms),
    active_exp = as.integer(d2$pre_active_exp),
    nested_ok = as.logical(d2$nested_ok),
    var_tpr = as.numeric(d2$pre_var_tpr),
    var_fpr = as.numeric(d2$pre_var_fpr),
    support_recovery = as.integer(d2$pre_support_recovery),
    strict_exact = as.integer(if (bm == "friedman_3layer") d2$strict_exact_pre else d2$exact_pre),
    functional_exact = as.integer(if (bm == "friedman_3layer") d2$functional_exact_pre else d2$exact_pre),
    exp_err = as.numeric(d2$exp_err_pre),
    test_rmse = as.numeric(d2$test_rmse_pre),
    test_r2 = as.numeric(d2$test_r2_pre),
    sec = as.numeric(d2$sec),
    formula = as.character(d2$formula_pre),
    stringsAsFactors = FALSE
  )
  cd_rows[[length(cd_rows) + 1L]] <- data.frame(
    benchmark = bm,
    seed = as.integer(d2$seed),
    stage = "D_UnifiedPrune_PostSnap",
    git_sha = as.character(d2$git_sha),
    best_restart = as.integer(d2$best_restart),
    edges = as.integer(d2$edges),
    terms = as.integer(d2$terms),
    active_exp = as.integer(d2$active_exp),
    nested_ok = as.logical(d2$nested_ok),
    var_tpr = as.numeric(d2$var_tpr),
    var_fpr = as.numeric(d2$var_fpr),
    support_recovery = as.integer(d2$support_recovery),
    strict_exact = as.integer(if (bm == "friedman_3layer") d2$strict_exact_post else d2$exact_post),
    functional_exact = as.integer(if (bm == "friedman_3layer") d2$functional_exact_post else d2$exact_post),
    exp_err = as.numeric(d2$exp_err_post),
    test_rmse = as.numeric(d2$test_rmse_post),
    test_r2 = as.numeric(d2$test_r2_post),
    sec = as.numeric(d2$sec),
    formula = as.character(d2$formula_post),
    stringsAsFactors = FALSE
  )
}

abl_all <- rbind(existing_ab, do.call(rbind, cd_rows))
stage_order <- c("A_Stage1_RawMPM", "B_Stage2_FixedMaskMAP", "C_UnifiedPrune_PreSnap", "D_UnifiedPrune_PostSnap")
abl_all <- abl_all[order(match(abl_all$benchmark, benchmarks), match(abl_all$stage, stage_order), abl_all$seed), , drop = FALSE]
stopifnot(nrow(abl_all) == 160L, all(as.logical(abl_all$nested_ok)))
for (bm_chk in benchmarks) {
  for (s_chk in 1:10) {
    sub_chk <- abl_all[abl_all$benchmark == bm_chk & abl_all$seed == s_chk, , drop = FALSE]
    e_a <- sub_chk$edges[sub_chk$stage == "A_Stage1_RawMPM"]
    e_b <- sub_chk$edges[sub_chk$stage == "B_Stage2_FixedMaskMAP"]
    e_c <- sub_chk$edges[sub_chk$stage == "C_UnifiedPrune_PreSnap"]
    e_d <- sub_chk$edges[sub_chk$stage == "D_UnifiedPrune_PostSnap"]
    stopifnot(e_a == e_b, e_b >= e_c, e_c == e_d)
  }
}
write_csv_atomic(abl_all, abl_csv)

sum_rows <- list()
for (bm in benchmarks) {
  for (st in stage_order) {
    sub <- abl_all[abl_all$benchmark == bm & abl_all$stage == st, , drop = FALSE]
    sum_rows[[length(sum_rows) + 1L]] <- data.frame(
      benchmark = bm,
      stage = st,
      n = nrow(sub),
      edges = mean(sub$edges),
      terms = mean(sub$terms),
      active_exp = mean(sub$active_exp),
      var_tpr = mean(sub$var_tpr),
      var_fpr = mean(sub$var_fpr),
      support_recovery = mean(sub$support_recovery),
      strict_exact = mean(sub$strict_exact),
      functional_exact = mean(sub$functional_exact),
      exp_err = if (all(!is.finite(sub$exp_err))) NA_real_ else mean(sub$exp_err[is.finite(sub$exp_err)]),
      test_rmse = mean(sub$test_rmse),
      test_r2 = mean(sub$test_r2),
      nested_ok = mean(as.logical(sub$nested_ok)),
      stringsAsFactors = FALSE
    )
  }
}
sum_abl <- do.call(rbind, sum_rows)
write_csv_atomic(sum_abl, abl_sum_csv)
print(sum_abl, digits = 4, row.names = FALSE)
message("[Phase 3 DONE] Wrote ablation_c0_10seeds.csv and ablation_c0_summary.csv (160/160 rows).")
