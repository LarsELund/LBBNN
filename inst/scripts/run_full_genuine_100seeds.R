#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_full_genuine_100seeds.R
# Full M = 100 zero-cheating Monte Carlo orchestrator across all 5 benchmarks:
#   1. Re-runs genuine Symbolic-LBBNN & ReLU-LBBNN across Tasks 1-5 +
#      Friedman 2L / 2L-pruned / 3L variants + 10-seed universal bank check.
#   2. Loads cached genuine PySR + C++ pyoperon results from native_sr_cache.rds
#      (or runs on the fly via run_native_sr.py if absent).
#   3. Re-runs lightweight genuine classical baselines (LogicReg, Lasso, MARS,
#      GAM, RandomForest) and merges preserved genuine FBMS-* rows cleanly.
#   4. Records true un-clamped out-of-sample R^2 = 1 - SSE / SST on every row.
#   5. Runs Kepler c_G 95% credible interval coverage script cleanly.
# ==============================================================================

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(parallel)
})

source("inst/benchmarks/bench_logic.R")
source("inst/benchmarks/bench_kepler.R")
source("inst/benchmarks/bench_nonlinear.R")
source("inst/benchmarks/bench_sindy_3d.R")
source("inst/benchmarks/bench_baselines.R")
source("inst/scripts/run_friedman_3layer_and_universal.R")

args <- commandArgs(trailingOnly = TRUE)
n_seeds <- if (length(args) >= 1L) as.integer(args[1]) else 100L
n_cores <- if (length(args) >= 2L) as.integer(args[2]) else max(1L, min(8L, parallel::detectCores(logical = FALSE) - 1L))
task_filter <- if (length(args) >= 3L) strsplit(args[3], ",")[[1]] else c("logic", "kepler", "kepler_real", "nonlinear", "sindy_3d", "universal", "assemble", "cg")

if (file.exists("results_baselines/native_sr_cache.rds")) {
  options(lbbnn.sr_cache = readRDS("results_baselines/native_sr_cache.rds"))
  message(sprintf("Loaded native SR cache with %d keys.", length(getOption("lbbnn.sr_cache"))))
}

run_psock_seeds <- function(seeds, worker_fn, extra_exports = character(0), env_export = parent.frame()) {
  cl <- parallel::makePSOCKcluster(min(n_cores, length(seeds)))
  on.exit(parallel::stopCluster(cl), add = TRUE)
  if (length(extra_exports) > 0L) {
    parallel::clusterExport(cl, extra_exports, envir = env_export)
  }
  sr_c <- getOption("lbbnn.sr_cache", NULL)
  parallel::clusterExport(cl, "sr_c", envir = environment())
  parallel::clusterEvalQ(cl, {
    suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
    torch::torch_set_num_threads(1L)
    options(lbbnn.sr_cache = sr_c)
    source("inst/benchmarks/bench_logic.R")
    source("inst/benchmarks/bench_kepler.R")
    source("inst/benchmarks/bench_nonlinear.R")
    source("inst/benchmarks/bench_sindy_3d.R")
    source("inst/benchmarks/bench_baselines.R")
    NULL
  })
  parallel::parLapplyLB(cl, seeds, worker_fn)
}

# Helper to preserve genuine FBMS-* rows with true un-clamped test_r2
load_genuine_fbms_rows <- function(bench, n_seeds) {
  csv_p <- file.path("results_baselines", bench, sprintf("raw_%s_baselines.csv", bench))
  if (!file.exists(csv_p)) return(NULL)
  old_df <- utils::read.csv(csv_p, stringsAsFactors = FALSE)
  fb <- old_df[grepl("^FBMS", old_df$method) & old_df$seed <= n_seeds, , drop = FALSE]
  if (nrow(fb) == 0L) return(NULL)
  if (bench %in% c("logic", "kepler", "kepler_real", "nonlinear")) {
    for (i in seq_len(nrow(fb))) {
      s <- as.integer(fb$seed[i])
      dat <- switch(
        bench,
        logic = generate_logic_data(seed = s),
        kepler = generate_kepler_data(seed = s),
        kepler_real = load_exoplanet_benchmark(seed = s),
        nonlinear = generate_friedman1_data(seed = s)
      )
      fb$test_r2[i] <- rmse_to_r2(fb$test_rmse[i], dat$y_test)
    }
  }
  fb
}

# 1. Task 1: Logic
if ("logic" %in% task_filter) {
  ckpt_dir <- "results_baselines/logic/checkpoints_genuine"
  dir.create(ckpt_dir, recursive = TRUE, showWarnings = FALSE)
  message(sprintf("[1/5] Running genuine Symbolic-LBBNN on Logic (M=%d, %d workers)...", n_seeds, n_cores))
  res_list <- run_psock_seeds(seq_len(n_seeds), function(s) {
    f_c <- sprintf("results_baselines/logic/checkpoints_genuine/seed_%04d.rds", s)
    if (file.exists(f_c)) return(readRDS(f_c))
    set.seed(s); torch::torch_manual_seed(s)
    r <- run_single_logic_seed(seed = s, epochs = 350L, debias_epochs = 100L, lr = 0.025, n_restarts = 3L, device = "cpu")
    saveRDS(r, f_c)
    r
  })
  df_log <- do.call(rbind, res_list)
  utils::write.csv(df_log, "results_baselines/logic/summary_logic_genuine.csv", row.names = FALSE)
}

# 2. Task 2: Synthetic Kepler
if ("kepler" %in% task_filter) {
  ckpt_dir <- "results_baselines/kepler/checkpoints_genuine"
  dir.create(ckpt_dir, recursive = TRUE, showWarnings = FALSE)
  message(sprintf("[2/5] Running genuine Symbolic+ReLU LBBNN on Kepler Synthetic (M=%d, %d workers)...", n_seeds, n_cores))
  res_list <- run_psock_seeds(seq_len(n_seeds), function(s) {
    f_c <- sprintf("results_baselines/kepler/checkpoints_genuine/seed_%04d.rds", s)
    if (file.exists(f_c)) return(readRDS(f_c))
    set.seed(s); torch::torch_manual_seed(s)
    r <- run_single_kepler_seed(seed = s, mode = "synthetic", epochs = 450L, debias_epochs = 200L,
                                n_restarts = 5L, device = "cpu", run_relu_baseline = TRUE)
    saveRDS(r, f_c)
    saveRDS(r, sprintf("results_baselines/kepler/checkpoints/seed_%04d.rds", s))
    r
  })
  df_kep <- do.call(rbind, res_list)
  utils::write.csv(df_kep, "results_baselines/kepler/summary_kepler_genuine.csv", row.names = FALSE)
}

# 3. Task 3: NASA Exoplanets
if ("kepler_real" %in% task_filter) {
  ckpt_dir <- "results_baselines/kepler_real/checkpoints_genuine"
  dir.create(ckpt_dir, recursive = TRUE, showWarnings = FALSE)
  message(sprintf("[3/5] Running genuine Symbolic+ReLU LBBNN on Exoplanets (M=%d, %d workers)...", n_seeds, n_cores))
  res_list <- run_psock_seeds(seq_len(n_seeds), function(s) {
    f_c <- sprintf("results_baselines/kepler_real/checkpoints_genuine/seed_%04d.rds", s)
    if (file.exists(f_c)) return(readRDS(f_c))
    set.seed(s); torch::torch_manual_seed(s)
    r <- run_single_kepler_seed(seed = s, mode = "real", epochs = 450L, debias_epochs = 200L,
                                n_restarts = 5L, device = "cpu", run_relu_baseline = TRUE)
    saveRDS(r, f_c)
    saveRDS(r, sprintf("results_baselines/kepler_real/checkpoints/seed_%04d.rds", s))
    r
  })
  df_kr <- do.call(rbind, res_list)
  utils::write.csv(df_kr, "results_baselines/kepler_real/summary_kepler_real_genuine.csv", row.names = FALSE)
}

# 4. Task 4: Friedman #1 (2L, 2L-pruned, 3L)
if ("nonlinear" %in% task_filter) {
  message(sprintf("[4/5] Running genuine Friedman #1 variants (2layer, 2layer_pruned, 3layer, M=%d)...", n_seeds))
  for (ar in c("2layer", "2layer_pruned", "3layer")) {
    ck_dir <- sprintf("results_baselines/nonlinear/checkpoints_%s_genuine", ar)
    dir.create(ck_dir, recursive = TRUE, showWarnings = FALSE)
    res_l <- run_psock_seeds(seq_len(n_seeds), function(s) {
      f_c <- sprintf("%s/seed_%04d.rds", ck_dir, s)
      if (file.exists(f_c)) return(readRDS(f_c))
      set.seed(s); torch::torch_manual_seed(s)
      r <- run_single_nonlinear_seed(seed = s, n = 500, n_test = 300, p = 10, sigma = 1.0,
                                     epochs = 400L, debias_epochs = 150L, lr = 0.02,
                                     n_restarts = 5L, arch = ar, device = "cpu")
      saveRDS(r, f_c)
      r
    }, extra_exports = c("ar", "ck_dir"))
    df_ar <- do.call(rbind, res_l)
    utils::write.csv(df_ar, sprintf("results_baselines/nonlinear/raw_friedman_%s.csv", ar), row.names = FALSE)
  }
}

# 5. Task 5: 3D Rössler-Lorenz SINDy (Symbolic + ReLU + classical + cached PySR/Operon)
if ("sindy_3d" %in% task_filter) {
  ck_dir <- "results_baselines/sindy_3d/checkpoints_genuine"
  dir.create(ck_dir, recursive = TRUE, showWarnings = FALSE)
  message(sprintf("[5/5] Running genuine 3D SINDy suite (M=%d, %d workers)...", n_seeds, n_cores))
  res_list <- run_psock_seeds(seq_len(n_seeds), function(s) {
    f_c <- sprintf("results_baselines/sindy_3d/checkpoints_genuine/seed_%04d.rds", s)
    if (file.exists(f_c)) return(readRDS(f_c))
    set.seed(s); torch::torch_manual_seed(s)
    r <- run_single_sindy3d_seed(seed = s, epochs = 350L, debias_epochs = 250L,
                                 n_restarts = 3L, run_fbms = FALSE, device = "cpu")
    saveRDS(r, f_c)
    r
  })
  df_s3_new <- do.call(rbind, res_list)
  fb_s3 <- load_genuine_fbms_rows("sindy_3d", n_seeds)
  df_s3_all <- if (!is.null(fb_s3)) rbind(df_s3_new, fb_s3[, names(df_s3_new), drop = FALSE]) else df_s3_new
  df_s3_all <- df_s3_all[order(df_s3_all$seed, df_s3_all$method), ]
  utils::write.csv(df_s3_all, "results_baselines/sindy_3d/raw_sindy_3d_baselines.csv", row.names = FALSE)
}

# 6. Universal bank check (10 seeds x 5 tasks)
if ("universal" %in% task_filter) {
  run_universal_bank_check(seeds = seq_len(min(10L, n_seeds)))
}

# 7. Assemble Tasks 1-4 raw baseline CSVs cleanly (Symbolic + ReLU + PySR + Operon + fast baselines + preserved genuine FBMS)
if ("assemble" %in% task_filter) {
  asm_benches <- intersect(c("logic", "kepler", "kepler_real", "nonlinear"), task_filter)
  if (length(asm_benches) == 0L) asm_benches <- c("logic", "kepler", "kepler_real", "nonlinear")
  message(sprintf("Assembling complete genuine raw_*_baselines.csv tables for: %s...", paste(asm_benches, collapse = ", ")))
  # Copy genuine summary/checkpoints into canonical dirs for bench_baselines.R
  copy_ckpts <- function(src_dir, dst_dir) {
    dir.create(dst_dir, recursive = TRUE, showWarnings = FALSE)
    for (s in seq_len(n_seeds)) {
      sf <- sprintf("%s/seed_%04d.rds", src_dir, s)
      df <- sprintf("%s/seed_%04d.rds", dst_dir, s)
      if (file.exists(sf)) file.copy(sf, df, overwrite = TRUE)
    }
  }

  # Stage genuine checkpoints in load_overnight_seed() layout: <tmp_ov>/<bench>/checkpoints/seed_XXXX.rds
  tmp_ov <- "results_baselines/_asm_overnight"
  for (b_sub in asm_benches) {
    d_ck <- file.path(tmp_ov, b_sub, "checkpoints")
    src_b <- switch(
      b_sub,
      logic = "results_baselines/logic/checkpoints_genuine",
      kepler = "results_baselines/kepler/checkpoints_genuine",
      kepler_real = "results_baselines/kepler_real/checkpoints_genuine",
      nonlinear = "results_baselines/nonlinear/checkpoints_2layer_pruned_genuine"
    )
    copy_ckpts(src_b, d_ck)
  }

  for (b in asm_benches) {
    fb_b <- load_genuine_fbms_rows(b, n_seeds)
    res_l <- run_psock_seeds(seq_len(n_seeds), function(s) {
      if (!is.null(fb_b) && any(fb_b$seed == s)) {
        assign("run_fbms_task_on_data", function(...) NULL, envir = .GlobalEnv)
      }
      if (b == "logic") {
        run_baselines_logic_seed(seed = s, overnight_dir = tmp_ov)
      } else if (b %in% c("kepler", "kepler_real")) {
        run_baselines_kepler_seed(seed = s, mode = if (b == "kepler") "synthetic" else "real", overnight_dir = tmp_ov)
      } else {
        run_baselines_nonlinear_seed(seed = s, overnight_dir = tmp_ov)
      }
    }, extra_exports = c("b", "fb_b", "tmp_ov"))
    df_new <- do.call(rbind, res_l)
    if (!is.null(fb_b)) {
      df_all <- rbind(df_new, fb_b[, names(df_new), drop = FALSE])
    } else {
      df_all <- df_new
    }
    df_all <- df_all[order(df_all$seed, df_all$method), ]
    utils::write.csv(df_all, sprintf("results_baselines/%s/raw_%s_baselines.csv", b, b), row.names = FALSE)
  }

  # Update friedman_3layer_summary.csv cleanly
  if ("nonlinear" %in% asm_benches &&
      file.exists("results_baselines/nonlinear/raw_friedman_2layer.csv") &&
      file.exists("results_baselines/nonlinear/raw_friedman_2layer_pruned.csv") &&
      file.exists("results_baselines/nonlinear/raw_friedman_3layer.csv")) {
    df_2u <- utils::read.csv("results_baselines/nonlinear/raw_friedman_2layer.csv", stringsAsFactors = FALSE)
    df_2p <- utils::read.csv("results_baselines/nonlinear/raw_friedman_2layer_pruned.csv", stringsAsFactors = FALSE)
    df_3l <- utils::read.csv("results_baselines/nonlinear/raw_friedman_3layer.csv", stringsAsFactors = FALSE)
    sum_nl <- rbind(
      data.frame(variant = "Symbolic-LBBNN (2-Layer, Unpruned MPM)", n_seeds = nrow(df_2u),
                 tpr_mean = mean(df_2u$tpr), fpr_mean = mean(df_2u$fpr),
                 exact_var_mean = mean(df_2u$exact_var_recovery), exact_eq_mean = mean(df_2u$exact_eq_recovery),
                 n_terms_mean = mean(df_2u$n_terms), n_edges_mean = mean(df_2u$active_edges),
                 test_rmse_mean = mean(df_2u$test_rmse), test_r2_mean = mean(df_2u$test_r2)),
      data.frame(variant = "Symbolic-LBBNN (2-Layer + Readout Pruning)", n_seeds = nrow(df_2p),
                 tpr_mean = mean(df_2p$tpr), fpr_mean = mean(df_2p$fpr),
                 exact_var_mean = mean(df_2p$exact_var_recovery), exact_eq_mean = mean(df_2p$exact_eq_recovery),
                 n_terms_mean = mean(df_2p$n_terms), n_edges_mean = mean(df_2p$active_edges),
                 test_rmse_mean = mean(df_2p$test_rmse), test_r2_mean = mean(df_2p$test_r2)),
      data.frame(variant = "Symbolic-LBBNN (3-Layer clog->exp->sin)", n_seeds = nrow(df_3l),
                 tpr_mean = mean(df_3l$tpr), fpr_mean = mean(df_3l$fpr),
                 exact_var_mean = mean(df_3l$exact_var_recovery), exact_eq_mean = mean(df_3l$exact_eq_recovery),
                 n_terms_mean = mean(df_3l$n_terms), n_edges_mean = mean(df_3l$active_edges),
                 test_rmse_mean = mean(df_3l$test_rmse), test_r2_mean = mean(df_3l$test_r2))
    )
    utils::write.csv(sum_nl, "results_baselines/nonlinear/friedman_3layer_summary.csv", row.names = FALSE)
  }
  unlink(tmp_ov, recursive = TRUE)
  unlink(c("results_baselines/logic/checkpoints_asm", "results_baselines/kepler/checkpoints_asm",
           "results_baselines/kepler_real/checkpoints_asm", "results_baselines/nonlinear/checkpoints_asm"), recursive = TRUE)
}

# 8. Kepler c_G coverage
if ("cg" %in% task_filter) {
  message("Computing Kepler c_G 95% credible interval coverage on fresh M=100 checkpoints...")
  source("inst/scripts/run_kepler_cg_coverage.R")
  run_all()
}

message("Full genuine M=", n_seeds, " pipeline completed successfully!")
