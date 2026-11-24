#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_v11_friedman_and_exob2_100seeds.R
# Sequential 100-seed Monte Carlo runner capped at <= 90% CPU (8 of 10 cores,
# strictly 1 thread per PSOCK worker) for:
#   Phase 1: NASA Exoplanets Knob B2 (batch_size = 256, kl = 0.30, burnin = 0.35)
#   Phase 2: Friedman #1 3-Layer (clog -> exp -> sin, epochs = 400)
#   Phase 3: Friedman #1 2-Layer Pruned & Unpruned + Nonlinear Baseline Assembly
# ==============================================================================

Sys.setenv(
  OMP_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  VECLIB_MAXIMUM_THREADS = "1"
)

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(parallel)
})

torch::torch_set_num_threads(1L)
try(torch::torch_set_num_interop_threads(1L), silent = TRUE)

source("inst/benchmarks/bench_kepler.R")
source("inst/benchmarks/bench_nonlinear.R")
source("inst/benchmarks/bench_baselines.R")

args <- commandArgs(trailingOnly = TRUE)
n_seeds <- if (length(args) >= 1L) as.integer(args[1]) else 100L
n_cores <- if (length(args) >= 2L) as.integer(args[2]) else 8L
n_cores <- max(1L, min(8L, n_cores))

if (file.exists("results_baselines/native_sr_cache.rds")) {
  options(lbbnn.sr_cache = readRDS("results_baselines/native_sr_cache.rds"))
  cat(sprintf("[INFO] Loaded native SR cache with %d keys.\n", length(getOption("lbbnn.sr_cache"))))
}

cat(sprintf(
  "==================================================================\n[START] V11 100-Seed Suite (Exoplanets B2 + Friedman #1) | n_seeds=%d | n_cores=%d/10 (80%% cap, 1 thread/worker)\n==================================================================\n",
  n_seeds, n_cores
))
flush.console()

save_rds_atomic <- function(obj, path) {
  tmp <- paste0(path, ".tmp.", Sys.getpid())
  saveRDS(obj, tmp)
  file.rename(tmp, path)
}

run_psock_seeds <- function(seeds, worker_fn, extra_exports = character(0), env_export = parent.frame()) {
  if (length(seeds) == 0L) return(list())
  cl <- parallel::makePSOCKcluster(min(n_cores, length(seeds)))
  on.exit(parallel::stopCluster(cl), add = TRUE)
  if (length(extra_exports) > 0L) {
    parallel::clusterExport(cl, extra_exports, envir = env_export)
  }
  sr_c <- getOption("lbbnn.sr_cache", NULL)
  parallel::clusterExport(cl, c("sr_c", "save_rds_atomic"), envir = environment())
  parallel::clusterEvalQ(cl, {
    Sys.setenv(
      OMP_NUM_THREADS = "1",
      OPENBLAS_NUM_THREADS = "1",
      MKL_NUM_THREADS = "1",
      VECLIB_MAXIMUM_THREADS = "1"
    )
    suppressPackageStartupMessages(pkgload::load_all(".", quiet = TRUE))
    torch::torch_set_num_threads(1L)
    try(torch::torch_set_num_interop_threads(1L), silent = TRUE)
    options(lbbnn.sr_cache = sr_c)
    source("inst/benchmarks/bench_kepler.R")
    source("inst/benchmarks/bench_nonlinear.R")
    source("inst/benchmarks/bench_baselines.R")
    NULL
  })
  parallel::parLapplyLB(cl, seeds, worker_fn)
}

# ==============================================================================
# PHASE 1: NASA Exoplanets Knob B2 (batch_size = 256, kl_warmup = 0.30, burnin = 0.35)
# ==============================================================================
t_p1 <- proc.time()[["elapsed"]]
ck_b2 <- "results_baselines/kepler_real/checkpoints_b2_genuine"
dir.create(ck_b2, recursive = TRUE, showWarnings = FALSE)
cat(sprintf("\n[PHASE 1/3] NASA Exoplanets Knob B2 (M=%d seeds, %d workers)...\n", n_seeds, n_cores))
flush.console()

res_b2 <- run_psock_seeds(seq_len(n_seeds), function(s) {
  f_c <- sprintf("%s/seed_%04d.rds", ck_b2, s)
  if (file.exists(f_c)) return(readRDS(f_c))
  set.seed(s)
  torch::torch_manual_seed(s)
  r <- run_single_kepler_seed(
    seed = s, mode = "real",
    epochs = 450L, debias_epochs = 200L, lr = 0.02, n_restarts = 5L,
    batch_size = 256L, kl_warmup_frac = 0.30, burnin_frac = 0.35,
    device = "cpu", run_relu_baseline = FALSE, verbose = FALSE
  )
  save_rds_atomic(r, f_c)
  r
}, extra_exports = "ck_b2")

df_b2 <- do.call(rbind, res_b2)
df_b2 <- df_b2[order(df_b2$seed), ]
utils::write.csv(df_b2, "results_baselines/kepler_real/summary_kepler_real_b2_genuine.csv", row.names = FALSE)
cat(sprintf(
  "[PHASE 1 DONE in %.1fs] Exoplanets B2 (M=%d): struct=%.3f (%d/%d) | exact(<1e-2)=%.3f (%d/%d) | exp_err=%.5f | terms=%.2f | edges=%.2f | rmse=%.4f | r2=%.5f | c_g=%.5f (SD=%.5f) | g_si=%.4e | cg_cov=%.3f\n",
  proc.time()[["elapsed"]] - t_p1,
  nrow(df_b2),
  mean(df_b2$structural_recovery), sum(df_b2$structural_recovery), nrow(df_b2),
  mean(df_b2$structural_recovery == 1L & df_b2$exp_err_snapped < 1e-2),
  sum(df_b2$structural_recovery == 1L & df_b2$exp_err_snapped < 1e-2), nrow(df_b2),
  mean(df_b2$exp_err_snapped),
  mean(df_b2$n_terms_symbolic),
  mean(df_b2$active_edges_symbolic),
  mean(df_b2$test_rmse_symbolic),
  mean(df_b2$test_r2_symbolic),
  mean(df_b2$c_g_hat, na.rm = TRUE),
  stats::sd(df_b2$c_g_hat, na.rm = TRUE),
  mean(df_b2$g_si_hat, na.rm = TRUE),
  mean(df_b2$cg_cov_1, na.rm = TRUE)
))
flush.console()

# ==============================================================================
# PHASE 2: Friedman #1 3-Layer (clog -> exp -> sin)
# ==============================================================================
t_p2 <- proc.time()[["elapsed"]]
ck_3l <- "results_baselines/nonlinear/checkpoints_3layer_genuine"
dir.create(ck_3l, recursive = TRUE, showWarnings = FALSE)
cat(sprintf("\n[PHASE 2/3] Friedman #1 3-Layer (M=%d seeds, %d workers)...\n", n_seeds, n_cores))
flush.console()

res_3l <- run_psock_seeds(seq_len(n_seeds), function(s) {
  f_c <- sprintf("%s/seed_%04d.rds", ck_3l, s)
  if (file.exists(f_c)) return(readRDS(f_c))
  set.seed(s)
  torch::torch_manual_seed(s)
  r <- run_single_nonlinear_seed(
    seed = s, n = 500L, n_test = 300L, p = 10L, sigma = 1.0,
    epochs = 400L, debias_epochs = 150L, lr = 0.02, n_restarts = 5L,
    arch = "3layer", device = "cpu", verbose = FALSE
  )
  save_rds_atomic(r, f_c)
  r
}, extra_exports = "ck_3l")

df_3l <- do.call(rbind, res_3l)
df_3l <- df_3l[order(df_3l$seed), ]
utils::write.csv(df_3l, "results_baselines/nonlinear/raw_friedman_3layer.csv", row.names = FALSE)
cat(sprintf(
  "[PHASE 2 DONE in %.1fs] Friedman 3-Layer (M=%d): tpr=%.3f | fpr=%.4f | exact_var=%.3f (%d/%d) | exact_eq=%.3f (%d/%d) | terms=%.2f | edges=%.2f | rmse=%.4f | r2=%.5f\n",
  proc.time()[["elapsed"]] - t_p2,
  nrow(df_3l),
  mean(df_3l$tpr), mean(df_3l$fpr),
  mean(df_3l$exact_var_recovery), sum(df_3l$exact_var_recovery), nrow(df_3l),
  mean(df_3l$exact_eq_recovery), sum(df_3l$exact_eq_recovery), nrow(df_3l),
  mean(df_3l$n_terms), mean(df_3l$active_edges),
  mean(df_3l$test_rmse), mean(df_3l$test_r2)
))
flush.console()

# ==============================================================================
# PHASE 3: Friedman #1 2-Layer (Pruned & Unpruned) + Baseline Table Assembly
# ==============================================================================
t_p3 <- proc.time()[["elapsed"]]
cat(sprintf("\n[PHASE 3/3] Friedman #1 2-Layer variants + Baseline Assembly (M=%d seeds, %d workers)...\n", n_seeds, n_cores))
flush.console()

for (ar in c("2layer_pruned", "2layer")) {
  ck_dir <- sprintf("results_baselines/nonlinear/checkpoints_%s_genuine", ar)
  dir.create(ck_dir, recursive = TRUE, showWarnings = FALSE)
  res_ar <- run_psock_seeds(seq_len(n_seeds), function(s) {
    f_c <- sprintf("%s/seed_%04d.rds", ck_dir, s)
    if (file.exists(f_c)) return(readRDS(f_c))
    set.seed(s)
    torch::torch_manual_seed(s)
    r <- run_single_nonlinear_seed(
      seed = s, n = 500L, n_test = 300L, p = 10L, sigma = 1.0,
      epochs = 400L, debias_epochs = 150L, lr = 0.02, n_restarts = 5L,
      arch = ar, device = "cpu", verbose = FALSE
    )
    save_rds_atomic(r, f_c)
    r
  }, extra_exports = c("ar", "ck_dir"))
  df_ar <- do.call(rbind, res_ar)
  df_ar <- df_ar[order(df_ar$seed), ]
  utils::write.csv(df_ar, sprintf("results_baselines/nonlinear/raw_friedman_%s.csv", ar), row.names = FALSE)
  cat(sprintf(
    "  -> Variant '%s' (M=%d): tpr=%.3f | fpr=%.4f | exact_var=%.3f | exact_eq=%.3f | terms=%.2f | edges=%.2f | rmse=%.4f | r2=%.5f\n",
    ar, nrow(df_ar), mean(df_ar$tpr), mean(df_ar$fpr),
    mean(df_ar$exact_var_recovery), mean(df_ar$exact_eq_recovery),
    mean(df_ar$n_terms), mean(df_ar$active_edges),
    mean(df_ar$test_rmse), mean(df_ar$test_r2)
  ))
  flush.console()
}

df_2u <- utils::read.csv("results_baselines/nonlinear/raw_friedman_2layer.csv", stringsAsFactors = FALSE)
df_2p <- utils::read.csv("results_baselines/nonlinear/raw_friedman_2layer_pruned.csv", stringsAsFactors = FALSE)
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
print(sum_nl)
flush.console()

# Pick best Symbolic-LBBNN variant (highest exact_eq_mean, tiebreak lowest test_rmse_mean)
ord_best <- order(-sum_nl$exact_eq_mean, sum_nl$test_rmse_mean)
best_var_idx <- ord_best[1]
best_src_dir <- c(
  "results_baselines/nonlinear/checkpoints_2layer_genuine",
  "results_baselines/nonlinear/checkpoints_2layer_pruned_genuine",
  "results_baselines/nonlinear/checkpoints_3layer_genuine"
)[best_var_idx]
cat(sprintf("[INFO] Assembling raw_nonlinear_baselines.csv using best variant: %s (%s)\n",
            sum_nl$variant[best_var_idx], best_src_dir))

# Preserve genuine FBMS-* rows if present
fb_nl <- NULL
nl_csv <- "results_baselines/nonlinear/raw_nonlinear_baselines.csv"
if (file.exists(nl_csv)) {
  old_nl <- utils::read.csv(nl_csv, stringsAsFactors = FALSE)
  fb_nl <- old_nl[grepl("^FBMS", old_nl$method) & old_nl$seed <= n_seeds, , drop = FALSE]
  if (nrow(fb_nl) > 0L) {
    for (i in seq_len(nrow(fb_nl))) {
      dat_i <- generate_friedman1_data(seed = as.integer(fb_nl$seed[i]))
      fb_nl$test_r2[i] <- rmse_to_r2(fb_nl$test_rmse[i], dat_i$y_test)
    }
  } else {
    fb_nl <- NULL
  }
}

tmp_ov <- "results_baselines/_asm_nonlinear_tmp"
d_ck <- file.path(tmp_ov, "nonlinear", "checkpoints")
dir.create(d_ck, recursive = TRUE, showWarnings = FALSE)
for (s in seq_len(n_seeds)) {
  sf <- sprintf("%s/seed_%04d.rds", best_src_dir, s)
  df <- sprintf("%s/seed_%04d.rds", d_ck, s)
  if (file.exists(sf)) file.copy(sf, df, overwrite = TRUE)
}

res_nl_base <- run_psock_seeds(seq_len(n_seeds), function(s) {
  if (!is.null(fb_nl) && any(fb_nl$seed == s)) {
    assign("run_fbms_task_on_data", function(...) NULL, envir = .GlobalEnv)
  }
  run_baselines_nonlinear_seed(seed = s, overnight_dir = tmp_ov)
}, extra_exports = c("fb_nl", "tmp_ov"))

df_nl_new <- do.call(rbind, res_nl_base)
df_nl_all <- if (!is.null(fb_nl)) rbind(df_nl_new, fb_nl[, names(df_nl_new), drop = FALSE]) else df_nl_new
df_nl_all <- df_nl_all[order(df_nl_all$seed, df_nl_all$method), ]
utils::write.csv(df_nl_all, nl_csv, row.names = FALSE)
unlink(tmp_ov, recursive = TRUE)

cat(sprintf("\n[ALL PHASES COMPLETE in %.1fs] Saved %s and %s.\n",
            proc.time()[["elapsed"]] - t_p1,
            "results_baselines/kepler_real/summary_kepler_real_b2_genuine.csv",
            nl_csv))
