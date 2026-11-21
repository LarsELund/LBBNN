#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/run_batch_native_sr.R
# Sharded parallel batch runner for genuine PySR + C++ pyoperon across
# Tasks 2 (kepler), 3 (kepler_real), 4 (nonlinear), and 5 (sindy_3d).
# Outputs results_baselines/native_sr_cache.rds (keyed by "task:seed:eq")
# and results_baselines/native_sr_all.json.
# ==============================================================================

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(jsonlite)
  library(parallel)
})

source("inst/benchmarks/bench_kepler.R")
source("inst/benchmarks/bench_nonlinear.R")
source("inst/benchmarks/bench_sindy_3d.R")

args <- commandArgs(trailingOnly = TRUE)
n_seeds <- if (length(args) >= 1L) as.integer(args[1]) else 100L
n_shards <- if (length(args) >= 2L) as.integer(args[2]) else 6L
n_threads <- if (length(args) >= 3L) as.integer(args[3]) else 2L
py_bin <- getOption("lbbnn.python_bin", "/Users/aliaksandrhome/Rprojects/BGNLM-for-SINDy/.venv/bin/python")
if (!file.exists(py_bin)) py_bin <- Sys.which("python3")
stopifnot(nzchar(py_bin), file.exists("inst/scripts/run_native_sr.py"))

dir.create("results_baselines/sr_shards", recursive = TRUE, showWarnings = FALSE)
message(sprintf("Generating %d-seed SR task payload (kepler + kepler_real + nonlinear + 3x sindy_3d = %d fits/method)...",
                n_seeds, 6L * n_seeds))

tasks <- list()
idx <- 0L
for (s in seq_len(n_seeds)) {
  dk <- generate_kepler_data(n = 400, n_test = 200, p = 10, sigma = 0.005, seed = s)
  idx <- idx + 1L
  tasks[[idx]] <- list(
    task_id = sprintf("kepler:%d:1", s), task = "kepler", seed = s, eq = 1L,
    X_train = dk$x_train, y_train = as.numeric(dk$y_train), X_test = dk$x_test,
    col_names = colnames(dk$x_train), n_threads = n_threads
  )

  dr <- load_exoplanet_benchmark(seed = s)
  idx <- idx + 1L
  tasks[[idx]] <- list(
    task_id = sprintf("kepler_real:%d:1", s), task = "kepler_real", seed = s, eq = 1L,
    X_train = dr$x_train, y_train = as.numeric(dr$y_train), X_test = dr$x_test,
    col_names = colnames(dr$x_train), n_threads = n_threads
  )

  dn <- generate_friedman1_data(n = 500, n_test = 300, p = 10, sigma = 1.0, seed = s)
  idx <- idx + 1L
  tasks[[idx]] <- list(
    task_id = sprintf("nonlinear:%d:1", s), task = "nonlinear", seed = s, eq = 1L,
    X_train = dn$x_train, y_train = as.numeric(dn$y_train), X_test = dn$x_test,
    col_names = colnames(dn$x_train), n_threads = n_threads
  )

  ds <- generate_sindy3d_data(n = 500, n_test = 250, p = 6, sigma = 0.05, seed = s)
  for (r in 1:3) {
    idx <- idx + 1L
    tasks[[idx]] <- list(
      task_id = sprintf("sindy_3d:%d:%d", s, r), task = "sindy_3d", seed = s, eq = r,
      X_train = ds$x_train, y_train = as.numeric(ds$y_train[, r]), X_test = ds$x_test,
      col_names = colnames(ds$x_train), n_threads = n_threads
    )
  }
}

n_shards <- min(n_shards, length(tasks))
shard_assign <- ((seq_along(tasks) - 1L) %% n_shards) + 1L
for (sh in seq_len(n_shards)) {
  in_f <- sprintf("results_baselines/sr_shards/shard_%02d_in.json", sh)
  sub_t <- tasks[shard_assign == sh]
  jsonlite::write_json(list(tasks = sub_t), in_f, auto_unbox = TRUE, matrix = "rowmajor")
}

t0 <- proc.time()[3]
message(sprintf("Launching %d parallel Python PySR + C++ pyoperon shards...", n_shards))
cl <- parallel::makePSOCKcluster(n_shards)
on.exit(parallel::stopCluster(cl), add = TRUE)
parallel::clusterExport(cl, c("py_bin"), envir = environment())
statuses <- parallel::parLapply(cl, seq_len(n_shards), function(sh) {
  in_f <- sprintf("results_baselines/sr_shards/shard_%02d_in.json", sh)
  out_f <- sprintf("results_baselines/sr_shards/shard_%02d_out.json", sh)
  log_f <- sprintf("results_baselines/sr_shards/shard_%02d.log", sh)
  st <- system2(py_bin, args = c("inst/scripts/run_native_sr.py", "--input", in_f, "--output", out_f),
                stdout = log_f, stderr = log_f)
  list(shard = sh, status = st, out = out_f)
})

for (res_s in statuses) {
  if (res_s$status != 0L || !file.exists(res_s$out)) {
    stop(sprintf("SR shard %d failed with status %d", res_s$shard, res_s$status))
  }
}

all_res <- list()
for (res_s in statuses) {
  parsed <- jsonlite::fromJSON(res_s$out, simplifyVector = FALSE)
  all_res <- c(all_res, parsed$results)
}

sr_cache <- list()
for (item in all_res) {
  k <- as.character(item$task_id)
  if (is.null(sr_cache[[k]])) sr_cache[[k]] <- list()
  sr_cache[[k]][[length(sr_cache[[k]]) + 1L]] <- item
}

saveRDS(sr_cache, "results_baselines/native_sr_cache.rds")
jsonlite::write_json(list(results = all_res), "results_baselines/native_sr_all.json", auto_unbox = TRUE)
elapsed <- proc.time()[3] - t0
message(sprintf("Completed %d native SR task entries (%d model fits) in %.1f sec. Saved native_sr_cache.rds.",
                length(sr_cache), length(all_res), elapsed))
