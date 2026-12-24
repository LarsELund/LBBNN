test_that("Stage 2 never re-enables edges pruned in Stage 1 MPM across all tasks", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)

  check_mpm_nesting <- function(model, label) {
    expect_false(is.null(model$raw_state))
    n_hid <- length(model$layers$children)
    for (i in seq_len(n_hid)) {
      post_a <- as.matrix(model$layers$children[[i]]$alpha_active_path$detach()$cpu()) > 0.5
      s1_mpm <- model$raw_state$layers[[i]]$alpha_active_path > 0.5
      s1_raw <- model$raw_state$layers[[i]]$alpha > 0.5
      expect_true(all(post_a <= s1_mpm), info = paste(label, "layer", i, "vs Stage-1 MPM"))
      expect_true(all(post_a <= s1_raw), info = paste(label, "layer", i, "vs raw alpha > 0.5"))
    }
    post_out <- as.matrix(model$out_layer$alpha_active_path$detach()$cpu()) > 0.5
    s1_out_mpm <- model$raw_state$out_layer$alpha_active_path > 0.5
    s1_out_raw <- model$raw_state$out_layer$alpha > 0.5
    expect_true(all(post_out <= s1_out_mpm), info = paste(label, "out_layer vs Stage-1 MPM"))
    expect_true(all(post_out <= s1_out_raw), info = paste(label, "out_layer vs raw alpha > 0.5"))
  }

  # 1. Binary Logic (4 variables)
  set.seed(11); torch::torch_manual_seed(11)
  x_log <- matrix(rbinom(200L * 4L, 1L, 0.5), ncol = 4L)
  y_log <- 2.0 * x_log[, 1] * (1.0 - x_log[, 2]) + rnorm(200L, 0, 0.05)
  dl_log <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_log, dtype = torch::torch_float32()),
    torch::torch_tensor(y_log, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)
  la_log <- list(list(logic_and = 4L, id = 2L))
  sz_log <- c(4L, 6L, 1L)
  m_log <- lbbnn_symbolic_net(
    "regression", sz_log, compute_symbolic_priors(sz_log, la_log, base_prior = 0.25),
    c(1.0, 1.0), matrix(c(-0.5, 1.5, -0.5, 1.5), 2L, 2L), la_log
  )
  train_symbolic_lbbnn(120L, m_log, lr = 0.02, train_dl = dl_log, debias_epochs = 40L,
                       prune_bic = TRUE, prune_readout = TRUE, verbose = FALSE)
  check_mpm_nesting(m_log, "logic")

  # 2. Kepler (4 variables)
  set.seed(22); torch::torch_manual_seed(22)
  x_kep <- matrix(runif(200L * 4L, 0.5, 2.5), ncol = 4L)
  y_kep <- (x_kep[, 1]^(1 / 3)) * (x_kep[, 2]^(2 / 3)) + rnorm(200L, 0, 0.005)
  dl_kep <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_kep, dtype = torch::torch_float32()),
    torch::torch_tensor(y_kep, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)
  la_kep <- list(list(clog = 4L, id = 2L), list(exp = 2L, id = 2L))
  sz_kep <- c(4L, 6L, 4L, 1L)
  m_kep <- lbbnn_symbolic_net(
    "regression", sz_kep, compute_symbolic_priors(sz_kep, la_kep, base_prior = 0.25),
    c(1.0, 1.0, 1.0), matrix(rep(c(-0.5, 1.5), 3L), 2L, 3L), la_kep
  )
  train_symbolic_lbbnn(150L, m_kep, lr = 0.02, train_dl = dl_kep, debias_epochs = 50L,
                       prune_bic = TRUE, prune_readout = TRUE, verbose = FALSE)
  check_mpm_nesting(m_kep, "kepler")

  # 3. Friedman nonlinear (6 variables)
  set.seed(33); torch::torch_manual_seed(33)
  x_nl <- matrix(runif(240L * 6L, 0.05, 0.95), ncol = 6L)
  y_nl <- 10.0 * sin(pi * x_nl[, 1] * x_nl[, 2]) + 20.0 * (x_nl[, 3] - 0.5)^2 +
          10.0 * x_nl[, 4] + 5.0 * x_nl[, 5] + rnorm(240L, 0, 0.5)
  dl_nl <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_nl, dtype = torch::torch_float32()),
    torch::torch_tensor(y_nl, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)
  la_nl <- list(list(clog = 4L, id = 2L), list(exp = 2L, square = 2L, id = 2L), list(sin = 2L, id = 2L))
  sz_nl <- c(6L, 6L, 6L, 4L, 1L)
  m_nl <- lbbnn_symbolic_net(
    "regression", sz_nl, compute_symbolic_priors(sz_nl, la_nl, base_prior = 0.25),
    rep(1.0, 4L), matrix(rep(c(-0.5, 1.5), 4L), 2L, 4L), la_nl
  )
  train_symbolic_lbbnn(100L, m_nl, lr = 0.02, train_dl = dl_nl, debias_epochs = 40L,
                       prune_bic = TRUE, prune_readout = TRUE, verbose = FALSE)
  check_mpm_nesting(m_nl, "friedman")

  # 4. Multivariate 3D SINDy (q = 3, p = 6)
  set.seed(44); torch::torch_manual_seed(44)
  x_s3 <- matrix(runif(240L * 6L, -pi, pi), ncol = 6L)
  y_s3 <- cbind(
    -x_s3[, 2] - x_s3[, 3] + 1.5 * sin(x_s3[, 1]),
    x_s3[, 1] + 0.2 * x_s3[, 2],
    0.4 + x_s3[, 1] * x_s3[, 3] - 5.7 * x_s3[, 3]
  ) + matrix(rnorm(240L * 3L, 0, 0.05), ncol = 3L)
  dl_s3 <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_s3, dtype = torch::torch_float32()),
    torch::torch_tensor(y_s3, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)
  la_s3 <- list(list(clog = 4L, id = 2L, sin = 2L), list(exp = 2L, id = 4L, sin = 2L))
  sz_s3 <- c(6L, 8L, 8L, 3L)
  m_s3 <- lbbnn_symbolic_net(
    "regression", sz_s3, compute_symbolic_priors(sz_s3, la_s3, base_prior = 0.20),
    c(1.0, 1.0, 1.0), matrix(rep(c(-0.5, 1.5), 3L), 2L, 3L), la_s3
  )
  train_symbolic_lbbnn(120L, m_s3, lr = 0.025, train_dl = dl_s3, debias_epochs = 40L,
                       prune_bic = TRUE, prune_readout = TRUE, verbose = FALSE)
  check_mpm_nesting(m_s3, "sindy_3d")
})

test_that("cube and cb symbolic operators match Section 2.2 specification", {
  skip_if_not(torch_available())
  op_cube <- get_symbolic_op("cube")
  op_cb <- get_symbolic_op("cb")
  z <- torch::torch_tensor(c(-3.0, 0.0, 2.0, 20000.0), dtype = torch::torch_float32())
  v_cube <- as.numeric(op_cube$forward(z)$cpu())
  v_cb <- as.numeric(op_cb$forward(z)$cpu())
  expect_equal(v_cube[1:3], c(-27.0, 0.0, 8.0), tolerance = 1e-5)
  expect_equal(v_cube[4], 1e4^3, tolerance = 1e3)
  expect_equal(v_cube, v_cb, tolerance = 1e-6)
  expect_equal(op_cube$cost, 1.0)
  expect_equal(op_cube$sym_str("x"), "(x)^3")
})

test_that("No external bypasses or fake baseline surrogates exist in R/, inst/benchmarks/, or tests_current/", {
  pkg_root <- if (dir.exists("R")) "." else normalizePath(file.path("..", ".."), mustWork = FALSE)
  r_files <- list.files(file.path(pkg_root, "R"), pattern = "\\.R$", full.names = TRUE)
  bench_dir <- file.path(pkg_root, "inst", "benchmarks")
  bench_files <- if (dir.exists(bench_dir)) list.files(bench_dir, pattern = "\\.R$", full.names = TRUE) else character(0)
  tc_dir <- file.path(pkg_root, "tests_current")
  tc_files <- if (dir.exists(tc_dir)) list.files(tc_dir, pattern = "\\.R$", full.names = TRUE) else character(0)
  all_files <- c(r_files, bench_files, tc_files)
  expect_gt(length(all_files), 5L)

  forbidden <- c(
    "stage2_bgnlm_debias",
    "use_bgnlm_screen",
    "polish_logic_mpm",
    "polish_kepler_mpm",
    "fit_sr_pareto_r",
    "fit_sr_pysr_r",
    "generate_symbolic_pool_r",
    "nnet::"
  )
  for (f in all_files) {
    txt <- paste(readLines(f, warn = FALSE), collapse = "\n")
    for (pat in forbidden) {
      expect_false(grepl(pat, txt, fixed = TRUE), info = paste("Forbidden token", pat, "found in", f))
    }
  }
})

test_that("fit_symbolic_lbbnn_multistart selects by Stage-2 training BIC and preserves strict MPM nesting", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)

  set.seed(55); torch::torch_manual_seed(55)
  x_k <- matrix(runif(120L * 4L, 0.5, 2.5), ncol = 4L)
  y_k <- (x_k[, 1]^(1 / 3)) * (x_k[, 2]^(2 / 3)) + rnorm(120L, 0, 0.005)
  dl_k <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_k, dtype = torch::torch_float32()),
    torch::torch_tensor(y_k, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)
  la_k <- list(list(clog = 4L, id = 2L), list(exp = 2L, id = 2L))
  sz_k <- c(4L, 6L, 4L, 1L)
  pr_k <- compute_symbolic_priors(sz_k, la_k, base_prior = 0.25)
  in_k <- matrix(rep(c(-0.5, 1.5), 3L), 2L, 3L)

  ms <- fit_symbolic_lbbnn_multistart(
    model_factory = function() lbbnn_symbolic_net("regression", sz_k, pr_k, c(1.0, 1.0, 1.0), in_k, la_k),
    epochs = 250L, lr = 0.02, train_dl = dl_k, device = "cpu",
    n_restarts = 2L, seed = 55L, debias_epochs = 40L,
    snap_rationals = TRUE, prune_bic = TRUE, prune_readout = TRUE, verbose = FALSE
  )

  expect_length(ms$stage2_bics, 2L)
  expect_length(ms$stage2_log_mls, 2L)
  expect_true(all(is.finite(ms$stage2_bics)))
  expect_true(all(is.finite(ms$stage2_log_mls)))
  expect_equal(ms$best_restart, which.max(ms$stage2_log_mls))

  m <- ms$model
  expect_false(is.null(m$raw_state))
  for (i in seq_along(m$layers$children)) {
    post_a <- as.matrix(m$layers$children[[i]]$alpha_active_path$detach()$cpu()) > 0.5
    s1_mpm <- m$raw_state$layers[[i]]$alpha_active_path > 0.5
    expect_true(all(post_a <= s1_mpm), info = paste("multistart layer", i))
  }
  post_out <- as.matrix(m$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  s1_out_mpm <- m$raw_state$out_layer$alpha_active_path > 0.5
  expect_true(all(post_out <= s1_out_mpm), info = "multistart out_layer")
})
