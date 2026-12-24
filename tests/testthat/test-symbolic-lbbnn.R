test_that("Protected symbolic operators are numerically stable on extreme inputs", {
  skip_if_not(torch_available())
  extreme_vals <- c(-100.0, -20.0, -1e-8, 0.0, 1e-8, 20.0, 100.0)

  # Test plog, clog, pexp, psqrt, pinv, psquare
  for (fn in list(plog, clog, pexp, psqrt, pinv, psquare)) {
    z <- torch::torch_tensor(extreme_vals, dtype = torch::torch_float32(), requires_grad = TRUE)
    y <- fn(z)
    expect_true(all(as.logical(torch::torch_isfinite(y)$cpu())))
    loss <- torch::torch_sum(y)
    loss$backward()
    expect_true(all(as.logical(torch::torch_isfinite(z$grad)$cpu())))
  }

  # Test logic_and and logic_or in both product_tnorm and lukasiewicz modes
  for (mode in c("product_tnorm", "lukasiewicz")) {
    x <- torch::torch_tensor(
      matrix(c(-100, 0, 1, 100, 0, 1, 0, 1), nrow = 2, ncol = 4),
      dtype = torch::torch_float32(), requires_grad = TRUE
    )
    w <- torch::torch_tensor(
      matrix(c(1.0, -1.0, 0.5, -2.0, -1.0, 1.0, 0.0, 1.0), nrow = 2, ncol = 4),
      dtype = torch::torch_float32(), requires_grad = TRUE
    )
    g <- torch::torch_tensor(
      matrix(c(0.9, 0.8, 0.1, 0.5, 0.7, 0.9, 0.2, 0.8), nrow = 2, ncol = 4),
      dtype = torch::torch_float32(), requires_grad = TRUE
    )

    out_and <- logic_and(x, weight = w, gate = g, MPM = FALSE, mode = mode)
    expect_true(all(as.logical(torch::torch_isfinite(out_and)$cpu())))
    torch::torch_sum(out_and)$backward()
    expect_true(all(as.logical(torch::torch_isfinite(x$grad)$cpu())))
    expect_true(all(as.logical(torch::torch_isfinite(w$grad)$cpu())))
    expect_true(all(as.logical(torch::torch_isfinite(g$grad)$cpu())))

    out_or <- logic_or(x$detach(), weight = w$detach(), gate = g$detach(), MPM = TRUE, mode = mode)
    expect_true(all(as.logical(torch::torch_isfinite(out_or)$cpu())))
  }
})

test_that("Backward compatibility is 100% preserved when activations = NULL", {
  skip_if_not(torch_available())
  set.seed(42)
  torch::torch_manual_seed(42)
  x <- torch::torch_randn(16, 4)
  y <- torch::torch_randn(16)
  dl <- torch::dataloader(torch::tensor_dataset(x, y), batch_size = 8, shuffle = FALSE)

  sizes <- c(4, 6, 1)
  priors <- c(0.5, 0.5)
  stds <- c(1.0, 1.0)
  inits <- matrix(rep(c(-1, 1), 2), nrow = 2, ncol = 2)

  net <- lbbnn_net(
    problem_type = "regression",
    sizes = sizes,
    prior = priors,
    std = stds,
    inclusion_inits = inits,
    input_skip = TRUE,
    flow = FALSE,
    device = "cpu",
    activations = NULL
  )
  expect_false(net$is_symbolic)
  res_tr <- suppressMessages(train_lbbnn(epochs = 2, LBBNN = net, lr = 0.01, train_dl = dl))
  expect_length(res_tr$loss, 2)
  res_val <- validate_lbbnn(LBBNN = net, num_samples = 2, test_dl = dl)
  expect_true(is.finite(res_val$validation_error))
})

test_that("Toy 2-variable Kepler recovery outputs x1^(1/3) * x2^(2/3)", {
  skip_if_not(torch_available())
  set.seed(123)
  torch::torch_manual_seed(123)

  n <- 300
  x_mat <- matrix(runif(n * 2, min = 0.5, max = 2.5), nrow = n, ncol = 2)
  colnames(x_mat) <- c("x1", "x2")
  y_vec <- (x_mat[, 1]^(1 / 3)) * (x_mat[, 2]^(2 / 3))

  x_ten <- torch::torch_tensor(x_mat, dtype = torch::torch_float32())
  y_ten <- torch::torch_tensor(y_vec, dtype = torch::torch_float32())
  dl <- torch::dataloader(torch::tensor_dataset(x_ten, y_ten), batch_size = 100, shuffle = TRUE)

  sizes <- c(2, 4, 3, 1)
  layer_acts <- list(
    list(clog = 2, id = 2),
    list(exp = 2, id = 1)
  )
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.3, input_skip = TRUE)
  inits <- matrix(rep(c(0, 2), 3), nrow = 2, ncol = 3)

  model <- lbbnn_net(
    problem_type = "regression",
    sizes = sizes,
    prior = priors,
    std = c(1.0, 1.0, 1.0),
    inclusion_inits = inits,
    input_skip = TRUE,
    flow = FALSE,
    device = "cpu",
    activations = layer_acts
  )

  train_symbolic_lbbnn(
    epochs = 400,
    LBBNN = model,
    lr = 0.02,
    train_dl = dl,
    debias_epochs = 100,
    snap_rationals = TRUE,
    verbose = FALSE
  )

  sym <- extract_symbolic_mpm(model, var_names = c("x1", "x2"))
  expect_s3_class(sym, "lbbnn_symbolic")
  expect_equal(sym$formula_str, "x1^(1/3) * x2^(2/3)")

  # Verify evaluable R expression matches true values
  newdata <- as.data.frame(x_mat[1:10, , drop = FALSE])
  y_eval <- eval(sym$r_expr, envir = newdata)
  expect_lt(max(abs(y_eval - y_vec[1:10])), 1e-5)
})

test_that("Toy 4-variable Logic recovery outputs (x1 & !x2)", {
  skip_if_not(torch_available())
  set.seed(123)
  torch::torch_manual_seed(123)

  n <- 300
  x_mat <- matrix(rbinom(n * 4, size = 1, prob = 0.5), nrow = n, ncol = 4)
  colnames(x_mat) <- c("x1", "x2", "x3", "x4")
  y_vec <- 2.0 * (x_mat[, 1] * (1.0 - x_mat[, 2]))

  x_ten <- torch::torch_tensor(x_mat, dtype = torch::torch_float32())
  y_ten <- torch::torch_tensor(y_vec, dtype = torch::torch_float32())
  dl <- torch::dataloader(torch::tensor_dataset(x_ten, y_ten), batch_size = 100, shuffle = TRUE)

  sizes <- c(4, 5, 1)
  layer_acts <- list(list(logic_and = 4, id = 1))
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, input_skip = TRUE)
  inits <- matrix(rep(c(-0.5, 1.5), 2), nrow = 2, ncol = 2)

  model <- lbbnn_net(
    problem_type = "regression",
    sizes = sizes,
    prior = priors,
    std = c(1.0, 1.0),
    inclusion_inits = inits,
    input_skip = TRUE,
    flow = FALSE,
    device = "cpu",
    activations = layer_acts,
    use_concrete = TRUE,
    rho_init = -2.0
  )

  train_symbolic_lbbnn(
    epochs = 400,
    LBBNN = model,
    lr = 0.025,
    train_dl = dl,
    debias_epochs = 100,
    snap_rationals = TRUE,
    post_mode = "laplace_nig_subspace",
    prior_sd_post = 10.0,
    verbose = FALSE
  )

  sym <- extract_symbolic_mpm(model, var_names = c("x1", "x2", "x3", "x4"))
  expect_s3_class(sym, "lbbnn_symbolic")
  expect_true(grepl("\\(x1 & !x2\\)", sym$formula_str))
  expect_equal(sym$formula_str, "2 * (x1 & !x2)")

  newdata <- as.data.frame(x_mat[1:10, , drop = FALSE])
  y_eval <- eval(sym$r_expr, envir = newdata)
  expect_lt(max(abs(y_eval - y_vec[1:10])), 1e-5)
})

test_that("predict(..., mpm = FALSE) performs true Monte Carlo BMA while mpm = TRUE is deterministic", {
  skip_if_not(torch_available())
  set.seed(99)
  torch::torch_manual_seed(99)

  n <- 80L
  x_mat <- matrix(runif(n * 3L, 0.5, 2.0), nrow = n, ncol = 3L)
  y_vec <- 1.5 * x_mat[, 1] + 0.5 * x_mat[, 2]^2 + rnorm(n, 0, 0.05)
  dl <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_mat, dtype = torch::torch_float32()),
    torch::torch_tensor(y_vec, dtype = torch::torch_float32())
  ), batch_size = 40L, shuffle = TRUE)

  sizes <- c(3L, 4L, 1L)
  layer_acts <- list(list(square = 2L, id = 2L))
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.4, input_skip = TRUE)
  inits <- matrix(c(-0.5, 1.5, -0.5, 1.5), nrow = 2L, ncol = 2L)
  model <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes, prior = priors,
    std = c(1.0, 1.0), inclusion_inits = inits, activations = layer_acts, device = "cpu"
  )
  train_symbolic_lbbnn(
    epochs = 40L, LBBNN = model, lr = 0.02, train_dl = dl,
    debias_epochs = 20L, snap_rationals = FALSE, verbose = FALSE
  )

  preds_bma <- predict(model, newdata = dl, mpm = FALSE, draws = 10L)
  preds_mpm <- predict(model, newdata = dl, mpm = TRUE, draws = 10L)

  bma_sd <- mean(apply(as.array(preds_bma$cpu())[, , 1], 2L, stats::sd))
  mpm_sd <- max(apply(as.array(preds_mpm$cpu())[, , 1], 2L, stats::sd))
  expect_gt(bma_sd, 0.0)
  expect_equal(mpm_sd, 0.0, tolerance = 1e-7)
})

test_that("Pure-LRT symbolic mode has finite gradients, positive BMA variance, and zero-pruning post_modes", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)
  set.seed(101)
  torch::torch_manual_seed(101)

  n <- 120L
  x_mat <- matrix(runif(n * 3L, 0.5, 2.0), nrow = n, ncol = 3L)
  y_vec <- (x_mat[, 1]^0.5) * (x_mat[, 2]^1.0) + 0.3 * sin(x_mat[, 3]) + rnorm(n, 0, 0.02)
  dl <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_mat, dtype = torch::torch_float32()),
    torch::torch_tensor(y_vec, dtype = torch::torch_float32())
  ), batch_size = 60L, shuffle = TRUE)

  sizes <- c(3L, 5L, 4L, 1L)
  layer_acts <- list(
    list(clog = 3L, id = 1L, sin = 1L),
    list(exp = 2L, id = 1L, square = 1L)
  )
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.3, input_skip = TRUE)
  inits <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)

  net_grad <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes, prior = priors,
    std = c(5.0, 5.0, 5.0), inclusion_inits = inits,
    activations = layer_acts, device = "cpu",
    use_concrete = FALSE, rho_init = -3.5
  )
  net_grad$train()
  x_t <- torch::torch_tensor(x_mat[1:32, , drop = FALSE], dtype = torch::torch_float32())
  y_t <- torch::torch_tensor(y_vec[1:32], dtype = torch::torch_float32())
  out_t <- net_grad(x_t, MPM = FALSE)$squeeze(dim = 2L)
  kl_t <- net_grad$kl_div()
  expect_true(all(as.logical(torch::torch_isfinite(out_t)$cpu())))
  expect_true(is.finite(as.numeric(kl_t$cpu())))
  loss_t <- torch::torch_sum((out_t - y_t)^2) + 0.01 * kl_t
  loss_t$backward()
  net_grad$mask_frozen_grads()

  l2 <- net_grad$layers$children[[2]]
  expect_equal(as.numeric(l2$bias_grad_mask[l2$exp_rows]$cpu()), rep(0.0, length(l2$exp_rows)))
  expect_equal(as.numeric(l2$bias_mean$grad[l2$exp_rows]$cpu()), rep(0.0, length(l2$exp_rows)))
  for (p_idx in c(1L, 2L)) {
    lp <- net_grad$layers$children[[p_idx]]
    expect_true(all(as.logical(torch::torch_isfinite(lp$weight_mean$grad)$cpu())))
    expect_true(all(as.logical(torch::torch_isfinite(lp$weight_rho$grad)$cpu())))
    expect_true(all(as.logical(torch::torch_isfinite(lp$lambda_l$grad)$cpu())))
  }
  expect_true(all(as.logical(torch::torch_isfinite(net_grad$out_layer$weight_mean$grad)$cpu())))
  expect_true(all(as.logical(torch::torch_isfinite(net_grad$out_layer$weight_rho$grad)$cpu())))
  expect_true(all(as.logical(torch::torch_isfinite(net_grad$out_layer$lambda_l$grad)$cpu())))

  mk_factory <- function() {
    lbbnn_symbolic_net(
      problem_type = "regression", sizes = sizes, prior = priors,
      std = c(5.0, 5.0, 5.0), inclusion_inits = inits,
      activations = layer_acts, device = "cpu",
      use_concrete = FALSE, rho_init = -3.5
    )
  }

  for (pm in c("none", "fixed_mask_map")) {
    ms <- fit_symbolic_lbbnn_multistart(
      model_factory = mk_factory,
      epochs = 40L, lr = 0.02, train_dl = dl, device = "cpu",
      n_restarts = 2L, seed = 101L,
      kl_warmup_frac = 0.35, burnin_frac = 0.30,
      lr_schedule = "cosine", elbo_mc_draws = 20L, select_by = "stage1_elbo",
      debias_epochs = if (pm == "none") 0L else 25L,
      prior_sd_post = 5.0,
      snap_rationals = identical(pm, "fixed_mask_map"),
      prune_bic = FALSE, prune_readout = FALSE,
      post_mode = pm, verbose = FALSE
    )
    m <- ms$model
    expect_false(is.null(m$raw_state))
    expect_equal(ms$best_restart, which.max(ms$stage1_elbos))
    for (i in seq_along(m$layers$children)) {
      post_a <- as.matrix(m$layers$children[[i]]$alpha_active_path$detach()$cpu()) > 0.5
      s1_mpm <- m$raw_state$layers[[i]]$alpha_active_path > 0.5
      expect_identical(post_a, s1_mpm, info = paste(pm, "layer", i))
    }
    post_out <- as.matrix(m$out_layer$alpha_active_path$detach()$cpu()) > 0.5
    s1_out_mpm <- m$raw_state$out_layer$alpha_active_path > 0.5
    expect_identical(post_out, s1_out_mpm, info = paste(pm, "out_layer"))

    preds_bma <- predict(m, newdata = dl, mpm = FALSE, draws = 10L)
    preds_mpm <- predict(m, newdata = dl, mpm = TRUE, draws = 10L)
    bma_sd <- mean(apply(as.array(preds_bma$cpu())[, , 1], 2L, stats::sd))
    mpm_sd <- max(apply(as.array(preds_mpm$cpu())[, , 1], 2L, stats::sd))
    expect_gt(bma_sd, 0.0)
    expect_equal(mpm_sd, 0.0, tolerance = 1e-7)
  }
})

test_that("Option A lambda_lr_mult and unified_laplace_prune satisfy single-prior strict MPM nesting", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)
  set.seed(202)
  torch::torch_manual_seed(202)

  n <- 160L
  x_mat <- matrix(runif(n * 3L, 0.5, 2.2), nrow = n, ncol = 3L)
  colnames(x_mat) <- c("x1", "x2", "x3")
  y_vec <- (x_mat[, 1]^0.5) * (x_mat[, 2]^1.0) + rnorm(n, 0, 0.01)
  dl <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_mat, dtype = torch::torch_float32()),
    torch::torch_tensor(y_vec, dtype = torch::torch_float32())
  ), batch_size = 64L, shuffle = TRUE)

  sizes <- c(3L, 5L, 4L, 1L)
  layer_acts <- list(
    list(clog = 3L, id = 1L, sin = 1L),
    list(exp = 2L, id = 1L, square = 1L)
  )
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, input_skip = TRUE)
  inits <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)

  mk_factory <- function() {
    lbbnn_symbolic_net(
      problem_type = "regression", sizes = sizes, prior = priors,
      std = c(5.0, 5.0, 5.0), inclusion_inits = inits,
      activations = layer_acts, device = "cpu",
      use_concrete = FALSE, rho_init = -3.5
    )
  }

  ms <- fit_symbolic_lbbnn_multistart(
    model_factory = mk_factory,
    epochs = 120L, lr = 0.02, lambda_lr_mult = 2.5,
    lr_schedule = "cosine", burnin_frac = 0.0, kl_warmup_frac = 0.30,
    train_dl = dl, device = "cpu", n_restarts = 2L, seed = 202L,
    elbo_mc_draws = 20L, select_by = "stage2_laplace",
    debias_epochs = 50L, prior_sd_post = 5.0,
    snap_rationals = TRUE, post_mode = "unified_laplace_prune",
    verbose = FALSE
  )

  m <- ms$model
  expect_false(is.null(m$raw_mpm_snapshot))
  expect_false(is.null(m$presnap_state))
  expect_false(is.null(m$readout_posterior))
  expect_true(all(is.finite(m$readout_posterior$summary_df$estimate)))
  expect_true(all(is.finite(ms$stage2_log_mls)))
  expect_equal(ms$best_restart, which.max(ms$stage2_log_mls))
  expect_equal(as.numeric(m$layers$children[[2]]$bias_mean$detach()$cpu())[1:2], c(0, 0), tolerance = 1e-12)

  raw_edges <- 0L
  post_edges <- 0L
  for (i in seq_along(m$layers$children)) {
    post_a <- as.matrix(m$layers$children[[i]]$alpha_active_path$detach()$cpu()) > 0.5
    s1_mpm <- m$raw_state$layers[[i]]$alpha_active_path > 0.5
    expect_true(all(post_a <= s1_mpm), info = paste("Option A layer", i))
    raw_edges <- raw_edges + sum(s1_mpm)
    post_edges <- post_edges + sum(post_a)
  }
  post_out <- as.matrix(m$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  s1_out_mpm <- m$raw_state$out_layer$alpha_active_path > 0.5
  expect_true(all(post_out <= s1_out_mpm), info = "Option A out_layer")
  expect_lte(post_edges + sum(post_out), raw_edges + sum(s1_out_mpm))

  sym <- extract_symbolic_mpm(m, var_names = c("x1", "x2", "x3"), simplify = TRUE)
  expect_s3_class(sym, "lbbnn_symbolic")
  expect_true(grepl("x1", sym$formula_str) && grepl("x2", sym$formula_str))
})

test_that("evaluate_friedman_symbolic distinguishes strict quadratic from trig surrogates and sin clutter", {
  set.seed(1)
  x_te <- matrix(runif(100 * 10, min = 0.05, max = 1.0), nrow = 100, ncol = 10)
  colnames(x_te) <- paste0("x", 1:10)
  y_clean <- 10.0 * sin(pi * x_te[, 1] * x_te[, 2]) +
    20.0 * (x_te[, 3] - 0.5)^2 + 10.0 * x_te[, 4] + 5.0 * x_te[, 5]

  r_ok <- evaluate_friedman_symbolic(
    "-10 * sin(-pi * x1 * x2) + 5 * (2 * x3 - 1)^2 + 10 * x4 + 5 * x5",
    y_clean, x_te
  )
  expect_equal(r_ok$support_recovery, 1L)
  expect_equal(r_ok$functional_exact, 1L)
  expect_equal(r_ok$strict_exact, 1L)

  r_trig <- evaluate_friedman_symbolic(
    "5 - 10 * sin(-pi * x1 * x2) + 5 * sin(-pi * x3) + 10 * x4 + 5 * x5",
    y_clean, x_te
  )
  expect_equal(r_trig$support_recovery, 1L)
  expect_equal(r_trig$functional_exact, 1L)
  expect_equal(r_trig$strict_exact, 0L)

  r_clutter <- evaluate_friedman_symbolic(
    "-10 * sin(-pi * x1 * x2 + 0.01 * x2) + 5 * (2 * x3 - 1)^2 + 10 * x4 + 5 * x5",
    y_clean, x_te
  )
  expect_equal(r_clutter$support_recovery, 1L)
  expect_equal(r_clutter$functional_exact, 0L)
  expect_equal(r_clutter$strict_exact, 0L)

  r_drop <- evaluate_friedman_symbolic(
    "-10 * sin(-pi * x1 * x2) + 10 * x4 + 5 * x5",
    y_clean, x_te
  )
  expect_equal(r_drop$var_tpr, 0.8)
  expect_equal(r_drop$support_recovery, 0L)
  expect_equal(r_drop$functional_exact, 0L)
  expect_equal(r_drop$strict_exact, 0L)
})

test_that("snap_bottom_up_laplace relaxes and snaps correlated final-layer exponents cleanly", {
  set.seed(77)
  torch::torch_manual_seed(77)
  n <- 300L
  x_mat <- matrix(runif(n * 3L, min = 0.5, max = 2.5), nrow = n, ncol = 3L)
  y_vec <- (x_mat[, 1]^(1.0 / 3.0)) * (x_mat[, 2]^(2.0 / 3.0)) + rnorm(n, 0.0, 0.005)
  x_t <- torch::torch_tensor(x_mat, dtype = torch::torch_float32(), device = "cpu")
  y_t <- torch::torch_tensor(y_vec, dtype = torch::torch_float32(), device = "cpu")
  train_full <- list(x = x_t, y = y_t, n = n)

  sizes <- c(3L, 5L, 3L, 1L)
  layer_acts <- list(list(clog = 3L, id = 2L), list(exp = 2L, id = 1L))
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, depth_decay = 0.4, complexity_weight = 0.3, input_skip = TRUE)
  inits <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  m <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes, prior = priors,
    std = rep(5.0, 3L), inclusion_inits = inits, activations = layer_acts,
    input_skip = TRUE, flow = FALSE, device = "cpu", use_concrete = FALSE, rho_init = -3.5
  )

  m$set_debias_mode(TRUE, deterministic_mpm = TRUE)
  l1 <- m$layers$children[[1L]]
  l2 <- m$layers$children[[2L]]
  ol <- m$out_layer
  torch::with_no_grad({
    l1$alpha_active_path$zero_()
    l1$alpha_active_path[1L, 1L]$fill_(1.0)
    l1$alpha_active_path[2L, 2L]$fill_(1.0)

    l2$alpha_active_path$zero_()
    l2$alpha_active_path[1L, 1L]$fill_(1.0)
    l2$alpha_active_path[1L, 2L]$fill_(1.0)
    l2$weight_mean$zero_()
    l2$weight_mean[1L, 1L]$fill_(0.335)
    l2$weight_mean[1L, 2L]$fill_(0.669)
    l2$bias_mean$zero_()
    l2$bias_active <- rep(FALSE, 3L)

    ol$alpha_active_path$zero_()
    ol$alpha_active_path[1L, 1L]$fill_(1.0)
    ol$weight_mean$zero_()
    ol$weight_mean[1L, 1L]$fill_(1.0)
    ol$bias_mean$zero_()
    ol$bias_active <- TRUE
  })

  m$raw_state <- list(
    layers = lapply(m$layers$children, function(l) {
      list(alpha_active_path = as.matrix(l$alpha_active_path$detach()$cpu()))
    }),
    out_layer = list(alpha_active_path = as.matrix(ol$alpha_active_path$detach()$cpu()))
  )

  pre_l1_act <- as.matrix(l1$alpha_active_path$detach()$cpu())
  pre_l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu())
  pre_ol_act <- as.matrix(ol$alpha_active_path$detach()$cpu())

  recs <- LBBNN:::snap_bottom_up_laplace(
    LBBNN = m, train_full = train_full, prior_sd_post = 5.0,
    snap_tol = 0.08, polish_steps = 40L
  )
  post_train_laplace(
    LBBNN = m, train_dl = train_full, val_dl = train_full,
    prior_sd = 5.0, prune_readout = FALSE, delta_bic_cutoff = 0.0,
    snap_output_weights = FALSE, device = "cpu"
  )

  expect_true(length(recs) >= 2L)
  expect_equal(as.numeric(l2$weight_mean[1L, 1L]$detach()$cpu()), 1.0 / 3.0, tolerance = 1e-7)
  expect_equal(as.numeric(l2$weight_mean[1L, 2L]$detach()$cpu()), 2.0 / 3.0, tolerance = 1e-7)
  expect_equal(as.numeric(l2$weight_grad_mask[1L, 1L]$detach()$cpu()), 0.0, tolerance = 1e-12)
  expect_equal(as.numeric(l2$weight_grad_mask[1L, 2L]$detach()$cpu()), 0.0, tolerance = 1e-12)
  expect_identical(as.matrix(l1$alpha_active_path$detach()$cpu()), pre_l1_act)
  expect_identical(as.matrix(l2$alpha_active_path$detach()$cpu()), pre_l2_act)
  expect_identical(as.matrix(ol$alpha_active_path$detach()$cpu()), pre_ol_act)

  cov1 <- m$readout_posterior$cov_info[[1L]]
  expect_false(is.null(cov1))
  expect_true(all(is.finite(cov1$V_mat)))
  expect_equal(cov1$V_mat, t(cov1$V_mat), tolerance = 1e-10)
  expect_true(all(eigen(cov1$V_mat, symmetric = TRUE, only.values = TRUE)$values > 0.0))
})

test_that("snap_bottom_up_laplace escapes single-edge collinearity valleys via neuron-joint Laplace BF", {
  set.seed(10)
  torch::torch_manual_seed(10)
  n <- 400L
  x_mat <- matrix(runif((n + 200L) * 10L, min = 0.5, max = 2.5), nrow = n + 200L, ncol = 10L)
  y_vec <- (x_mat[, 1]^(1.0 / 3.0)) * (x_mat[, 2]^(2.0 / 3.0)) + rnorm(n + 200L, 0.0, 0.005)
  x_t <- torch::torch_tensor(x_mat[1:n, , drop = FALSE], dtype = torch::torch_float32(), device = "cpu")
  y_t <- torch::torch_tensor(y_vec[1:n], dtype = torch::torch_float32(), device = "cpu")
  train_full <- list(x = x_t, y = y_t, n = n)

  sizes <- c(10L, 12L, 4L, 1L)
  layer_acts <- list(list(clog = 10L, id = 2L), list(exp = 3L, id = 1L))
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.25, depth_decay = 0.4, complexity_weight = 0.3, input_skip = TRUE)
  inits <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  m <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes, prior = priors,
    std = rep(5.0, 3L), inclusion_inits = inits, activations = layer_acts,
    input_skip = TRUE, flow = FALSE, device = "cpu", use_concrete = FALSE, rho_init = -3.5
  )

  m$set_debias_mode(TRUE, deterministic_mpm = TRUE)
  l1 <- m$layers$children[[1L]]
  l2 <- m$layers$children[[2L]]
  ol <- m$out_layer
  torch::with_no_grad({
    l1$alpha_active_path$zero_()
    l1$alpha_active_path[1L, 1L]$fill_(1.0)
    l1$alpha_active_path[2L, 2L]$fill_(1.0)

    l2$alpha_active_path$zero_()
    l2$alpha_active_path[1L, 1L]$fill_(1.0)
    l2$alpha_active_path[1L, 2L]$fill_(1.0)
    l2$weight_mean$zero_()
    l2$weight_mean[1L, 1L]$fill_(0.330)
    l2$weight_mean[1L, 2L]$fill_(0.659)
    l2$bias_mean$zero_()
    l2$bias_active <- rep(FALSE, 4L)

    ol$alpha_active_path$zero_()
    ol$alpha_active_path[1L, 1L]$fill_(1.0)
    ol$weight_mean$zero_()
    ol$weight_mean[1L, 1L]$fill_(1.016)
    ol$bias_mean$zero_()
    ol$bias_mean[1L]$fill_(-0.016)
    ol$bias_active <- TRUE
  })

  pre_l1_act <- as.matrix(l1$alpha_active_path$detach()$cpu())
  pre_l2_act <- as.matrix(l2$alpha_active_path$detach()$cpu())
  pre_ol_act <- as.matrix(ol$alpha_active_path$detach()$cpu())

  LBBNN:::snap_bottom_up_laplace(
    LBBNN = m, train_full = train_full, prior_sd_post = 5.0,
    snap_tol = 0.08, polish_steps = 40L
  )

  expect_equal(as.numeric(l2$weight_mean[1L, 1L]$detach()$cpu()), 1.0 / 3.0, tolerance = 1e-7)
  expect_equal(as.numeric(l2$weight_mean[1L, 2L]$detach()$cpu()), 2.0 / 3.0, tolerance = 1e-7)
  expect_identical(as.matrix(l1$alpha_active_path$detach()$cpu()), pre_l1_act)
  expect_identical(as.matrix(l2$alpha_active_path$detach()$cpu()), pre_l2_act)
  expect_identical(as.matrix(ol$alpha_active_path$detach()$cpu()), pre_ol_act)
})

test_that("forward_symbolic_mpm_functional matches MPM forward and post_train_fullcov_vi captures correlations", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)
  set.seed(2026)
  torch::torch_manual_seed(2026)

  # Part 1: Functional equivalence on multi-layer clog/exp/sin/square/id with snapped constant
  n_eq <- 60L
  x_eq <- matrix(runif(n_eq * 4L, min = 0.6, max = 2.2), nrow = n_eq, ncol = 4L)
  x_eq_t <- torch::torch_tensor(x_eq, dtype = torch::torch_float32(), device = "cpu")
  sizes_eq <- c(4L, 6L, 4L, 1L)
  acts_eq <- list(
    list(clog = 2L, id = 2L, sin = 1L, square = 1L),
    list(exp = 2L, id = 1L, sin = 1L)
  )
  priors_eq <- compute_symbolic_priors(sizes_eq, acts_eq, base_prior = 0.25, input_skip = TRUE)
  inits_eq <- matrix(rep(c(-0.5, 1.5), 3L), nrow = 2L, ncol = 3L)
  m_eq <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes_eq, prior = priors_eq,
    std = rep(5.0, 3L), inclusion_inits = inits_eq, activations = acts_eq,
    input_skip = TRUE, flow = FALSE, device = "cpu",
    use_concrete = FALSE, rho_init = -3.5
  )
  m_eq$set_debias_mode(TRUE, deterministic_mpm = TRUE)
  l1_eq <- m_eq$layers$children[[1L]]
  l2_eq <- m_eq$layers$children[[2L]]
  ol_eq <- m_eq$out_layer
  torch::with_no_grad({
    l1_eq$alpha_active_path$zero_()
    l1_eq$alpha_active_path[1L, 1L]$fill_(1.0)
    l1_eq$alpha_active_path[2L, 2L]$fill_(1.0)
    l1_eq$alpha_active_path[3L, 3L]$fill_(1.0)
    l1_eq$alpha_active_path[5L, 4L]$fill_(1.0)
    l1_eq$bias_active <- c(FALSE, FALSE, TRUE, FALSE, TRUE, FALSE)
    l1_eq$weight_mean[5L, 4L]$fill_(pi)
    l1_eq$snapped_rationals <- list("5_4" = list(row = 5L, col = 4L, q_val = pi))
    l1_eq$weight_grad_mask[5L, 4L]$fill_(0.0)

    l2_eq$alpha_active_path$zero_()
    l2_eq$alpha_active_path[1L, 1L]$fill_(1.0)
    l2_eq$alpha_active_path[1L, 2L]$fill_(1.0)
    l2_eq$alpha_active_path[3L, 5L]$fill_(1.0)
    l2_eq$alpha_active_path[4L, 3L]$fill_(1.0)
    l2_eq$bias_active <- c(FALSE, FALSE, TRUE, FALSE)

    ol_eq$alpha_active_path$zero_()
    ol_eq$alpha_active_path[1L, 1L]$fill_(1.0)
    ol_eq$alpha_active_path[1L, 3L]$fill_(1.0)
    ol_eq$alpha_active_path[1L, 4L]$fill_(1.0)
    ol_eq$alpha_active_path[1L, 4L + 3L]$fill_(1.0)
    ol_eq$bias_active <- TRUE
  })

  pmap_eq <- build_mpm_param_map(m_eq)
  theta_eq_t <- torch::torch_tensor(pmap_eq$theta_init, dtype = torch::torch_float32(), device = "cpu")
  y_ref <- as.matrix(m_eq(x_eq_t, MPM = TRUE)$detach()$cpu())
  y_func_1d <- as.matrix(forward_symbolic_mpm_functional(m_eq, x_eq_t, theta_eq_t, pmap_eq)$detach()$cpu())
  expect_lt(max(abs(y_func_1d - y_ref)), 1e-6)

  theta_batch <- theta_eq_t$unsqueeze(1L)$expand(c(4L, pmap_eq$k_free))
  y_func_batch <- forward_symbolic_mpm_functional(m_eq, x_eq_t, theta_batch, pmap_eq)$detach()$cpu()
  expect_equal(as.integer(dim(y_func_batch)), c(4L, n_eq, 1L))
  expect_lt(max(abs(as.matrix(y_func_batch[3L, , , drop = FALSE]$squeeze(1L)) - y_ref)), 1e-6)

  # Part 2: 2-parameter coupled collinear toy problem
  n_toy <- 250L
  z_shared <- rnorm(n_toy)
  x1_toy <- z_shared + rnorm(n_toy, 0.0, 0.25)
  x2_toy <- z_shared + rnorm(n_toy, 0.0, 0.25)
  x_toy <- cbind(x1_toy, x2_toy)
  y_toy <- 2.0 * x1_toy - 1.0 * x2_toy + rnorm(n_toy, 0.0, 0.2)
  dl_toy <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_toy, dtype = torch::torch_float32()),
    torch::torch_tensor(y_toy, dtype = torch::torch_float32())
  ), batch_size = n_toy, shuffle = FALSE)

  sizes_toy <- c(2L, 1L, 1L)
  acts_toy <- list(list(id = 1L))
  priors_toy <- compute_symbolic_priors(sizes_toy, acts_toy, base_prior = 0.5, input_skip = TRUE)
  inits_toy <- matrix(c(-0.5, 1.5, -0.5, 1.5), nrow = 2L, ncol = 2L)
  m_toy <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes_toy, prior = priors_toy,
    std = rep(5.0, 2L), inclusion_inits = inits_toy, activations = acts_toy,
    input_skip = TRUE, flow = FALSE, device = "cpu", use_concrete = FALSE, rho_init = -3.5
  )
  m_toy$set_debias_mode(TRUE, deterministic_mpm = TRUE)
  ol_toy <- m_toy$out_layer
  l1_toy <- m_toy$layers$children[[1L]]
  ol_toy$bias_active <- FALSE
  torch::with_no_grad({
    l1_toy$alpha_active_path$zero_()
    ol_toy$alpha_active_path$zero_()
    ol_toy$alpha_active_path[1L, 2L]$fill_(1.0) # x1
    ol_toy$alpha_active_path[1L, 3L]$fill_(1.0) # x2
    ols_coef <- as.numeric(stats::coef(stats::lm(y_toy ~ x1_toy + x2_toy - 1)))
    ol_toy$weight_mean$zero_()
    ol_toy$weight_mean[1L, 2L]$fill_(ols_coef[1L])
    ol_toy$weight_mean[1L, 3L]$fill_(ols_coef[2L])
    ol_toy$bias_mean$zero_()
  })
  m_toy$readout_posterior <- list(sentinel = TRUE)

  act_snap_l1 <- as.matrix(l1_toy$alpha_active_path$detach()$cpu())
  act_snap_ol <- as.matrix(ol_toy$alpha_active_path$detach()$cpu())
  w_snap_ol <- as.matrix(ol_toy$weight_mean$detach()$cpu())
  snap_rat_l1 <- l1_toy$snapped_rationals
  snap_rat_ol <- ol_toy$snapped_rationals

  vi <- post_train_fullcov_vi(
    LBBNN = m_toy, train_dl = dl_toy, prior_sd = 5.0,
    steps = 400L, mc_draws = 32L, lr = 0.01, device = "cpu"
  )

  expect_equal(vi$k_free, 2L)
  expect_true(all(is.finite(vi$mu)))
  expect_true(all(is.finite(vi$Sigma)))
  expect_true(all(diag(vi$L) > 0.0))
  expect_equal(vi$L[upper.tri(vi$L)], 0.0)
  eig_vals <- eigen(vi$Sigma, symmetric = TRUE, only.values = TRUE)$values
  expect_true(all(eig_vals > 0.0))

  corr_12 <- stats::cov2cor(vi$Sigma)[1L, 2L]
  expect_lt(corr_12, -0.5)
  expect_true(all(abs(vi$mu - ols_coef) < 0.1))

  expect_identical(as.matrix(l1_toy$alpha_active_path$detach()$cpu()), act_snap_l1)
  expect_identical(as.matrix(ol_toy$alpha_active_path$detach()$cpu()), act_snap_ol)
  expect_identical(as.matrix(ol_toy$weight_mean$detach()$cpu()), w_snap_ol)
  expect_identical(l1_toy$snapped_rationals, snap_rat_l1)
  expect_identical(ol_toy$snapped_rationals, snap_rat_ol)
  expect_identical(m_toy$readout_posterior, list(sentinel = TRUE))
})

test_that("post_train_conditional_posterior supports fullcov_vi, meanfield_vi, full_laplace, and mnf cleanly", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)
  set.seed(777)
  torch::torch_manual_seed(777)

  n_tr <- 180L
  x_tr <- cbind(
    runif(n_tr, -1.5, 1.5),
    runif(n_tr, -1.5, 1.5)
  )
  y_tr <- 1.8 * sin(pi * 0.5 * x_tr[, 1]) + 0.7 * x_tr[, 2] + rnorm(n_tr, 0.0, 0.15)
  dl_tr <- torch::dataloader(torch::tensor_dataset(
    torch::torch_tensor(x_tr, dtype = torch::torch_float32()),
    torch::torch_tensor(y_tr, dtype = torch::torch_float32())
  ), batch_size = n_tr, shuffle = FALSE)

  sizes <- c(2L, 3L, 1L)
  acts <- list(list(sin = 1L, square = 1L, id = 1L))
  priors <- compute_symbolic_priors(sizes, acts, base_prior = 0.4, input_skip = TRUE)
  inits <- matrix(c(-0.5, 1.5, -0.5, 1.5), nrow = 2L, ncol = 2L)
  m <- lbbnn_symbolic_net(
    problem_type = "regression", sizes = sizes, prior = priors,
    std = rep(5.0, 2L), inclusion_inits = inits, activations = acts,
    input_skip = TRUE, flow = FALSE, device = "cpu"
  )
  m$set_debias_mode(TRUE, deterministic_mpm = TRUE)
  l1 <- m$layers$children[[1L]]
  ol <- m$out_layer
  torch::with_no_grad({
    l1$alpha_active_path$zero_()
    l1$alpha_active_path[1L, 1L]$fill_(1.0)
    l1$weight_mean$zero_()
    l1$weight_mean[1L, 1L]$fill_(pi / 2.0)
    l1$bias_mean$zero_()
    l1$bias_active <- c(TRUE, FALSE, FALSE)

    ol$alpha_active_path$zero_()
    ol$alpha_active_path[1L, 1L]$fill_(1.0)
    ol$alpha_active_path[1L, 3L + 2L]$fill_(1.0) # skip x2
    ol$weight_mean$zero_()
    ol$weight_mean[1L, 1L]$fill_(1.8)
    ol$weight_mean[1L, 5L]$fill_(0.7)
    ol$bias_mean$zero_()
    ol$bias_active <- TRUE
  })

  pre_l1 <- as.matrix(l1$alpha_active_path$detach()$cpu())
  pre_ol <- as.matrix(ol$alpha_active_path$detach()$cpu())
  pre_s1 <- l1$snapped_rationals
  pre_so <- ol$snapped_rationals

  for (meth in c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf")) {
    cp <- post_train_conditional_posterior(
      LBBNN = m, train_dl = dl_tr, method = meth,
      prior_sd = 5.0, steps = 150L, mc_draws = 16L, lr = 0.01, device = "cpu"
    )
    expect_identical(cp$method, meth)
    expect_equal(cp$k_free, 5L)
    expect_true(all(is.finite(cp$invgamma_a)) && all(cp$invgamma_a > 0))
    expect_true(all(is.finite(cp$invgamma_b)) && all(cp$invgamma_b > 0))
    draws <- cp$sample_fn(200L)
    expect_equal(dim(draws$theta), c(200L, 5L))
    expect_equal(dim(draws$sigma2), c(200L, 1L))
    expect_true(all(is.finite(draws$theta)))
    expect_true(all(is.finite(draws$sigma2)) && all(draws$sigma2 > 0))
    expect_true(all(apply(draws$theta, 2L, stats::sd) > 0))
    expect_identical(as.matrix(l1$alpha_active_path$detach()$cpu()), pre_l1)
    expect_identical(as.matrix(ol$alpha_active_path$detach()$cpu()), pre_ol)
    expect_identical(l1$snapped_rationals, pre_s1)
    expect_identical(ol$snapped_rationals, pre_so)
  }
})

test_that("binary classification supports pure-LRT, unified_laplace_prune, Farey snapping, and fullcov_vi", {
  skip_if_not(torch_available())
  torch::torch_set_num_threads(1L)
  set.seed(2026)
  torch::torch_manual_seed(2026)

  n_all <- 400L
  n_tr <- 300L
  X <- matrix(runif(n_all * 4L, min = 0.2, max = 2.0), nrow = n_all, ncol = 4L)
  colnames(X) <- paste0("x", 1:4)
  eta <- 3.0 * sin(pi * X[, 1]) - 2.0 * (X[, 2] - 1.1)^2
  y <- stats::rbinom(n_all, size = 1L, prob = stats::plogis(eta))

  dl_tr <- torch::dataloader(
    torch::tensor_dataset(
      torch::torch_tensor(X[1:n_tr, , drop = FALSE], dtype = torch::torch_float32()),
      torch::torch_tensor(as.numeric(y[1:n_tr]), dtype = torch::torch_float32())
    ),
    batch_size = 100L, shuffle = TRUE
  )

  layer_acts <- list(list(sin = 2L, square = 2L, id = 2L))
  sizes <- c(4L, 6L, 1L)
  priors <- compute_symbolic_priors(sizes, layer_acts, base_prior = 0.35, depth_decay = 0.4, complexity_weight = 0.3, input_skip = TRUE)

  inits <- matrix(rep(c(-0.5, 1.5), 2L), nrow = 2L, ncol = 2L)
  fit <- fit_symbolic_lbbnn_multistart(
    model_factory = function() {
      lbbnn_symbolic_net(
        problem_type = "binary classification",
        sizes = sizes,
        prior = priors,
        std = rep(5.0, 2L),
        inclusion_inits = inits,
        activations = layer_acts,
        input_skip = TRUE,
        flow = FALSE,
        device = "cpu",
        use_concrete = FALSE,
        rho_init = -3.5
      )
    },
    train_dl = dl_tr,
    n_restarts = 2L,
    seed = 2026L,
    epochs = 220L,
    debias_epochs = 80L,
    lr = 0.02,
    lambda_lr_mult = 2.5,
    lr_schedule = "cosine",
    burnin_frac = 0.0,
    kl_warmup_frac = 0.30,
    prior_sd_post = 5.0,
    post_mode = "unified_laplace_prune",
    post_uq_method = "fullcov_vi",
    snap_rationals = TRUE,
    select_by = "stage2_laplace",
    verbose = FALSE
  )

  m <- fit$model
  expect_false(is.null(m$raw_state))
  for (li in seq_along(m$layers$children)) {
    m_now <- as.matrix(m$layers$children[[li]]$alpha_active_path$detach()$cpu()) > 0.5
    m_raw <- m$raw_state$layers[[li]]$alpha_active_path > 0.5
    expect_true(all(m_now <= m_raw))
  }
  out_now <- as.matrix(m$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  out_raw <- m$raw_state$out_layer$alpha_active_path > 0.5
  expect_true(all(out_now <= out_raw))

  sym <- extract_symbolic_mpm(m, var_names = colnames(X))
  expect_true(is.character(sym$formula_str[1L]) && nzchar(sym$formula_str[1L]))

  cp <- m$conditional_posterior
  expect_identical(cp$method, "fullcov_vi")
  expect_true(all(is.na(cp$invgamma_a)))
  draws <- cp$sample_fn(100L)
  expect_equal(nrow(draws$theta), 100L)
  if (cp$k_free > 0L) {
    expect_true(all(is.finite(draws$theta)))
  }

  x_te_t <- torch::torch_tensor(X[(n_tr + 1L):n_all, , drop = FALSE], dtype = torch::torch_float32())
  y_te <- y[(n_tr + 1L):n_all]
  pmap <- build_mpm_param_map(m)
  torch::with_no_grad({
    th_t <- if (cp$k_free > 0L) torch::torch_tensor(draws$theta, dtype = torch::torch_float32()) else NULL
    preds_s <- forward_symbolic_mpm_functional(m, x_te_t, th_t, pmap)
    p_bar <- as.numeric(torch::torch_mean(preds_s, dim = 1L)$squeeze()$cpu())
  })
  expect_true(all(is.finite(p_bar)) && all(p_bar > 0.0 & p_bar < 1.0))
  auroc <- as.numeric(pROC::auc(pROC::roc(y_te, p_bar, quiet = TRUE)))
  expect_gt(auroc, 0.85)
})

