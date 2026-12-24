#' @title Euclidean Greatest Common Divisor for Integers
#' @keywords internal
gcd_int <- function(a, b) {
  a <- abs(as.integer(a))
  b <- abs(as.integer(b))
  if (b == 0L) {
    return(a)
  }
  Recall(b, a %% b)
}

#' @title General Irreducible Rational Candidates (Farey Sequence / Continued Fractions)
#' @description Programmatically enumerates all irreducible rational fractions
#' \eqn{p/q \in \mathbb{Q}} with \eqn{1 \le q \le q_{\max}} and
#' \eqn{|p/q| \le \text{max\_abs}} (optionally multiplied by \eqn{\pi} for phase
#' constants in trigonometric operators), without any benchmark-specific
#' hardcoding.
#' @param q_max Integer maximum denominator, default \code{6L}.
#' @param max_abs Numeric maximum absolute multiplier, default \code{3.0}.
#' @param pi_mult Logical, if \code{TRUE} returns rational multiples of \eqn{\pi}.
#' @return A \code{data.frame} with columns \code{val} and \code{label}.
#' @keywords internal
get_rational_candidates <- function(q_max = 6L, max_abs = 3.0, pi_mult = FALSE) {
  vals <- c(0.0)
  lbls <- c("0")
  q_max <- max(1L, as.integer(q_max))
  for (q in seq_len(q_max)) {
    p_lim <- as.integer(floor(max_abs * q + 1e-9))
    for (p in seq.int(-p_lim, p_lim)) {
      if (p == 0L) next
      if (gcd_int(p, q) == 1L) {
        frac <- p / q
        if (isTRUE(pi_mult)) {
          val <- frac * pi
          if (q == 1L && p == 1L) {
            lbl <- "pi"
          } else if (q == 1L && p == -1L) {
            lbl <- "-pi"
          } else if (q == 1L) {
            lbl <- sprintf("%d*pi", p)
          } else if (p == 1L) {
            lbl <- sprintf("pi/%d", q)
          } else if (p == -1L) {
            lbl <- sprintf("-pi/%d", q)
          } else {
            lbl <- sprintf("(%d/%d)*pi", p, q)
          }
        } else {
          val <- frac
          lbl <- if (q == 1L) as.character(p) else sprintf("%d/%d", p, q)
        }
        vals <- c(vals, val)
        lbls <- c(lbls, lbl)
      }
    }
  }
  df <- data.frame(val = vals, label = lbls, stringsAsFactors = FALSE)
  df[order(df$val), , drop = FALSE]
}

#' @title Extract Full Dataset Tensors from a Dataloader
#' @keywords internal
extract_dl_tensors <- function(dl, device = "cpu") {
  if (is.list(dl) && !is.null(dl$x) && !is.null(dl$y)) {
    return(dl)
  }
  if (!is.null(dl$dataset) && !is.null(dl$dataset$tensors) && length(dl$dataset$tensors) >= 2L) {
    x_all <- dl$dataset$tensors[[1]]$to(device = device)
    y_cat <- dl$dataset$tensors[[2]]$to(device = device)
    if (length(dim(y_cat)) == 2L && dim(y_cat)[2] == 1L) {
      y_all <- y_cat$squeeze(dim = 2L)
    } else {
      y_all <- y_cat
    }
    return(list(x = x_all, y = y_all, n = as.integer(dim(x_all)[1])))
  }
  xs <- list()
  ys <- list()
  coro::loop(for (b in dl) {
    xs[[length(xs) + 1L]] <- b[[1]]$to(device = device)
    ys[[length(ys) + 1L]] <- b[[2]]$to(device = device)
  })
  x_all <- torch::torch_cat(xs, dim = 1)
  y_cat <- torch::torch_cat(ys, dim = 1)
  if (length(dim(y_cat)) == 2L && dim(y_cat)[2] == 1L) {
    y_all <- y_cat$squeeze(dim = 2L)
  } else {
    y_all <- y_cat
  }
  list(x = x_all, y = y_all, n = as.integer(dim(x_all)[1]))
}

#' @title Compute Deterministic MPM Hidden+Skip Basis Features
#' @keywords internal
extract_mpm_features <- function(LBBNN, x_ten) {
  x_in <- x_ten$view(c(-1, LBBNN$sizes[1]))
  if (!isTRUE(LBBNN$input_skip)) {
    h <- x_in
    for (l in LBBNN$layers$children) {
      h <- if (isTRUE(LBBNN$is_symbolic)) l(h, MPM = TRUE) else LBBNN$act(l(h, MPM = TRUE))
    }
    return(h)
  }
  l0 <- LBBNN$layers$children$`0`
  h <- if (isTRUE(LBBNN$is_symbolic)) l0(x_in, MPM = TRUE) else LBBNN$act(l0(x_in, MPM = TRUE))
  j <- 1L
  for (l in LBBNN$layers$children) {
    if (j > 1L) {
      h_cat <- torch::torch_cat(c(h, x_in), dim = 2)
      h <- if (isTRUE(LBBNN$is_symbolic)) l(h_cat, MPM = TRUE) else LBBNN$act(l(h_cat, MPM = TRUE))
    }
    j <- j + 1L
  }
  torch::torch_cat(c(h, x_in), dim = 2)
}

#' @title Compute Bernoulli Prior Log-Odds Along Active MPM Subgraph
#' @description Computes \eqn{\sum_{\hat{\gamma}_{jk}^{(l)} = 1} \log(\pi_{jk}^{(l)} / (1 - \pi_{jk}^{(l)}))}
#'   over all non-parameter-free active-path edges (reachable from \code{out_row}
#'   when specified, or across all outputs when \code{NULL}).
#' @keywords internal
compute_active_log_prior <- function(LBBNN, out_row = NULL, active_out_cols = NULL) {
  safe_logit <- function(p) {
    p_c <- pmin(pmax(p, 1e-6), 1.0 - 1e-6)
    log(p_c / (1.0 - p_c))
  }
  get_lam_mask <- function(layer, nr, nc) {
    if (!is.null(layer$lambda_grad_mask)) {
      as.matrix(layer$lambda_grad_mask$detach()$cpu()) > 0.5
    } else {
      matrix(TRUE, nrow = nr, ncol = nc)
    }
  }

  out_act <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  out_pi <- as.matrix(LBBNN$out_layer$alpha_prior$detach()$cpu())
  out_lam <- get_lam_mask(LBBNN$out_layer, nrow(out_act), ncol(out_act))
  n_hid <- length(LBBNN$layers$children)

  if (is.null(out_row)) {
    mask_out <- out_act & out_lam
    tot <- if (any(mask_out)) sum(safe_logit(out_pi[mask_out])) else 0.0
    for (l in LBBNN$layers$children) {
      act_l <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
      lam_l <- get_lam_mask(l, nrow(act_l), ncol(act_l))
      m_l <- act_l & lam_l
      if (any(m_l)) {
        pi_l <- as.matrix(l$alpha_prior$detach()$cpu())
        tot <- tot + sum(safe_logit(pi_l[m_l]))
      }
    }
    return(tot)
  }

  cols <- if (!is.null(active_out_cols)) {
    c_int <- as.integer(active_out_cols)
    c_int[!is.na(c_int) & c_int >= 1L & c_int <= ncol(out_act)]
  } else {
    which(out_act[out_row, ])
  }
  if (length(cols) == 0L) {
    return(0.0)
  }
  cols_valid <- cols[out_lam[out_row, cols]]
  tot <- if (length(cols_valid) > 0L) sum(safe_logit(out_pi[out_row, cols_valid])) else 0.0

  if (n_hid == 0L) {
    return(tot)
  }
  n_last <- as.integer(LBBNN$layers$children[[n_hid]]$out_features)
  active_prev <- cols[cols <= n_last]
  for (l_idx in rev(seq_len(n_hid))) {
    if (length(active_prev) == 0L) break
    l <- LBBNN$layers$children[[l_idx]]
    act_l <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
    lam_l <- get_lam_mask(l, nrow(act_l), ncol(act_l))
    pi_l <- as.matrix(l$alpha_prior$detach()$cpu())
    m_sub <- act_l[active_prev, , drop = FALSE] & lam_l[active_prev, , drop = FALSE]
    if (any(m_sub)) {
      pi_sub <- pi_l[active_prev, , drop = FALSE]
      tot <- tot + sum(safe_logit(pi_sub[m_sub]))
    }
    if (l_idx > 1L) {
      n_prev <- as.integer(LBBNN$layers$children[[l_idx - 1L]]$out_features)
      active_prev <- which(colSums(act_l[active_prev, seq_len(n_prev), drop = FALSE]) > 0)
    } else {
      active_prev <- integer(0)
    }
  }
  tot
}

#' @title Compute Deterministic MPM MSE and Bayesian Laplace Posterior Score
#' @keywords internal
compute_mpm_bic <- function(LBBNN, x_ten, y_ten, k_eff, out_row = NULL, include_prior = TRUE) {
  n <- as.numeric(dim(x_ten)[1])
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  torch::with_no_grad({
    pred <- LBBNN(x_ten, MPM = TRUE)
    if (q_out == 1L) {
      pred_q <- pred$squeeze(dim = 2L)
      y_q <- if (length(dim(y_ten)) > 1L) y_ten$squeeze(dim = 2L) else y_ten
      mse <- as.numeric(torch::torch_mean((pred_q - y_q)^2)$cpu())
      mse_safe <- max(mse, 1e-12)
      bic_raw <- n * log(mse_safe) + k_eff * log(n)
    } else if (!is.null(out_row)) {
      pred_r <- pred[, out_row]
      y_r <- y_ten[, out_row]
      mse <- as.numeric(torch::torch_mean((pred_r - y_r)^2)$cpu())
      mse_safe <- max(mse, 1e-12)
      bic_raw <- n * log(mse_safe) + k_eff * log(n)
    } else {
      mse_vec <- as.numeric(torch::torch_mean((pred - y_ten)^2, dim = 1)$cpu())
      mse <- mean(mse_vec)
      bic_raw <- sum(n * log(pmax(mse_vec, 1e-12))) + k_eff * log(n)
    }
  })
  log_prior_m <- if (isTRUE(include_prior)) compute_active_log_prior(LBBNN, out_row = out_row) else 0.0
  bic <- bic_raw - 2.0 * log_prior_m
  list(mse = mse, bic = bic, bic_raw = bic_raw, log_prior = log_prior_m)
}

#' @title Train a Neuro-Symbolic LBBNN with Variational Search & Bayesian Laplace Post-Training
#' @description
#' Implements the two-phase optimization protocol for Neuro-Symbolic Input-Skip
#' LBBNNs:
#' \enumerate{
#'   \item \strong{Stage 1 (Variational Structure Search):} Trains via Adam with
#'     analytic Jeffreys-marginalized profile Gaussian likelihood (or Bernoulli/categorical
#'     NLL for classification), linear KL warm-up
#'     \eqn{\beta_{\text{KL}}(t) = \min(1, t / \lfloor \text{kl\_warmup\_frac} \cdot E \rfloor)},
#'     exponential Concrete temperature annealing from \code{tau_start} to
#'     \code{tau_end}, \code{exp} domain clamping regularization, and gradient
#'     norm clipping.
#'   \item \strong{Stage 2 (MPM Extraction & Bayesian Laplace Post-Training):}
#'     Extracts strictly nested active-path binary masks
#'     \eqn{\hat{\gamma}_{i,j}^{\text{path}(l)}} from Stage 1 (\eqn{\mathcal{M} \subseteq \mathcal{M}_{\text{MPM}}}),
#'     polarizes active logic literals to \eqn{\{\pm 1\}}, optimizes surviving
#'     active continuous weights under diffuse \eqn{\mathcal{N}(0, \sigma_{\text{post}}^2)}
#'     slab, applies rational Farey Bayes factor exponent/phase snapping, and computes
#'     conjugate NIG / Laplace readout posteriors strictly within \eqn{\bm{\Phi}_{\text{MPM}}(\bm{X})}.
#' }
#' @param epochs Integer, number of Stage 1 variational training epochs.
#' @param LBBNN An instance of \code{\link{lbbnn_net}}.
#' @param lr Numeric learning rate for Stage 1 Adam optimizer (default \code{0.02}).
#' @param train_dl A \code{torch::dataloader} for training data.
#' @param val_dl Optional \code{torch::dataloader} for validation BIC evaluation
#'   in Stage 2 (defaults to \code{train_dl} if \code{NULL}).
#' @param device Character, compute device (\code{"cpu"}, \code{"cuda"}, \code{"mps"}).
#' @param kl_warmup_frac Numeric fraction of Stage 1 epochs for linear KL
#'   warm-up (default \code{0.3}).
#' @param tau_start Starting Concrete relaxation temperature (default \code{0.40}).
#' @param tau_end Ending Concrete relaxation temperature (default \code{0.04}).
#' @param lambda_domain Penalty weight for \code{exp} clamping excess (default \code{1.0}).
#' @param max_grad_norm Maximum gradient norm for clipping (default \code{1.0}).
#' @param debias_epochs Integer, number of Stage 2 MAP post-training epochs (default \code{150}).
#' @param debias_lr Numeric learning rate for Stage 2 Adam optimizer (default \code{0.005}).
#' @param debias_optimizer Character, \code{"adam"} (default) or \code{"lbfgs"}.
#' @param snap_rationals Logical, whether to perform conditional Laplace BIC rational
#'   snapping on exponents, phases, and biases (default \code{TRUE}).
#' @param snap_tol Numeric tolerance \eqn{|w - q| < \text{snap\_tol}} for
#'   rational snapping (default \code{0.08}).
#' @param delta_bic_cutoff Numeric maximum \eqn{\Delta \text{BIC}} to accept a
#'   snapped rational exponent (default \code{2.0}).
#' @param prune_bic Logical, whether to prune redundant/weak active edges strictly
#'   within \eqn{\mathcal{M}_{\text{MPM}}} using BIC during Stage 2 (default \code{TRUE}).
#' @param prune_readout Logical, whether to additionally run backward NIG/Laplace
#'   marginal-likelihood pruning on the readout layer (default \code{FALSE}).
#' @param prior_sd_post Numeric prior standard deviation \eqn{\sigma_{\text{post}}}
#'   for Bayesian Laplace readout post-training (default \code{5.0}).
#' @param var_mode Character Stage-1 noise variance mode for regression:
#'   \code{"jeffreys_profile"} (default; exact analytic Jeffreys-marginalized
#'   profile Gaussian NLL), \code{"fixed"}, \code{"oracle"}, or \code{"jeffreys_ema"}.
#' @param oracle_sigma Optional numeric vector/scalar noise SD for
#'   \code{var_mode = "oracle"}.
#' @param rho_sigma Numeric EMA decay rate for \code{var_mode = "jeffreys_ema"}
#'   (default \code{0.10}).
#' @param post_mode Character Stage-2 post-training mode conditional on the
#'   Stage-1 MPM subspace \eqn{\mathcal{M}_{\text{MPM}}}:
#'   \code{"unified_laplace_prune"} (default; single-prior, heuristic-free
#'   top-down greedy Laplace pruning + bottom-up conditional MAP Farey snapping),
#'   \code{"laplace_nig_subspace"} (symbolic duplicate-path consolidation +
#'   exact conjugate NIG / Laplace marginal-likelihood selection strictly on
#'   \eqn{\bm{\Phi}_{\text{MPM}}(\bm{X})}), \code{"variational_only"},
#'   \code{"variational_readout_prune"}, \code{"fixed_mask_map"} (fixed-mask
#'   continuous MAP + conjugate Laplace readout without structural pruning), or
#'   \code{"none"} (raw deterministic Stage-1 MPM with zero post-training).
#' @param burnin_frac Numeric fraction of warmup epochs held at \eqn{\beta_{\text{KL}} = 0} (default \code{0.0}).
#' @param lr_schedule Character Stage-1 learning-rate schedule:
#'   \code{"cosine"} (default; 70\% constant then cosine decay to \code{0.1 * lr}
#'   on weight/scale parameters and \code{0.5 * lambda_lr} on logits) or \code{"constant"}.
#' @param lambda_lr_mult Numeric multiplier applied to the inclusion logit learning
#'   rate (\code{lambda_l}, \code{bias_lambda_l}) relative to \code{lr} (default \code{2.5}).
#' @param elbo_mc_draws Integer number of Monte Carlo forward passes used to
#'   evaluate end-of-Stage-1 ELBO (default \code{20L}).
#' @param post_uq_method Character conditional posterior backend for Step P
#'   (\code{"fullcov_vi"}, \code{"meanfield_vi"}, \code{"full_laplace"},
#'   \code{"mnf"}, \code{"readout_laplace"}, or \code{"none"}).
#' @param verbose Logical, whether to print progress messages (default \code{FALSE}).
#' @return Invisibly returns a list with Stage 1 & Stage 2 loss histories,
#'   active path densities, ELBO, rational snapping summary, and readout posteriors.
#' @export
train_symbolic_lbbnn <- function(epochs,
                                 LBBNN,
                                 lr = 0.02,
                                 train_dl,
                                 val_dl = NULL,
                                 device = "cpu",
                                 kl_warmup_frac = 0.3,
                                 tau_start = 0.40,
                                 tau_end = 0.04,
                                 lambda_domain = 1.0,
                                 max_grad_norm = 1.0,
                                 debias_epochs = 150L,
                                 debias_lr = 0.005,
                                 debias_optimizer = c("adam", "lbfgs"),
                                 snap_rationals = TRUE,
                                 snap_tol = 0.08,
                                 delta_bic_cutoff = 2.0,
                                 prune_bic = TRUE,
                                 prune_readout = FALSE,
                                 prior_sd_post = 5.0,
                                 var_mode = c("jeffreys_profile", "fixed", "oracle", "jeffreys_ema"),
                                 oracle_sigma = NULL,
                                 rho_sigma = 0.10,
                                 post_mode = c("unified_laplace_prune", "laplace_nig_subspace", "variational_only", "variational_readout_prune", "fixed_mask_map", "none"),
                                 verbose = FALSE,
                                 burnin_frac = 0.0,
                                 lr_schedule = c("cosine", "constant"),
                                 elbo_mc_draws = 20L,
                                 lambda_lr_mult = 2.5,
                                 post_uq_method = c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace", "none")) {
  debias_optimizer <- match.arg(debias_optimizer)
  var_mode <- match.arg(var_mode)
  post_mode <- match.arg(post_mode)
  lr_schedule <- match.arg(lr_schedule)
  post_uq_method <- match.arg(post_uq_method)

  start_time <- base::proc.time()
  s1 <- run_stage1_vi(
    epochs = epochs, LBBNN = LBBNN, lr = lr, train_dl = train_dl,
    device = device, kl_warmup_frac = kl_warmup_frac,
    tau_start = tau_start, tau_end = tau_end,
    lambda_domain = lambda_domain, max_grad_norm = max_grad_norm,
    var_mode = var_mode, oracle_sigma = oracle_sigma, rho_sigma = rho_sigma,
    verbose = verbose, burnin_frac = burnin_frac,
    lr_schedule = lr_schedule, elbo_mc_draws = elbo_mc_draws,
    lambda_lr_mult = lambda_lr_mult
  )
  s2 <- run_stage2_post(
    LBBNN = LBBNN, train_dl = train_dl, val_dl = val_dl, device = device,
    max_grad_norm = max_grad_norm, debias_epochs = debias_epochs,
    debias_lr = debias_lr, debias_optimizer = debias_optimizer,
    snap_rationals = snap_rationals, snap_tol = snap_tol,
    delta_bic_cutoff = delta_bic_cutoff, prune_bic = prune_bic,
    prune_readout = prune_readout, prior_sd_post = prior_sd_post,
    var_mode = var_mode, sigma2_hat = s1$sigma2_hat,
    post_mode = post_mode, post_uq_method = post_uq_method, verbose = verbose
  )

  elapsed <- base::proc.time() - start_time
  LBBNN$elapsed_time <- elapsed[[3]]

  invisible(list(
    loss = s1$loss,
    debias_loss = s2$debias_loss,
    density = s1$density,
    density_active_path = LBBNN$density_active_path(),
    stage1_sigma_hat = LBBNN$stage1_sigma_hat,
    stage1_elbo = LBBNN$stage1_elbo,
    snapped_rationals = s2$snapped_rationals,
    readout_posterior = LBBNN$readout_posterior,
    conditional_posterior = LBBNN$conditional_posterior
  ))
}

#' @title Balanced Scale-Safe Initialization for Exponential and Readout Units
#' @description Runs \code{S = 5L} no-grad forward passes over training covariates
#' to measure incoming column magnitudes \eqn{s_k = \max(1, \max_i |\tilde{u}_{ik}|)}.
#' For hidden \code{exp} rows, normal-scale or \code{clog}-wired inputs keep clean
#' \eqn{U(-0.1, 0.1)} weights while unblocked extreme-scale inputs (\eqn{s_k > 10})
#' are scaled into \eqn{U(-0.5/s_k, 0.5/s_k)} with capped dispersion;
#' finally, unblocked \code{out_layer} columns exceeding scale \eqn{2.0} are normalized
#' so skip and hidden basis units start on an equal footing.
#' @keywords internal
init_exp_scale_safe <- function(LBBNN, x_ten, y_ten = NULL) {
  if (!isTRUE(LBBNN$is_symbolic)) {
    return(invisible(NULL))
  }
  layers_list <- LBBNN$layers$children
  if (length(layers_list) == 0L) {
    return(invisible(NULL))
  }

  was_training <- isTRUE(LBBNN$training)
  LBBNN$eval()
  on.exit(if (was_training) LBBNN$train(), add = TRUE)

  torch::with_no_grad({
    x_raw <- x_ten$view(c(-1, LBBNN$sizes[1]))
    n_mc <- 5L
    h_list <- NULL
    for (l_idx in seq_along(layers_list)) {
      l <- layers_list[[l_idx]]
      x_in_list <- lapply(seq_len(n_mc), function(s) {
        if (l_idx == 1L) {
          x_raw
        } else if (isTRUE(LBBNN$input_skip)) {
          torch::torch_cat(c(h_list[[s]], x_raw), dim = 2L)
        } else {
          h_list[[s]]
        }
      })
      if (!is.null(l$act_vec)) {
        exp_rows <- which(l$act_vec == "exp")
        if (length(exp_rows) > 0L) {
          x_mat <- do.call(rbind, lapply(x_in_list, function(xt) as.matrix(xt$detach()$cpu())))
          d_in <- ncol(x_mat)
          s_k <- apply(abs(x_mat), 2L, function(v) {
            v <- v[is.finite(v)]
            if (length(v) == 0L) 1.0 else max(1.0, max(v))
          })
          w_mask_mat <- if (!is.null(l$weight_grad_mask)) {
            as.matrix(l$weight_grad_mask$detach()$cpu())
          } else {
            matrix(1.0, nrow = l$out_features, ncol = d_in)
          }
          for (r_exp in exp_rows) {
            for (c_col in seq_len(d_in)) {
              if (w_mask_mat[r_exp, c_col] > 0.5 && s_k[c_col] > 10.0) {
                l$weight_mean[r_exp, c_col]$fill_(stats::runif(1L, min = -0.5 / s_k[c_col], max = 0.5 / s_k[c_col]))
                sig_cap <- max(min(0.0025, 0.05 / s_k[c_col]), 1e-6)
                rho_cap <- max(-12.0, log(expm1(sig_cap)))
                if (as.numeric(l$weight_rho[r_exp, c_col]$cpu()) > rho_cap) {
                  l$weight_rho[r_exp, c_col]$fill_(rho_cap)
                }
              }
            }
          }
        }
      }
      h_list <- lapply(x_in_list, function(xin) l(xin, MPM = FALSE))
    }

    # Balance out_layer column scales so large raw skips do not drown hidden basis units
    f_list <- lapply(seq_len(n_mc), function(s) {
      if (isTRUE(LBBNN$input_skip)) torch::torch_cat(c(h_list[[s]], x_raw), dim = 2L) else h_list[[s]]
    })
    f_mat <- do.call(rbind, lapply(f_list, function(ft) as.matrix(ft$detach()$cpu())))
    out_w_mask <- if (!is.null(LBBNN$out_layer$weight_grad_mask)) {
      as.matrix(LBBNN$out_layer$weight_grad_mask$detach()$cpu())
    } else {
      matrix(1.0, nrow = LBBNN$out_layer$out_features, ncol = ncol(f_mat))
    }
    for (k in seq_len(ncol(f_mat))) {
      if (all(out_w_mask[, k] <= 0.5)) next
      fk <- f_mat[, k]
      fk <- fk[is.finite(fk)]
      if (length(fk) > 0L) {
        s_out_k <- max(1.0, stats::sd(fk), as.numeric(stats::quantile(abs(fk), 0.95, names = FALSE)), na.rm = TRUE)
        if (is.finite(s_out_k) && s_out_k > 2.0) {
          LBBNN$out_layer$weight_mean[, k]$div_(s_out_k)
        }
      }
    }
    if (!is.null(y_ten) && identical(LBBNN$problem_type, "regression")) {
      if (as.integer(LBBNN$out_layer$out_features) == 1L) {
        y_mean <- mean(as.numeric(y_ten$detach()$cpu()), na.rm = TRUE)
        if (is.finite(y_mean) && abs(y_mean) > 5.0) {
          LBBNN$out_layer$bias_mean$fill_(y_mean)
        }
      } else {
        y_mat_init <- as.matrix(y_ten$detach()$cpu())
        y_means <- colMeans(y_mat_init, na.rm = TRUE)
        if (all(is.finite(y_means)) && any(abs(y_means) > 5.0)) {
          y_init_vec <- ifelse(abs(y_means) > 5.0, y_means, 0.0)
          LBBNN$out_layer$bias_mean$copy_(
            torch::torch_tensor(y_init_vec, dtype = torch::torch_float32(), device = LBBNN$device)
          )
        }
      }
    }
    LBBNN$enforce_constraints()
  })
  invisible(NULL)
}

#' @title Count Effective Free Parameters in Post-Trained MPM Network
#' @keywords internal
count_model_k_eff <- function(LBBNN) {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  out_act <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  bias_act <- if (!is.null(LBBNN$out_layer$bias_active)) {
    as.logical(LBBNN$out_layer$bias_active)
  } else {
    rep(TRUE, q_out)
  }
  k_tot <- as.numeric(sum(out_act) + sum(bias_act))
  if (!is.null(LBBNN$out_layer$snapped_rationals) && length(LBBNN$out_layer$snapped_rationals) > 0L) {
    k_tot <- k_tot - 0.5 * length(LBBNN$out_layer$snapped_rationals)
  }
  for (l in LBBNN$layers$children) {
    act_m <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
    if (!any(act_m)) next
    act_vec <- if (!is.null(l$act_vec)) l$act_vec else rep("cont", nrow(act_m))
    b_mask <- if (!is.null(l$bias_grad_mask)) as.numeric(l$bias_grad_mask$cpu()) > 0.5 else rep(TRUE, nrow(act_m))
    b_vals <- as.numeric(l$bias_mean$detach()$cpu())
    snapped_keys <- if (!is.null(l$snapped_rationals) && length(l$snapped_rationals) > 0L) {
      names(l$snapped_rationals)
    } else {
      character(0)
    }
    for (r in seq_len(nrow(act_m))) {
      cols_r <- which(act_m[r, ])
      if (length(cols_r) == 0L) next
      op_r <- act_vec[r]
      if (op_r == "clog") next
      if (op_r %in% c("logic_and", "logic_or")) {
        k_tot <- k_tot + 0.5 * length(cols_r)
      } else {
        for (c_i in cols_r) {
          key <- paste0(r, "_", c_i)
          k_tot <- k_tot + if (key %in% snapped_keys) 0.5 else 1.0
        }
        if (b_mask[r] && abs(b_vals[r]) > 1e-6) {
          k_tot <- k_tot + 1.0
        }
      }
    }
  }
  max(1.0, k_tot)
}

#' @title Multi-Start Laplace Marginal Likelihood Selection for Symbolic LBBNN
#' @description
#' Runs the complete two-phase pipeline (Stage-1 variational structure search
#' plus strictly nested Stage-2 Bayesian Laplace post-training inside
#' \eqn{\mathcal{M}_{\text{MPM}}}) across \code{n_restarts} independent
#' initializations (sub-seeds \code{seed * 100 + k}), and selects the chain
#' maximizing the Bayesian Laplace log marginal likelihood on the training set
#' \eqn{\log p(\mathcal{D}_{\text{train}} \mid \mathcal{M}_k) \approx -\frac{1}{2}\mathrm{BIC}_{\text{train}}(\mathcal{M}_k)}.
#' @param model_factory Zero-argument function returning a fresh
#'   \code{\link{lbbnn_net}} / \code{\link{lbbnn_symbolic_net}} instance.
#' @param n_restarts Integer number of independent chains (default \code{3L}).
#' @param seed Integer base seed (sub-seeds \code{seed * 100 + k}).
#' @param select_by Character restart selection criterion: \code{"stage2_laplace"}
#'   (default) or \code{"stage1_elbo"}.
#' @inheritParams train_symbolic_lbbnn
#' @return Invisibly returns a list with \code{model}, \code{fit},
#'   \code{best_restart}, \code{stage1_elbos}, \code{stage2_bics}, and
#'   \code{stage2_log_mls}.
#' @export
fit_symbolic_lbbnn_multistart <- function(model_factory,
                                          epochs = 600L,
                                          lr = 0.02,
                                          train_dl,
                                          val_dl = NULL,
                                          device = "cpu",
                                          n_restarts = 3L,
                                          seed = 1L,
                                          kl_warmup_frac = 0.3,
                                          tau_start = 0.40,
                                          tau_end = 0.04,
                                          lambda_domain = 1.0,
                                          max_grad_norm = 1.0,
                                          debias_epochs = 150L,
                                          debias_lr = 0.005,
                                          debias_optimizer = c("adam", "lbfgs"),
                                          snap_rationals = TRUE,
                                          snap_tol = 0.08,
                                          delta_bic_cutoff = 2.0,
                                          prune_bic = TRUE,
                                          prune_readout = FALSE,
                                          prior_sd_post = 5.0,
                                          var_mode = c("jeffreys_profile", "fixed", "oracle", "jeffreys_ema"),
                                          oracle_sigma = NULL,
                                          rho_sigma = 0.10,
                                          post_mode = c("unified_laplace_prune", "laplace_nig_subspace", "variational_only", "variational_readout_prune", "fixed_mask_map", "none"),
                                          verbose = FALSE,
                                          burnin_frac = 0.0,
                                          lr_schedule = c("cosine", "constant"),
                                          elbo_mc_draws = 20L,
                                          select_by = c("stage2_laplace", "stage1_elbo"),
                                          lambda_lr_mult = 2.5,
                                          post_uq_method = c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace", "none")) {
  debias_optimizer <- match.arg(debias_optimizer)
  var_mode <- match.arg(var_mode)
  post_mode <- match.arg(post_mode)
  lr_schedule <- match.arg(lr_schedule)
  select_by <- match.arg(select_by)
  post_uq_method <- match.arg(post_uq_method)
  n_restarts <- max(1L, as.integer(n_restarts))

  t_start <- base::proc.time()
  train_full <- extract_dl_tensors(train_dl, device = device)
  cands <- vector("list", n_restarts)
  elbos <- rep(-Inf, n_restarts)
  bics <- rep(Inf, n_restarts)
  log_mls <- rep(-Inf, n_restarts)
  has_act <- logical(n_restarts)

  for (k in seq_len(n_restarts)) {
    sub_seed <- as.integer(seed) * 100L + k
    set.seed(sub_seed)
    torch::torch_manual_seed(sub_seed)
    m_k <- model_factory()
    s1_k <- run_stage1_vi(
      epochs = epochs, LBBNN = m_k, lr = lr, train_dl = train_dl,
      device = device, kl_warmup_frac = kl_warmup_frac,
      tau_start = tau_start, tau_end = tau_end,
      lambda_domain = lambda_domain, max_grad_norm = max_grad_norm,
      var_mode = var_mode, oracle_sigma = oracle_sigma, rho_sigma = rho_sigma,
      verbose = verbose, burnin_frac = burnin_frac, train_full = train_full,
      lr_schedule = lr_schedule, elbo_mc_draws = elbo_mc_draws,
      lambda_lr_mult = lambda_lr_mult
    )
    s2_k <- run_stage2_post(
      LBBNN = m_k, train_dl = train_full, val_dl = val_dl, device = device,
      max_grad_norm = max_grad_norm, debias_epochs = debias_epochs,
      debias_lr = debias_lr, debias_optimizer = debias_optimizer,
      snap_rationals = snap_rationals, snap_tol = snap_tol,
      delta_bic_cutoff = delta_bic_cutoff, prune_bic = prune_bic,
      prune_readout = prune_readout, prior_sd_post = prior_sd_post,
      var_mode = var_mode, sigma2_hat = s1_k$sigma2_hat,
      post_mode = post_mode, post_uq_method = "none", verbose = verbose
    )

    elbo_k <- if (is.finite(m_k$stage1_elbo)) m_k$stage1_elbo else -Inf
    if (m_k$problem_type == "regression") {
      k_eff_k <- if (identical(post_mode, "unified_laplace_prune")) count_unified_k_eff(m_k) else count_model_k_eff(m_k)
      bic_k <- compute_mpm_bic(m_k, train_full$x, train_full$y, k_eff = k_eff_k)$bic
      log_ml_k <- if (is.finite(bic_k)) -0.5 * bic_k else -Inf
    } else if (identical(m_k$problem_type, "binary classification")) {
      k_eff_k <- if (identical(post_mode, "unified_laplace_prune")) count_unified_k_eff(m_k) else count_model_k_eff(m_k)
      torch::with_no_grad({
        p_k_t <- m_k(train_full$x, MPM = TRUE)
        p_k_1d <- if (length(dim(p_k_t)) > 1L) p_k_t$squeeze(dim = 2L) else p_k_t
        p_k <- pmin(pmax(as.numeric(p_k_1d$detach()$cpu()), 1e-12), 1.0 - 1e-12)
      })
      y_k <- as.numeric(train_full$y$cpu())
      bce_k <- -sum(y_k * log(p_k) + (1.0 - y_k) * log(1.0 - p_k))
      log_p_k <- compute_active_log_prior(m_k)
      bic_k <- 2.0 * bce_k + k_eff_k * log(as.numeric(train_full$n)) - 2.0 * log_p_k
      log_ml_k <- if (is.finite(bic_k)) -0.5 * bic_k else -Inf
    } else {
      bic_k <- -2.0 * elbo_k
      log_ml_k <- elbo_k
    }
    m_k$stage2_bic_train <- bic_k
    m_k$stage2_log_ml <- log_ml_k

    cands[[k]] <- list(model = m_k, s1 = s1_k, s2 = s2_k)
    elbos[k] <- elbo_k
    bics[k] <- bic_k
    log_mls[k] <- log_ml_k
    has_act[k] <- as.numeric(torch::torch_sum(m_k$out_layer$alpha_active_path)$cpu()) > 0
  }

  if (select_by == "stage1_elbo") {
    valid_s1 <- has_act & is.finite(elbos)
    pool_idx <- if (any(valid_s1)) {
      which(valid_s1)
    } else if (any(is.finite(elbos))) {
      which(is.finite(elbos))
    } else {
      seq_len(n_restarts)
    }
    best_k <- pool_idx[which.max(elbos[pool_idx])]
  } else {
    pool_idx <- if (any(has_act & is.finite(log_mls))) which(has_act & is.finite(log_mls)) else seq_len(n_restarts)
    best_k <- pool_idx[which.max(log_mls[pool_idx])]
  }
  best_model <- cands[[best_k]]$model
  best_s1 <- cands[[best_k]]$s1
  s2 <- cands[[best_k]]$s2
  if (best_model$problem_type %in% c("regression", "binary classification") && !identical(post_mode, "none")) {
    post_train_conditional_posterior(
      LBBNN = best_model,
      train_dl = train_full,
      method = post_uq_method,
      prior_sd = prior_sd_post,
      device = device
    )
  }

  elapsed <- base::proc.time() - t_start
  best_model$elapsed_time <- elapsed[[3]]

  fit_res <- list(
    loss = best_s1$loss,
    debias_loss = s2$debias_loss,
    density = best_s1$density,
    density_active_path = best_model$density_active_path(),
    stage1_sigma_hat = best_model$stage1_sigma_hat,
    stage1_elbo = best_model$stage1_elbo,
    stage2_bic_train = best_model$stage2_bic_train,
    stage2_log_ml = best_model$stage2_log_ml,
    best_restart = best_k,
    stage1_elbos = elbos,
    stage2_bics = bics,
    stage2_log_mls = log_mls,
    snapped_rationals = s2$snapped_rationals,
    readout_posterior = best_model$readout_posterior,
    conditional_posterior = best_model$conditional_posterior
  )
  invisible(list(
    model = best_model,
    fit = fit_res,
    best_restart = best_k,
    stage1_elbos = elbos,
    stage2_bics = bics,
    stage2_log_mls = log_mls
  ))
}

#' @title Stage 1 Variational Structure Search
#' @keywords internal
run_stage1_vi <- function(epochs,
                          LBBNN,
                          lr = 0.02,
                          train_dl,
                          device = "cpu",
                          kl_warmup_frac = 0.3,
                          tau_start = 0.40,
                          tau_end = 0.04,
                          lambda_domain = 1.0,
                          max_grad_norm = 1.0,
                          var_mode = c("jeffreys_profile", "fixed", "oracle", "jeffreys_ema"),
                          oracle_sigma = NULL,
                          rho_sigma = 0.10,
                          verbose = FALSE,
                          burnin_frac = 0.35,
                          train_full = NULL,
                          lr_schedule = c("constant", "cosine"),
                          elbo_mc_draws = 20L,
                          lambda_lr_mult = 1.0) {
  var_mode <- match.arg(var_mode)
  lr_schedule <- match.arg(lr_schedule)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  LBBNN$set_debias_mode(FALSE, deterministic_mpm = FALSE)
  LBBNN$enforce_constraints()

  if (is.null(train_full)) {
    train_full <- extract_dl_tensors(train_dl, device = device)
  }
  init_exp_scale_safe(LBBNN, train_full$x, train_full$y)
  n_tr_int <- as.integer(dim(train_full$x)[1])
  n_tr_full <- as.numeric(n_tr_int)
  use_full_batch <- (is.list(train_dl) && !is.null(train_dl$x))
  bs <- if (!isTRUE(use_full_batch) && !is.null(train_dl$batch_size) &&
    is.numeric(train_dl$batch_size) && is.finite(train_dl$batch_size)) {
    max(1L, min(n_tr_int, as.integer(train_dl$batch_size)))
  } else if (isTRUE(use_full_batch)) {
    n_tr_int
  } else {
    max(1L, min(128L, n_tr_int))
  }
  y_tr_mat <- if (q_out == 1L) {
    matrix(as.numeric(train_full$y$cpu()), ncol = 1L)
  } else {
    as.matrix(train_full$y$cpu())
  }
  y_var_vec <- pmax(apply(y_tr_mat, 2L, stats::var), 1e-6)
  if (var_mode == "oracle") {
    if (is.null(oracle_sigma)) oracle_sigma <- rep(1.0, q_out)
    sigma2_hat <- pmax(rep(as.numeric(oracle_sigma)^2, length.out = q_out), 1e-10)
  } else if (var_mode == "jeffreys_ema" || var_mode == "jeffreys_profile") {
    sigma2_hat <- y_var_vec
  } else {
    sigma2_hat <- rep(0.5, q_out)
  }

  p_names <- names(LBBNN$parameters)
  lam_mask_p <- if (!is.null(p_names)) grepl("lambda", p_names) else rep(FALSE, length(LBBNN$parameters))
  weight_params <- unname(LBBNN$parameters[!lam_mask_p])
  lambda_params <- unname(LBBNN$parameters[lam_mask_p])
  lr_lam_base <- lr * as.numeric(lambda_lr_mult)
  has_two_groups <- (length(weight_params) > 0L && length(lambda_params) > 0L)
  opt <- if (has_two_groups) {
    torch::optim_adam(list(
      list(params = weight_params, lr = lr),
      list(params = lambda_params, lr = lr_lam_base)
    ))
  } else {
    torch::optim_adam(LBBNN$parameters, lr = lr)
  }
  losses <- numeric(epochs)
  densities <- numeric(epochs)
  warmup_steps <- max(1L, as.integer(floor(kl_warmup_frac * epochs)))
  n_batches <- if (isTRUE(use_full_batch) || bs >= n_tr_int) 1L else as.integer(ceiling(n_tr_int / bs))
  burnin_steps <- if (var_mode %in% c("jeffreys_ema", "jeffreys_profile")) as.integer(floor(burnin_frac * warmup_steps)) else 0L
  ramp_end_step <- warmup_steps
  decay_start <- as.integer(floor(0.70 * epochs))
  eps_sigma2 <- 1e-8

  for (epoch in seq_len(epochs)) {
    if (lr_schedule == "cosine" && epoch > decay_start && epochs > decay_start) {
      prog <- (epoch - decay_start) / max(1.0, as.numeric(epochs - decay_start))
      lr_w_t <- (0.1 * lr) + 0.5 * (0.9 * lr) * (1.0 + cos(pi * prog))
      lr_l_t <- (0.5 * lr_lam_base) + 0.5 * (0.5 * lr_lam_base) * (1.0 + cos(pi * prog))
    } else {
      lr_w_t <- lr
      lr_l_t <- lr_lam_base
    }
    if (has_two_groups) {
      opt$param_groups[[1]]$lr <- lr_w_t
      opt$param_groups[[2]]$lr <- lr_l_t
    } else {
      for (pg_i in seq_along(opt$param_groups)) {
        opt$param_groups[[pg_i]]$lr <- lr_w_t
      }
    }
    beta_kl <- if (epoch <= burnin_steps) {
      0.0
    } else {
      min(1.0, (epoch - burnin_steps) / max(1L, ramp_end_step - burnin_steps))
    }
    tau_t <- tau_start * ((tau_end / tau_start)^(epoch / max(1L, epochs)))
    LBBNN$set_temperature(tau_t)
    LBBNN$train()

    batch_losses <- c()
    sse_epoch_vec <- numeric(q_out)
    sigma2_eff <- if (var_mode == "jeffreys_ema") {
      sigma2_hat + 0.002 * tau_t * y_var_vec
    } else {
      sigma2_hat
    }
    inv_2s2 <- torch::torch_tensor(1.0 / (2.0 * sigma2_eff), dtype = torch::torch_float32(), device = device)
    eff_grad_cap <- if (var_mode == "fixed") {
      max_grad_norm
    } else if (var_mode == "jeffreys_profile") {
      max(max_grad_norm, 20.0)
    } else {
      max_grad_norm * max(1.0, 0.5 / min(sigma2_eff))
    }

    step_stage1_batch <- function(data, target, kl_weight_b) {
      b_size <- as.numeric(dim(data)[1])
      opt$zero_grad()
      output <- LBBNN(data, MPM = FALSE)

      if (LBBNN$problem_type == "multiclass classification" ||
        LBBNN$problem_type == "MNIST") {
        target <- target$to(dtype = torch::torch_long())
        nll_loss <- LBBNN$loss_fn(output, target)
      } else if (identical(LBBNN$problem_type, "binary classification")) {
        out_1d <- if (length(dim(output)) > 1L) output$squeeze(dim = 2L) else output
        tgt_1d <- if (length(dim(target)) > 1L && dim(target)[2] == 1L) target$squeeze(dim = 2L) else target
        p_hat <- torch::torch_clamp(out_1d, min = 1e-6, max = 1.0 - 1e-6)
        nll_loss <- torch::nnf_binary_cross_entropy(p_hat, tgt_1d, reduction = "sum")
      } else {
        if (q_out == 1L) {
          output <- output$squeeze(dim = 2L)
          if (length(dim(target)) > 1L && dim(target)[2] == 1L) {
            target <- target$squeeze(dim = 2L)
          }
          diff2 <- (output - target)^2
          sse_b <- torch::torch_sum(diff2)
          sse_epoch_vec[1] <<- sse_epoch_vec[1] + as.numeric(sse_b$detach()$cpu())
          if (var_mode == "jeffreys_profile") {
            mse_b <- sse_b / max(1.0, b_size)
            nll_loss <- (0.5 * b_size) * torch::torch_log(mse_b + eps_sigma2)
          } else if (var_mode == "fixed") {
            nll_loss <- LBBNN$loss_fn(output, target)
          } else {
            nll_loss <- sse_b / (2.0 * sigma2_eff[1])
          }
        } else {
          diff2 <- (output - target)^2
          sse_cols <- torch::torch_sum(diff2, dim = 1L)
          sse_epoch_vec <<- sse_epoch_vec + as.numeric(sse_cols$detach()$cpu())
          if (var_mode == "jeffreys_profile") {
            mse_cols <- sse_cols / max(1.0, b_size)
            nll_loss <- (0.5 * b_size) * torch::torch_sum(torch::torch_log(mse_cols + eps_sigma2))
          } else if (var_mode == "fixed") {
            nll_loss <- LBBNN$loss_fn(output, target)
          } else {
            nll_loss <- torch::torch_sum(sse_cols * inv_2s2)
          }
        }
      }

      kl_term <- beta_kl * (LBBNN$kl_div() * kl_weight_b)
      dom_term <- lambda_domain * LBBNN$domain_loss()
      loss <- nll_loss + kl_term + dom_term

      loss$backward()
      LBBNN$mask_frozen_grads()
      torch::nn_utils_clip_grad_norm_(LBBNN$parameters, max_norm = eff_grad_cap)
      opt$step()
      LBBNN$enforce_constraints()
      as.numeric(loss$item())
    }

    if (isTRUE(use_full_batch) || bs >= n_tr_int) {
      batch_losses <- step_stage1_batch(train_full$x, train_full$y, kl_weight_b = 1.0)
    } else {
      perm <- sample.int(n_tr_int)
      batch_losses <- numeric(n_batches)
      b_i <- 0L
      for (b_start in seq.int(1L, n_tr_int, by = bs)) {
        b_i <- b_i + 1L
        b_end <- min(n_tr_int, b_start + bs - 1L)
        idx <- perm[b_start:b_end]
        idx_t <- torch::torch_tensor(idx, dtype = torch::torch_long(), device = device)
        data <- train_full$x$index_select(1L, idx_t)
        target <- train_full$y$index_select(1L, idx_t)
        kl_weight_b <- if (var_mode == "jeffreys_profile" ||
          LBBNN$problem_type %in% c("binary classification", "multiclass classification", "MNIST")) {
          length(idx) / max(1.0, n_tr_full)
        } else {
          1.0 / max(1.0, n_batches)
        }
        batch_losses[b_i] <- step_stage1_batch(data, target, kl_weight_b = kl_weight_b)
      }
    }

    if (var_mode == "jeffreys_ema" && LBBNN$problem_type == "regression" && epoch >= 5L) {
      torch::with_no_grad({
        LBBNN$eval()
        pred_det <- LBBNN(train_full$x, MPM = FALSE)
        if (q_out == 1L) {
          pred_det <- pred_det$squeeze(dim = 2L)
          y_det <- if (length(dim(train_full$y)) > 1L && dim(train_full$y)[2] == 1L) {
            train_full$y$squeeze(dim = 2L)
          } else {
            train_full$y
          }
          mse_det <- as.numeric(torch::torch_mean((pred_det - y_det)^2)$cpu())
        } else {
          mse_det <- as.numeric(torch::torch_mean((pred_det - train_full$y)^2, dim = 1L)$cpu())
        }
        LBBNN$train()
      })
      mse_det[!is.finite(mse_det)] <- y_var_vec[!is.finite(mse_det)]
      rho_cur <- if (epoch <= warmup_steps) 0.40 else rho_sigma
      sigma2_hat <- pmin(y_var_vec, (1.0 - rho_cur) * sigma2_hat + rho_cur * pmax(mse_det, 1e-6 * y_var_vec))
    } else if (var_mode == "jeffreys_profile" && LBBNN$problem_type == "regression") {
      sigma2_hat <- pmax(sse_epoch_vec / max(1.0, n_tr_full), eps_sigma2)
    }

    losses[epoch] <- mean(batch_losses)
    densities[epoch] <- LBBNN$density()
    if (isTRUE(verbose) && (epoch %% max(1L, floor(epochs / 5)) == 0L || epoch == epochs)) {
      message(sprintf(
        "[Stage 1] Epoch %d/%d | loss = %.4f | beta_KL = %.2f | tau = %.3f | density = %.3f | sigma_hat = %.4f",
        epoch, epochs, losses[epoch], beta_kl, tau_t, densities[epoch], sqrt(mean(sigma2_hat))
      ))
    }
  }

  # Compute full-training-set Stage 1 NLL, KL, and unbiased S=5 Monte Carlo ELBO
  torch::with_no_grad({
    LBBNN$eval()
    if (LBBNN$problem_type == "regression") {
      y_det <- if (q_out == 1L && length(dim(train_full$y)) > 1L && dim(train_full$y)[2] == 1L) {
        train_full$y$squeeze(dim = 2L)
      } else {
        train_full$y
      }
      mc_draws <- max(1L, as.integer(elbo_mc_draws))
      mse_sum_vec <- numeric(q_out)
      nll_sum <- 0.0
      for (s_mc in seq_len(mc_draws)) {
        pred_tr <- LBBNN(train_full$x, MPM = FALSE)
        if (q_out == 1L) {
          pred_tr <- pred_tr$squeeze(dim = 2L)
          mse_s <- as.numeric(torch::torch_mean((pred_tr - y_det)^2)$cpu())
        } else {
          mse_s <- as.numeric(torch::torch_mean((pred_tr - y_det)^2, dim = 1L)$cpu())
        }
        mse_s[!is.finite(mse_s)] <- y_var_vec[!is.finite(mse_s)]
        mse_sum_vec <- mse_sum_vec + mse_s
        s2_for_nll <- if (var_mode == "jeffreys_profile" || var_mode == "jeffreys_ema") {
          pmax(mse_s, eps_sigma2)
        } else {
          sigma2_hat
        }
        nll_s <- if (var_mode == "jeffreys_profile") {
          0.5 * n_tr_full * sum(log(mse_s + eps_sigma2))
        } else if (var_mode == "fixed") {
          sum(0.5 * n_tr_full * mse_s)
        } else {
          sum(0.5 * n_tr_full * mse_s / pmax(s2_for_nll, 1e-10))
        }
        nll_sum <- nll_sum + nll_s
      }
      mse_tr_vec <- mse_sum_vec / mc_draws
      if (var_mode == "jeffreys_profile" || var_mode == "jeffreys_ema") {
        sigma2_hat <- pmax(mse_tr_vec, eps_sigma2)
      }
      nll_eval <- nll_sum / mc_draws
    } else if (identical(LBBNN$problem_type, "binary classification")) {
      y_det <- if (length(dim(train_full$y)) > 1L && dim(train_full$y)[2] == 1L) {
        train_full$y$squeeze(dim = 2L)
      } else {
        train_full$y
      }
      mc_draws <- max(1L, as.integer(elbo_mc_draws))
      nll_sum <- 0.0
      for (s_mc in seq_len(mc_draws)) {
        pred_tr <- LBBNN(train_full$x, MPM = FALSE)
        out_1d <- if (length(dim(pred_tr)) > 1L) pred_tr$squeeze(dim = 2L) else pred_tr
        p_tr <- torch::torch_clamp(out_1d, min = 1e-6, max = 1.0 - 1e-6)
        nll_s <- as.numeric(torch::nnf_binary_cross_entropy(p_tr, y_det, reduction = "sum")$detach()$cpu())
        if (!is.finite(nll_s)) nll_s <- n_tr_full * log(2.0)
        nll_sum <- nll_sum + nll_s
      }
      nll_eval <- nll_sum / mc_draws
      sigma2_hat <- NA_real_
    } else {
      nll_eval <- losses[length(losses)] * max(1.0, n_batches)
    }
    kl_eval <- as.numeric(LBBNN$kl_div()$detach()$cpu())
    LBBNN$train()
  })
  LBBNN$stage1_sigma_hat <- sqrt(sigma2_hat)
  LBBNN$stage1_nll <- nll_eval
  LBBNN$stage1_kl <- kl_eval
  LBBNN$stage1_loss <- nll_eval + kl_eval
  LBBNN$stage1_elbo <- -LBBNN$stage1_loss

  # Compute strictly nested Stage 1 active paths BEFORE recording raw_state
  if (isTRUE(LBBNN$input_skip)) {
    LBBNN$compute_paths_input_skip()
  } else {
    LBBNN$compute_paths()
  }

  LBBNN$raw_state <- list(
    layers = lapply(LBBNN$layers$children, function(l) {
      list(
        weight_mean = as.matrix(l$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(l$bias_mean$detach()$cpu()),
        alpha = as.matrix(torch::torch_sigmoid(l$lambda_l$detach())$cpu()),
        alpha_active_path = as.matrix(l$alpha_active_path$detach()$cpu())
      )
    }),
    out_layer = list(
      weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
      bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu()),
      alpha = as.matrix(torch::torch_sigmoid(LBBNN$out_layer$lambda_l$detach())$cpu()),
      alpha_active_path = as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu())
    )
  )
  LBBNN$raw_mpm_snapshot <- snapshot_mpm_state(LBBNN)

  list(loss = losses, density = densities, sigma2_hat = sigma2_hat)
}

#' @title Stage 2 Strictly Nested Bayesian Laplace Post-Training
#' @keywords internal
run_stage2_post <- function(LBBNN,
                            train_dl,
                            val_dl = NULL,
                            device = "cpu",
                            max_grad_norm = 1.0,
                            debias_epochs = 150L,
                            debias_lr = 0.005,
                            debias_optimizer = "adam",
                            snap_rationals = TRUE,
                            snap_tol = 0.08,
                            delta_bic_cutoff = 2.0,
                            prune_bic = TRUE,
                            prune_readout = FALSE,
                            prior_sd_post = 5.0,
                            var_mode = "jeffreys_profile",
                            sigma2_hat = NULL,
                            post_mode = "unified_laplace_prune",
                            post_uq_method = c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace", "none"),
                            verbose = FALSE) {
  post_uq_method <- match.arg(post_uq_method)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  train_full <- extract_dl_tensors(train_dl, device = device)
  if (identical(post_mode, "none")) {
    LBBNN$set_debias_mode(FALSE, deterministic_mpm = TRUE)
    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$raw_state$layers, function(l_st) {
        list(weight_mean = l_st$weight_mean, bias_mean = l_st$bias_mean)
      }),
      out_layer = list(
        weight_mean = LBBNN$raw_state$out_layer$weight_mean,
        bias_mean = LBBNN$raw_state$out_layer$bias_mean
      )
    )
    LBBNN$presnap_state <- snapshot_mpm_state(LBBNN)
    LBBNN$readout_posterior <- NULL
    torch::with_no_grad({
      if (q_out == 1L) {
        LBBNN$y <- as.numeric(train_full$y$cpu())
        LBBNN$r <- as.numeric(LBBNN(train_full$x, MPM = TRUE)$squeeze(dim = 2L)$cpu())
      } else {
        LBBNN$y <- as.matrix(train_full$y$cpu())
        LBBNN$r <- as.matrix(LBBNN(train_full$x, MPM = TRUE)$cpu())
      }
    })
    return(list(debias_loss = numeric(0), snapped_rationals = list()))
  }
  val_full <- if (is.null(val_dl)) train_full else extract_dl_tensors(val_dl, device = device)
  n_tr_full <- as.numeric(train_full$n)
  y_tr_mat <- if (q_out == 1L) matrix(as.numeric(train_full$y$cpu()), ncol = 1L) else as.matrix(train_full$y$cpu())
  y_var_vec <- pmax(apply(y_tr_mat, 2L, stats::var), 1e-6)
  if (is.null(sigma2_hat)) sigma2_hat <- y_var_vec

  # Stage 2A: Strictly freeze Stage-1 MPM mask & polarize active logic literals
  LBBNN$set_debias_mode(TRUE, deterministic_mpm = TRUE)

  if (identical(post_mode, "unified_laplace_prune")) {
    torch::with_no_grad({
      for (l_i in seq_along(LBBNN$layers$children)) {
        l_obj <- LBBNN$layers$children[[l_i]]
        if (!is.null(l_obj$bias_grad_mask)) {
          l_obj$bias_active <- as.numeric(l_obj$bias_grad_mask$detach()$cpu()) > 0.5
        } else {
          l_obj$bias_active <- rep(TRUE, as.integer(l_obj$out_features))
        }
      }
      LBBNN$out_layer$bias_active <- rep(TRUE, q_out)
    })
  }

  torch::with_no_grad({
    for (l in LBBNN$layers$children) {
      if (!is.null(l$logic_rows) && length(l$logic_rows) > 0L) {
        for (r_log in l$logic_rows) {
          w_row <- as.numeric(l$weight_mean[r_log, ]$cpu())
          w_pol <- ifelse(w_row >= 0, 1.0, -1.0)
          l$weight_mean[r_log, ]$copy_(
            torch::torch_tensor(w_pol, dtype = torch::torch_float32(), device = device)
          )
          l$weight_grad_mask[r_log, ]$fill_(0.0)
        }
      }
    }
  })

  # Deduplicate identical active logic_and/logic_or neurons strictly within M_MPM
  if (!(post_mode %in% c("fixed_mask_map", "unified_laplace_prune"))) {
    torch::with_no_grad({
      for (l_idx in seq_along(LBBNN$layers$children)) {
        l <- LBBNN$layers$children[[l_idx]]
        if (!is.null(l$logic_rows) && length(l$logic_rows) > 1L) {
          act_mat <- as.matrix(l$alpha_active_path$cpu())
          w_mat <- as.matrix(l$weight_mean$cpu())
          seen_sigs <- character(0)
          for (r in l$logic_rows) {
            active_cols <- which(act_mat[r, ] > 0.5)
            if (length(active_cols) == 0L) next
            sig <- paste0(l$act_vec[r], ":", paste0(active_cols, "=", sign(w_mat[r, active_cols]), collapse = ","))
            if (sig %in% seen_sigs) {
              l$alpha_active_path[r, ]$fill_(0.0)
              if (l_idx == length(LBBNN$layers$children)) {
                LBBNN$out_layer$alpha_active_path[, r]$fill_(0.0)
              }
            } else {
              seen_sigs <- c(seen_sigs, sig)
            }
          }
        }
      }
    })

    consolidate_id_into_readout(LBBNN)
  }

  s2_scale_vec <- if (var_mode %in% c("oracle", "jeffreys_ema", "jeffreys_profile")) sigma2_hat else y_var_vec
  inv_2s2_deb <- torch::torch_tensor(0.5 / pmax(s2_scale_vec, 1e-8), dtype = torch::torch_float32(), device = device)
  eval_debias_loss <- function() {
    out <- LBBNN(train_full$x, MPM = TRUE)
    if (LBBNN$problem_type == "multiclass classification" ||
      LBBNN$problem_type == "MNIST") {
      loss_fit <- LBBNN$loss_fn(out, train_full$y$to(dtype = torch::torch_long())) / max(1.0, n_tr_full)
    } else if (identical(LBBNN$problem_type, "binary classification")) {
      out_1d <- if (length(dim(out)) > 1L) out$squeeze(dim = 2L) else out
      y_t <- if (length(dim(train_full$y)) > 1L && dim(train_full$y)[2] == 1L) {
        train_full$y$squeeze(dim = 2L)
      } else {
        train_full$y
      }
      p_hat <- torch::torch_clamp(out_1d, min = 1e-6, max = 1.0 - 1e-6)
      loss_fit <- torch::nnf_binary_cross_entropy(p_hat, y_t, reduction = "mean")
    } else if (q_out == 1L) {
      out <- out$squeeze(dim = 2L)
      y_t <- if (length(dim(train_full$y)) > 1L && dim(train_full$y)[2] == 1L) {
        train_full$y$squeeze(dim = 2L)
      } else {
        train_full$y
      }
      mse_d <- torch::torch_mean((out - y_t)^2)
      loss_fit <- if (var_mode == "jeffreys_profile") {
        0.5 * torch::torch_log(mse_d + 1e-12)
      } else {
        mse_d / max(s2_scale_vec[1], 1e-8) * 0.5
      }
    } else {
      mse_vec <- torch::torch_mean((out - train_full$y)^2, dim = 1L)
      loss_fit <- if (var_mode == "jeffreys_profile") {
        0.5 * torch::torch_sum(torch::torch_log(mse_vec + 1e-12))
      } else {
        torch::torch_sum(mse_vec * inv_2s2_deb)
      }
    }
    l2_pen <- torch::torch_tensor(0.0, device = device)
    for (l in LBBNN$layers$children) {
      w_m <- l$alpha_active_path * (if (!is.null(l$weight_grad_mask)) l$weight_grad_mask else 1.0)
      l2_pen <- l2_pen + torch::torch_sum((l$weight_mean * w_m)^2)
      if (!is.null(l$bias_grad_mask)) {
        b_act <- (torch::torch_sum(l$alpha_active_path, dim = 2L) > 0)$to(dtype = torch::torch_float32()) * l$bias_grad_mask
        l2_pen <- l2_pen + torch::torch_sum((l$bias_mean * b_act)^2)
      }
    }
    l2_pen <- l2_pen + torch::torch_sum((LBBNN$out_layer$weight_mean * LBBNN$out_layer$alpha_active_path)^2)
    if (identical(post_mode, "unified_laplace_prune")) {
      b_out_act <- if (!is.null(LBBNN$out_layer$bias_active)) {
        torch::torch_tensor(as.numeric(LBBNN$out_layer$bias_active), dtype = torch::torch_float32(), device = device)
      } else {
        torch::torch_ones(q_out, device = device)
      }
      l2_pen <- l2_pen + torch::torch_sum((LBBNN$out_layer$bias_mean * b_out_act)^2)
    }
    loss_fit + (0.5 / (n_tr_full * (prior_sd_post^2))) * l2_pen
  }

  debias_losses <- numeric(max(0L, debias_epochs))
  if (debias_epochs > 0L) {
    if (debias_optimizer == "lbfgs") {
      opt_debias <- torch::optim_lbfgs(LBBNN$parameters, lr = debias_lr, max_iter = 20)
      for (ep in seq_len(debias_epochs)) {
        closure <- function() {
          opt_debias$zero_grad()
          loss_d <- eval_debias_loss()
          loss_d$backward()
          LBBNN$mask_frozen_grads()
          loss_d
        }
        loss_val <- tryCatch(opt_debias$step(closure), error = function(e) NULL)
        LBBNN$enforce_constraints()
        debias_losses[ep] <- if (!is.null(loss_val) && is.finite(as.numeric(loss_val$item()))) {
          as.numeric(loss_val$item())
        } else {
          NA_real_
        }
      }
    } else {
      opt_debias <- torch::optim_adam(LBBNN$parameters, lr = max(debias_lr, 0.01))
      for (ep in seq_len(debias_epochs)) {
        opt_debias$zero_grad()
        loss_d <- eval_debias_loss()
        loss_d$backward()
        LBBNN$mask_frozen_grads()
        torch::nn_utils_clip_grad_norm_(LBBNN$parameters, max_norm = max_grad_norm)
        opt_debias$step()
        LBBNN$enforce_constraints()
        debias_losses[ep] <- as.numeric(loss_d$item())
      }
      if (LBBNN$problem_type %in% c("regression", "binary classification") && isTRUE(LBBNN$is_symbolic)) {
        run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 4L, max_iter = 25L)
      }
    }
  }

  if (!identical(post_mode, "unified_laplace_prune")) {
    absorb_exp_biases(LBBNN)
  }
  if (!(post_mode %in% c("fixed_mask_map", "unified_laplace_prune"))) {
    consolidate_id_into_readout(LBBNN)
  }

  # Stage 2 post-training mode dispatch strictly within M_MPM
  snapped_records <- list()
  if (identical(post_mode, "unified_laplace_prune")) {
    if (LBBNN$problem_type %in% c("regression", "binary classification")) {
      prune_dead_paths_bidirectional(LBBNN)
      refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      prune_top_down_laplace(
        LBBNN = LBBNN,
        train_full = train_full,
        prior_sd_post = prior_sd_post,
        eval_debias_loss = eval_debias_loss,
        lbfgs_steps = 50L,
        top_k_refit = 6L
      )
      run_lbfgs_total_steps(LBBNN, eval_debias_loss, total_steps = 100L)
      if (identical(LBBNN$problem_type, "regression")) {
        post_train_laplace(
          LBBNN = LBBNN, train_dl = train_full, val_dl = train_full,
          prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
          snap_output_weights = FALSE, snap_tol = snap_tol, device = device
        )
      } else {
        refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      }
    }
    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$layers$children, function(l) {
        list(weight_mean = as.matrix(l$weight_mean$detach()$cpu()), bias_mean = as.numeric(l$bias_mean$detach()$cpu()))
      }),
      out_layer = list(
        weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu())
      )
    )
    LBBNN$presnap_state <- snapshot_mpm_state(LBBNN)
    if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic) && LBBNN$problem_type %in% c("regression", "binary classification")) {
      snapped_records <- snap_bottom_up_laplace(
        LBBNN = LBBNN,
        train_full = train_full,
        prior_sd_post = prior_sd_post,
        eval_debias_loss = eval_debias_loss,
        snap_tol = snap_tol,
        delta_bic_cutoff = delta_bic_cutoff,
        polish_steps = 40L,
        verbose = verbose
      )
      if (identical(LBBNN$problem_type, "regression")) {
        post_train_laplace(
          LBBNN = LBBNN, train_dl = train_full, val_dl = train_full,
          prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
          snap_output_weights = FALSE, snap_tol = snap_tol, device = device
        )
      } else {
        refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      }
    }
    if (!is.null(LBBNN$raw_state)) {
      for (l_i in seq_along(LBBNN$layers$children)) {
        m_now <- as.matrix(LBBNN$layers$children[[l_i]]$alpha_active_path$detach()$cpu()) > 0.5
        m_raw <- LBBNN$raw_state$layers[[l_i]]$alpha_active_path > 0.5
        if (!all(m_now <= m_raw)) {
          stop(sprintf("unified_laplace_prune violated strict MPM nesting at hidden layer %d", l_i))
        }
      }
      out_now <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
      out_raw <- LBBNN$raw_state$out_layer$alpha_active_path > 0.5
      if (!all(out_now <= out_raw)) {
        stop("unified_laplace_prune violated strict MPM nesting at out_layer")
      }
    }
  } else if (post_mode == "fixed_mask_map") {
    if (LBBNN$problem_type == "regression") {
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = FALSE, snap_tol = snap_tol, device = device
      )
    }
    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$layers$children, function(l) {
        list(weight_mean = as.matrix(l$weight_mean$detach()$cpu()), bias_mean = as.numeric(l$bias_mean$detach()$cpu()))
      }),
      out_layer = list(
        weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu())
      )
    )
    LBBNN$presnap_state <- snapshot_mpm_state(LBBNN)
    if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic) && LBBNN$problem_type == "regression") {
      snapped_records <- snap_rational_exponents(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        snap_tol = snap_tol, delta_bic_cutoff = delta_bic_cutoff,
        eval_debias_loss = eval_debias_loss, allow_zero_snap = FALSE, verbose = verbose
      )
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = FALSE, snap_tol = snap_tol, device = device
      )
    }
    # Assert zero structural pruning under fixed_mask_map
    if (!is.null(LBBNN$raw_state)) {
      for (l_i in seq_along(LBBNN$layers$children)) {
        m_now <- as.matrix(LBBNN$layers$children[[l_i]]$alpha_active_path$detach()$cpu()) > 0.5
        m_raw <- LBBNN$raw_state$layers[[l_i]]$alpha_active_path > 0.5
        if (!identical(m_now, m_raw)) {
          stop(sprintf("fixed_mask_map mutated hidden layer %d alpha_active_path", l_i))
        }
      }
      out_now <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
      out_raw <- LBBNN$raw_state$out_layer$alpha_active_path > 0.5
      if (!identical(out_now, out_raw)) {
        stop("fixed_mask_map mutated out_layer alpha_active_path")
      }
    }
  } else if (post_mode == "variational_only") {
    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$layers$children, function(l) {
        list(weight_mean = as.matrix(l$weight_mean$detach()$cpu()), bias_mean = as.numeric(l$bias_mean$detach()$cpu()))
      }),
      out_layer = list(
        weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu())
      )
    )
    if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic) && LBBNN$problem_type == "regression") {
      snapped_records <- snap_rational_exponents(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        snap_tol = snap_tol, delta_bic_cutoff = delta_bic_cutoff,
        eval_debias_loss = eval_debias_loss, verbose = verbose
      )
    }
    if (LBBNN$problem_type == "regression") {
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = isTRUE(snap_rationals) && q_out == 1L && isTRUE(LBBNN$is_symbolic),
        snap_tol = snap_tol, device = device
      )
    }
  } else if (post_mode == "variational_readout_prune") {
    if (LBBNN$problem_type == "regression") {
      variational_readout_prune(
        LBBNN = LBBNN, train_full = train_full, sigma2_hat = sigma2_hat,
        prior_sd_post = prior_sd_post, epochs = 150L, lr = 0.05, device = device
      )
    }
    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$layers$children, function(l) {
        list(weight_mean = as.matrix(l$weight_mean$detach()$cpu()), bias_mean = as.numeric(l$bias_mean$detach()$cpu()))
      }),
      out_layer = list(
        weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu())
      )
    )
    if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic) && LBBNN$problem_type == "regression") {
      snapped_records <- snap_rational_exponents(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        snap_tol = snap_tol, delta_bic_cutoff = delta_bic_cutoff,
        eval_debias_loss = eval_debias_loss, verbose = verbose
      )
    }
    if (LBBNN$problem_type == "regression") {
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = isTRUE(snap_rationals) && q_out == 1L && isTRUE(LBBNN$is_symbolic),
        snap_tol = snap_tol, device = device
      )
    }
  } else {
    # Mode "laplace_nig_subspace": Strictly within-MPM path consolidation +
    # readout backward selection w/ L-BFGS refit + rational BF snapping + NIG subspace
    if (LBBNN$problem_type == "regression") {
      consolidate_and_select_nig_subspace(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE
      )
      if (isTRUE(prune_bic) || isTRUE(prune_readout)) {
        prune_readout_with_refit(
          LBBNN = LBBNN, train_full = train_full, val_full = val_full,
          eval_debias_loss = eval_debias_loss, prior_sd = prior_sd_post, device = device
        )
      }
      if (isTRUE(prune_bic)) {
        prune_and_refit_mpm(
          LBBNN, train_full, val_full,
          debias_lr = debias_lr, device = device,
          prune_out = FALSE, eval_debias_loss = eval_debias_loss
        )
        if (isTRUE(LBBNN$is_symbolic) && debias_epochs > 0L) {
          opt_p <- torch::optim_adam(LBBNN$parameters, lr = max(debias_lr, 0.01))
          for (ep_p in seq_len(min(50L, as.integer(debias_epochs)))) {
            opt_p$zero_grad()
            ld_p <- eval_debias_loss()
            ld_p$backward()
            LBBNN$mask_frozen_grads()
            torch::nn_utils_clip_grad_norm_(LBBNN$parameters, max_norm = max_grad_norm)
            opt_p$step()
            LBBNN$enforce_constraints()
          }
          run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 4L, max_iter = 25L)
        }
      }
      absorb_exp_biases(LBBNN)
      consolidate_id_into_readout(LBBNN)
    }

    LBBNN$debiased_state <- list(
      layers = lapply(LBBNN$layers$children, function(l) {
        list(weight_mean = as.matrix(l$weight_mean$detach()$cpu()), bias_mean = as.numeric(l$bias_mean$detach()$cpu()))
      }),
      out_layer = list(
        weight_mean = as.matrix(LBBNN$out_layer$weight_mean$detach()$cpu()),
        bias_mean = as.numeric(LBBNN$out_layer$bias_mean$detach()$cpu())
      )
    )

    if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic) && LBBNN$problem_type == "regression") {
      snapped_records <- snap_rational_exponents(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        snap_tol = snap_tol, delta_bic_cutoff = delta_bic_cutoff,
        eval_debias_loss = eval_debias_loss, verbose = verbose
      )
    }

    if (LBBNN$problem_type == "regression") {
      consolidate_and_select_nig_subspace(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        prior_sd = prior_sd_post,
        prune_readout = isTRUE(prune_bic) || isTRUE(prune_readout)
      )
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = isTRUE(snap_rationals) && q_out == 1L && isTRUE(LBBNN$is_symbolic),
        snap_tol = snap_tol, device = device
      )
      if (isTRUE(snap_rationals) && isTRUE(LBBNN$is_symbolic)) {
        refine_joint_exp_trig_snapping(
          LBBNN = LBBNN, train_full = train_full, val_full = val_full,
          snap_tol = snap_tol, delta_bic_cutoff = delta_bic_cutoff,
          prior_sd_post = prior_sd_post,
          prune_readout = isTRUE(prune_bic) || isTRUE(prune_readout),
          eval_debias_loss = eval_debias_loss, device = device
        )
      }
    }
  }

  if (LBBNN$problem_type %in% c("regression", "binary classification") && !identical(post_uq_method, "none")) {
    post_train_conditional_posterior(
      LBBNN = LBBNN,
      train_dl = train_full,
      method = post_uq_method,
      prior_sd = prior_sd_post,
      device = device
    )
  }

  torch::with_no_grad({
    if (q_out == 1L) {
      LBBNN$y <- as.numeric(train_full$y$cpu())
      LBBNN$r <- as.numeric(LBBNN(train_full$x, MPM = TRUE)$squeeze(dim = 2L)$cpu())
    } else {
      LBBNN$y <- as.matrix(train_full$y$cpu())
      LBBNN$r <- as.matrix(LBBNN(train_full$x, MPM = TRUE)$cpu())
    }
  })
  LBBNN$set_debias_mode(FALSE, deterministic_mpm = TRUE)

  list(debias_loss = debias_losses, snapped_rationals = snapped_records)
}

#' @title Mode C1: Zero-Temperature Variational Readout Pruning on gamma^(L)
#' @keywords internal
variational_readout_prune <- function(LBBNN,
                                      train_full,
                                      sigma2_hat,
                                      prior_sd_post = 10.0,
                                      epochs = 150L,
                                      lr = 0.05,
                                      device = "cpu") {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  F_ten <- NULL
  torch::with_no_grad({
    F_ten <- extract_mpm_features(LBBNN, train_full$x)$detach()
  })
  y_ten <- train_full$y
  out_l <- LBBNN$out_layer
  init_mask <- out_l$alpha_active_path$detach()$clone()
  saved_sig_p <- out_l$weight_sigma_prior$detach()$clone()
  saved_b_sig_p <- out_l$bias_sigma_prior$detach()$clone()

  torch::with_no_grad({
    out_l$weight_sigma_prior$fill_(prior_sd_post)
    out_l$bias_sigma_prior$fill_(prior_sd_post)
    out_l$debias_mode <- FALSE
    out_l$deterministic_mpm <- FALSE
  })

  out_params <- list(out_l$weight_mean, out_l$weight_rho, out_l$bias_mean, out_l$bias_rho, out_l$lambda_l)
  opt_ro <- torch::optim_adam(out_params, lr = lr)
  inv_2s2 <- torch::torch_tensor(0.5 / pmax(sigma2_hat, 1e-8), dtype = torch::torch_float32(), device = device)

  out_l$train()
  for (ep in seq_len(epochs)) {
    opt_ro$zero_grad()
    # Zero-temperature LRT forward strictly over Stage-1 active readout mask init_mask
    alpha_cur <- torch::torch_sigmoid(out_l$lambda_l) * init_mask
    w_sig <- torch::torch_log1p(torch::torch_exp(out_l$weight_rho))
    b_sig <- torch::torch_log1p(torch::torch_exp(out_l$bias_rho))
    e_w <- out_l$weight_mean * alpha_cur
    v_w <- alpha_cur * (w_sig^2 + (1.0 - alpha_cur) * out_l$weight_mean^2)
    e_act <- torch::torch_matmul(F_ten, torch::torch_t(e_w)) + out_l$bias_mean
    v_act <- torch::torch_matmul(F_ten^2, torch::torch_t(v_w)) + b_sig^2
    pred <- e_act + torch::torch_sqrt(v_act + 1e-12) * torch::torch_randn_like(v_act)

    if (q_out == 1L) {
      pred <- pred$squeeze(dim = 2L)
      y_t <- if (length(dim(y_ten)) > 1L && dim(y_ten)[2] == 1L) y_ten$squeeze(dim = 2L) else y_ten
      nll <- torch::torch_sum((pred - y_t)^2) * inv_2s2[1]
    } else {
      nll <- torch::torch_sum(torch::torch_sum((pred - y_ten)^2, dim = 1L) * inv_2s2)
    }

    # KL solely over candidate MPM edges init_mask == 1
    alp <- torch::torch_clamp(alpha_cur, min = 1e-7, max = 1.0 - 1e-7)
    alp_p <- torch::torch_clamp(out_l$alpha_prior, min = 1e-7, max = 1.0 - 1e-7)
    kl_b <- alp * torch::torch_log(alp / alp_p) + (1.0 - alp) * torch::torch_log((1.0 - alp) / (1.0 - alp_p))
    kl_w <- alp * (torch::torch_log(out_l$weight_sigma_prior / w_sig) - 0.5 +
      (w_sig^2 + (out_l$weight_mean - out_l$weight_mean_prior)^2) / (2.0 * out_l$weight_sigma_prior^2))
    kl_ro <- torch::torch_sum((kl_b + kl_w) * init_mask) +
      torch::torch_sum(torch::torch_log(out_l$bias_sigma_prior / b_sig) - 0.5 +
        (b_sig^2 + (out_l$bias_mean - out_l$bias_mean_prior)^2) / (2.0 * out_l$bias_sigma_prior^2))

    loss_ro <- nll + kl_ro
    loss_ro$backward()
    torch::with_no_grad({
      out_l$lambda_l$grad$mul_(init_mask)
      out_l$weight_mean$grad$mul_(init_mask)
      out_l$weight_rho$grad$mul_(init_mask)
    })
    opt_ro$step()
  }

  torch::with_no_grad({
    probs_f <- torch::torch_sigmoid(out_l$lambda_l) * init_mask
    new_mask <- ((probs_f > 0.5) * 1.0)
    for (r_out in seq_len(q_out)) {
      if (as.numeric(torch::torch_sum(new_mask[r_out, ])$cpu()) == 0) {
        cand_cols <- which(as.numeric(init_mask[r_out, ]$cpu()) > 0.5)
        if (length(cand_cols) > 0L) {
          best_c <- cand_cols[which.max(as.numeric(probs_f[r_out, cand_cols]$cpu()))]
          new_mask[r_out, best_c]$fill_(1.0)
        }
      }
    }
    out_l$alpha_active_path$copy_(new_mask)
    out_l$weight_sigma_prior$copy_(saved_sig_p)
    out_l$bias_sigma_prior$copy_(saved_b_sig_p)
    out_l$debias_mode <- TRUE
    out_l$deterministic_mpm <- TRUE
  })
  LBBNN$propagate_active_paths()
  refit_output_ols(LBBNN, train_full)
  invisible(NULL)
}

#' @title Mode C2: Symbolic Path Consolidation & Exact Conjugate NIG Subspace Selection on Phi_MPM
#' @keywords internal
consolidate_and_select_nig_subspace <- function(LBBNN,
                                                train_full,
                                                val_full,
                                                prior_sd = 10.0,
                                                prune_readout = TRUE,
                                                collin_thresh = 0.9999) {
  consolidate_id_into_readout(LBBNN)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  n_hid <- length(LBBNN$layers$children)
  n_prev <- if (n_hid >= 1L) as.integer(LBBNN$layers$children[[n_hid]]$out_features) else as.integer(LBBNN$sizes[1])
  prior_prec <- 1.0 / (prior_sd^2)

  # Compute upstream active continuous parameter count per column of out_layer
  node_df <- rep(1.0, n_prev)
  if (n_hid >= 1L) {
    prev_df <- rep(0.0, as.integer(LBBNN$sizes[1]))
    for (l_idx in seq_len(n_hid)) {
      l <- LBBNN$layers$children[[l_idx]]
      d_o <- as.integer(l$out_features)
      act_m <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
      wm_m <- if (!is.null(l$weight_grad_mask)) as.matrix(l$weight_grad_mask$detach()$cpu()) > 0.5 else matrix(TRUE, nrow(act_m), ncol(act_m))
      bm_v <- if (!is.null(l$bias_grad_mask)) as.numeric(l$bias_grad_mask$detach()$cpu()) > 0.5 else rep(TRUE, d_o)
      curr_df <- numeric(d_o)
      in_df_vec <- if (l_idx == 1L || !isTRUE(LBBNN$input_skip)) prev_df else c(prev_df, rep(0.0, as.integer(LBBNN$sizes[1])))
      for (r in seq_len(d_o)) {
        a_cols <- which(act_m[r, ])
        if (length(a_cols) == 0L) {
          curr_df[r] <- 0.0
        } else {
          n_free_w <- sum(wm_m[r, a_cols]) + (if (bm_v[r] && !(l$act_vec[r] %in% c("clog", "logic_and", "logic_or"))) 0.5 else 0.0)
          curr_df[r] <- 0.5 * n_free_w + sum(in_df_vec[a_cols])
        }
      }
      prev_df <- curr_df
    }
    node_df <- prev_df
  }
  d_tot <- ncol(as.matrix(LBBNN$out_layer$alpha_active_path$cpu()))
  col_df <- rep(1.0, d_tot)
  if (n_hid >= 1L) {
    col_df[seq_len(n_prev)] <- 1.0 + node_df[seq_len(n_prev)]
  }

  torch::with_no_grad({
    F_tr <- as.matrix(extract_mpm_features(LBBNN, train_full$x)$cpu())
    F_va <- as.matrix(extract_mpm_features(LBBNN, val_full$x)$cpu())
    y_tr_all <- if (q_out == 1L) matrix(as.numeric(train_full$y$cpu()), ncol = 1L) else as.matrix(train_full$y$cpu())
    y_va_all <- if (q_out == 1L) matrix(as.numeric(val_full$y$cpu()), ncol = 1L) else as.matrix(val_full$y$cpu())
    n_tr <- nrow(F_tr)
    n_va <- nrow(F_va)

    if (is.null(LBBNN$out_layer$bias_active) || length(LBBNN$out_layer$bias_active) < q_out) {
      LBBNN$out_layer$bias_active <- rep(TRUE, q_out)
    }

    eval_nig_bic <- function(cols, use_int, y_tr, y_va, r_out = NULL) {
      if (length(cols) == 0L && !use_int) {
        return(Inf)
      }
      X_tr <- if (length(cols) > 0L) F_tr[, cols, drop = FALSE] else matrix(nrow = n_tr, ncol = 0L)
      X_va <- if (length(cols) > 0L) F_va[, cols, drop = FALSE] else matrix(nrow = n_va, ncol = 0L)
      if (use_int) {
        X_tr <- cbind(1.0, X_tr)
        X_va <- cbind(1.0, X_va)
      }
      XtX_ols <- crossprod(X_tr) + diag(1e-8, ncol(X_tr))
      beta_ols <- tryCatch(
        solve(XtX_ols, crossprod(X_tr, y_tr)),
        error = function(e) tryCatch(stats::lm.fit(X_tr, y_tr)$coefficients, error = function(e2) rep(0.0, ncol(X_tr)))
      )
      beta_ols[!is.finite(beta_ols)] <- 0.0
      s2_ols <- mean((y_tr - as.numeric(X_tr %*% beta_ols))^2)
      eff_prec <- max(1e-8, (if (is.finite(s2_ols)) s2_ols else 1.0) * prior_prec)
      XtX <- crossprod(X_tr) + diag(eff_prec, ncol(X_tr))
      beta <- tryCatch(solve(XtX, crossprod(X_tr, y_tr)), error = function(e) beta_ols)
      beta[!is.finite(beta)] <- 0.0
      mse_va <- max(mean((y_va - as.numeric(X_va %*% beta))^2), 1e-12)
      k_eff <- (if (use_int) 1.0 else 0.0) + sum(col_df[cols])
      log_prior_m <- if (!is.null(r_out)) {
        compute_active_log_prior(LBBNN, out_row = r_out, active_out_cols = cols)
      } else {
        0.0
      }
      n_va * log(mse_va) + k_eff * log(n_va) - 2.0 * log_prior_m
    }

    for (r_out in seq_len(q_out)) {
      act_cols <- which(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5)
      if (length(act_cols) == 0L) next
      y_tr <- y_tr_all[, r_out]
      y_va <- y_va_all[, r_out]

      # 1. Consolidate near-constant columns into intercept and deduplicate collinear active neurons in Phi_MPM
      sds <- apply(F_tr[, act_cols, drop = FALSE], 2L, stats::sd)
      act_cols <- act_cols[is.finite(sds) & sds > 1e-8]
      if (length(act_cols) > 1L) {
        # Prefer lower complexity / direct skip over duplicate higher-complexity wrappers
        ord_c <- order(col_df[act_cols], act_cols)
        act_sorted <- act_cols[ord_c]
        kept <- integer(0)
        for (c_i in act_sorted) {
          is_dup <- FALSE
          for (k_j in kept) {
            r_cor <- suppressWarnings(abs(stats::cor(F_tr[, c_i], F_tr[, k_j])))
            if (is.finite(r_cor) && r_cor > collin_thresh) {
              is_dup <- TRUE
              break
            }
          }
          if (!is_dup) kept <- c(kept, c_i)
        }
        act_cols <- sort(kept)
      }

      # 2. Exact conjugate NIG / Laplace marginal-likelihood backward subspace selection strictly within act_cols
      use_int <- isTRUE(LBBNN$out_layer$bias_active[r_out])
      if (isTRUE(prune_readout) && length(act_cols) > 0L) {
        repeat {
          curr_bic <- eval_nig_bic(act_cols, use_int, y_tr, y_va, r_out = r_out)
          best_bic <- curr_bic
          best_act <- NULL
          if (length(act_cols) > 1L || (length(act_cols) == 1L && isTRUE(use_int))) {
            for (c_try in act_cols) {
              b_try <- eval_nig_bic(setdiff(act_cols, c_try), use_int, y_tr, y_va, r_out = r_out)
              if (b_try < best_bic) {
                best_bic <- b_try
                best_act <- list(type = "col", val = c_try)
              }
            }
          }
          if (isTRUE(use_int) && length(act_cols) >= 1L) {
            b_int <- eval_nig_bic(act_cols, FALSE, y_tr, y_va, r_out = r_out)
            if (b_int < best_bic) {
              best_bic <- b_int
              best_act <- list(type = "int")
            }
          }
          if (is.null(best_act)) break
          if (best_act$type == "col") {
            act_cols <- setdiff(act_cols, best_act$val)
          } else {
            use_int <- FALSE
          }
        }
      }

      LBBNN$out_layer$alpha_active_path[r_out, ]$fill_(0.0)
      if (length(act_cols) > 0L) {
        for (ci in act_cols) {
          LBBNN$out_layer$alpha_active_path[r_out, ci]$fill_(1.0)
        }
      }
      LBBNN$out_layer$bias_active[r_out] <- use_int
    }
  })

  if (!is.null(LBBNN$propagate_active_paths)) {
    LBBNN$propagate_active_paths()
  }
  refit_output_ols(LBBNN, train_full)
  invisible(NULL)
}

#' @title Absorb Hidden-Layer Exponential Biases Into Downstream Weights
#' @keywords internal
absorb_exp_biases <- function(LBBNN) {
  if (!isTRUE(LBBNN$is_symbolic) || length(LBBNN$layers$children) == 0L) {
    return(invisible(NULL))
  }
  n_hid <- length(LBBNN$layers$children)

  torch::with_no_grad({
    for (l_idx in seq_len(n_hid)) {
      l_curr <- LBBNN$layers$children[[l_idx]]
      if (is.null(l_curr$act_vec)) next
      exp_rows <- which(l_curr$act_vec == "exp")
      if (length(exp_rows) == 0L) next
      act_curr <- as.matrix(l_curr$alpha_active_path$cpu())
      next_act <- if (l_idx < n_hid) {
        as.matrix(LBBNN$layers$children[[l_idx + 1L]]$alpha_active_path$cpu())
      } else {
        as.matrix(LBBNN$out_layer$alpha_active_path$cpu())
      }
      for (r_exp in exp_rows) {
        if (sum(act_curr[r_exp, ] > 0.5) == 0L || sum(next_act[, r_exp] > 0.5) == 0L) next
        b_val <- as.numeric(l_curr$bias_mean[r_exp]$cpu())
        if (is.finite(b_val) && abs(b_val) > 1e-7 && abs(b_val) <= 10.0) {
          if (l_idx < n_hid) {
            l_next <- LBBNN$layers$children[[l_idx + 1L]]
            l_next$weight_mean[, r_exp]$mul_(exp(b_val))
          } else {
            LBBNN$out_layer$weight_mean[, r_exp]$mul_(exp(b_val))
          }
          l_curr$bias_mean[r_exp]$fill_(0.0)
        }
      }
    }
  })
  invisible(NULL)
}

#' @title Algebraically Consolidate Redundant Final-Layer Identity Edges Into Readout Strictly Within MPM
#' @keywords internal
consolidate_id_into_readout <- function(LBBNN) {
  if (!isTRUE(LBBNN$is_symbolic) || length(LBBNN$layers$children) == 0L) {
    return(invisible(NULL))
  }
  n_hid <- length(LBBNN$layers$children)
  l_last <- LBBNN$layers$children[[n_hid]]
  if (is.null(l_last$act_vec)) {
    return(invisible(NULL))
  }
  id_rows <- which(l_last$act_vec %in% c("id", "linear"))
  if (length(id_rows) == 0L) {
    return(invisible(NULL))
  }

  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  n_last <- as.integer(l_last$out_features)
  p_raw <- as.integer(LBBNN$sizes[1])
  raw_col_offset <- if (n_hid == 1L) 0L else (as.integer(l_last$in_features) - p_raw)

  torch::with_no_grad({
    if (is.null(LBBNN$out_layer$bias_active) || length(LBBNN$out_layer$bias_active) < q_out) {
      LBBNN$out_layer$bias_active <- rep(TRUE, q_out)
    }

    for (r_id in id_rows) {
      out_act_col <- which(as.numeric(LBBNN$out_layer$alpha_active_path[, r_id]$cpu()) > 0.5)
      if (length(out_act_col) != 1L) next
      r_out <- out_act_col[1]
      w_out_id <- as.numeric(LBBNN$out_layer$weight_mean[r_out, r_id]$cpu())
      if (!is.finite(w_out_id)) next

      # 1. Absorb r_id bias into active readout bias and freeze r_id bias
      if (isTRUE(LBBNN$out_layer$bias_active[r_out])) {
        b_id <- as.numeric(l_last$bias_mean[r_id]$cpu())
        if (is.finite(b_id) && abs(b_id) > 1e-8) {
          LBBNN$out_layer$bias_mean[r_out]$add_(w_out_id * b_id)
          l_last$bias_mean[r_id]$fill_(0.0)
        }
        if (!is.null(l_last$bias_grad_mask)) {
          l_last$bias_grad_mask[r_id]$fill_(0.0)
        }
      }

      # 2. Consolidate shared active input_skip edges directly onto readout
      if (isTRUE(LBBNN$input_skip)) {
        for (j in seq_len(p_raw)) {
          c_in_skip <- raw_col_offset + j
          c_out_skip <- n_last + j
          if (as.numeric(l_last$alpha_active_path[r_id, c_in_skip]$cpu()) > 0.5 &&
            as.numeric(LBBNN$out_layer$alpha_active_path[r_out, c_out_skip]$cpu()) > 0.5) {
            w_id_j <- as.numeric(l_last$weight_mean[r_id, c_in_skip]$cpu())
            if (is.finite(w_id_j)) {
              LBBNN$out_layer$weight_mean[r_out, c_out_skip]$add_(w_out_id * w_id_j)
            }
            l_last$weight_mean[r_id, c_in_skip]$fill_(0.0)
            l_last$alpha_active_path[r_id, c_in_skip]$fill_(0.0)
          }
        }
      }

      # 3. Handle empty or single-input pass-through id neuron
      rem_cols <- which(as.numeric(l_last$alpha_active_path[r_id, ]$cpu()) > 0.5)
      if (length(rem_cols) == 0L) {
        LBBNN$out_layer$alpha_active_path[r_out, r_id]$fill_(0.0)
        LBBNN$out_layer$weight_mean[r_out, r_id]$fill_(0.0)
      } else if (length(rem_cols) == 1L) {
        c1 <- rem_cols[1]
        w1 <- as.numeric(l_last$weight_mean[r_id, c1]$cpu())
        if (is.finite(w1) && abs(w1) > 1e-7) {
          LBBNN$out_layer$weight_mean[r_out, r_id]$mul_(w1)
          l_last$weight_mean[r_id, c1]$fill_(1.0)
          if (!is.null(l_last$weight_grad_mask)) {
            l_last$weight_grad_mask[r_id, c1]$fill_(0.0)
          }
        }
      }
    }
  })

  if (!is.null(LBBNN$propagate_active_paths)) {
    LBBNN$propagate_active_paths()
  }
  invisible(NULL)
}

#' @title Snapshot and Restore Active MPM Means and Connectivity Masks
#' @keywords internal
snapshot_mpm_state <- function(LBBNN) {
  list(
    layers = lapply(LBBNN$layers$children, function(l) {
      list(
        weight_mean = l$weight_mean$detach()$clone(),
        bias_mean = l$bias_mean$detach()$clone(),
        alpha_active_path = l$alpha_active_path$detach()$clone(),
        weight_grad_mask = if (!is.null(l$weight_grad_mask)) l$weight_grad_mask$detach()$clone() else NULL,
        bias_grad_mask = if (!is.null(l$bias_grad_mask)) l$bias_grad_mask$detach()$clone() else NULL,
        bias_active = if (!is.null(l$bias_active)) l$bias_active else NULL,
        snapped_rationals = if (!is.null(l$snapped_rationals)) l$snapped_rationals else list()
      )
    }),
    out_weight_mean = LBBNN$out_layer$weight_mean$detach()$clone(),
    out_bias_mean = LBBNN$out_layer$bias_mean$detach()$clone(),
    out_alpha_active_path = LBBNN$out_layer$alpha_active_path$detach()$clone(),
    out_bias_active = if (!is.null(LBBNN$out_layer$bias_active)) LBBNN$out_layer$bias_active else NULL,
    out_snapped_rationals = if (!is.null(LBBNN$out_layer$snapped_rationals)) LBBNN$out_layer$snapped_rationals else list()
  )
}

#' @keywords internal
restore_mpm_state <- function(LBBNN, state) {
  torch::with_no_grad({
    for (i in seq_along(LBBNN$layers$children)) {
      l <- LBBNN$layers$children[[i]]
      s_i <- state$layers[[i]]
      l$weight_mean$copy_(s_i$weight_mean)
      l$bias_mean$copy_(s_i$bias_mean)
      l$alpha_active_path$copy_(s_i$alpha_active_path)
      if (!is.null(s_i$weight_grad_mask) && !is.null(l$weight_grad_mask)) {
        l$weight_grad_mask$copy_(s_i$weight_grad_mask)
      }
      if (!is.null(s_i$bias_grad_mask) && !is.null(l$bias_grad_mask)) {
        l$bias_grad_mask$copy_(s_i$bias_grad_mask)
      }
      if ("bias_active" %in% names(s_i)) {
        l$bias_active <- s_i$bias_active
      }
      if ("snapped_rationals" %in% names(s_i)) {
        l$snapped_rationals <- s_i$snapped_rationals
      }
    }
    LBBNN$out_layer$weight_mean$copy_(state$out_weight_mean)
    LBBNN$out_layer$bias_mean$copy_(state$out_bias_mean)
    LBBNN$out_layer$alpha_active_path$copy_(state$out_alpha_active_path)
    LBBNN$out_layer$bias_active <- state$out_bias_active
    if ("out_snapped_rationals" %in% names(state)) {
      LBBNN$out_layer$snapped_rationals <- state$out_snapped_rationals
    }
  })
  invisible(NULL)
}

#' @title Guarded Exact-Budget L-BFGS Polish Over Active Internal Weights
#' @keywords internal
run_lbfgs_total_steps <- function(LBBNN, eval_debias_loss, total_steps = 50L) {
  total_steps <- as.integer(total_steps)
  if (total_steps <= 0L) {
    return(invisible(NULL))
  }

  has_unlocked <- FALSE
  for (l in LBBNN$layers$children) {
    act_m <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
    wm <- if (!is.null(l$weight_grad_mask)) as.matrix(l$weight_grad_mask$detach()$cpu()) > 0.5 else act_m
    if (any(act_m & wm)) {
      has_unlocked <- TRUE
      break
    }
    if (!is.null(l$bias_grad_mask)) {
      bm <- as.numeric(l$bias_grad_mask$detach()$cpu()) > 0.5
      if (any(rowSums(act_m) > 0 & bm)) {
        has_unlocked <- TRUE
        break
      }
    }
  }
  if (!has_unlocked) {
    return(invisible(NULL))
  }

  best_loss <- tryCatch(as.numeric(eval_debias_loss()$item()), error = function(e) Inf)
  if (!is.finite(best_loss)) {
    return(invisible(NULL))
  }
  best_state <- snapshot_mpm_state(LBBNN)

  rem <- total_steps
  chunk <- 25L
  while (rem > 0L) {
    step_iter <- min(chunk, rem)
    opt_pol <- torch::optim_lbfgs(
      LBBNN$parameters,
      lr = 1.0, max_iter = as.integer(step_iter),
      line_search_fn = "strong_wolfe"
    )
    closure <- function() {
      opt_pol$zero_grad()
      loss_d <- eval_debias_loss()
      loss_d$backward()
      LBBNN$mask_frozen_grads()
      if (!is.null(LBBNN$out_layer$bias_active) && !is.null(LBBNN$out_layer$bias_mean$grad)) {
        ba <- LBBNN$out_layer$bias_active
        for (ro in seq_along(ba)) {
          if (!isTRUE(ba[ro])) LBBNN$out_layer$bias_mean$grad[ro]$fill_(0.0)
        }
      }
      loss_d
    }
    tryCatch(opt_pol$step(closure), error = function(e) NULL)
    LBBNN$enforce_constraints()
    if (!is.null(LBBNN$out_layer$bias_active)) {
      torch::with_no_grad({
        for (ro in seq_along(LBBNN$out_layer$bias_active)) {
          if (!isTRUE(LBBNN$out_layer$bias_active[ro])) LBBNN$out_layer$bias_mean[ro]$fill_(0.0)
        }
      })
    }
    loss_now <- tryCatch(as.numeric(eval_debias_loss()$item()), error = function(e) NA_real_)
    if (is.finite(loss_now) && loss_now <= best_loss + 1e-6) {
      best_loss <- loss_now
      best_state <- snapshot_mpm_state(LBBNN)
      rem <- rem - step_iter
    } else {
      restore_mpm_state(LBBNN, best_state)
      break
    }
  }
  invisible(NULL)
}

#' @title Propagate Dead Incoming/Outgoing Active Paths Bidirectionally
#' @keywords internal
prune_dead_paths_bidirectional <- function(LBBNN) {
  n_hid <- length(LBBNN$layers$children)
  if (n_hid == 0L) {
    return(invisible(NULL))
  }

  torch::with_no_grad({
    for (pass_i in 1:2) {
      # Forward sweep: zero neurons with 0 incoming edges and their outgoing columns
      for (l_idx in seq_len(n_hid)) {
        l_curr <- LBBNN$layers$children[[l_idx]]
        act_curr <- as.matrix(l_curr$alpha_active_path$detach()$cpu()) > 0.5
        dead_rows <- which(rowSums(act_curr) == 0L)
        if (length(dead_rows) > 0L) {
          l_next <- if (l_idx < n_hid) LBBNN$layers$children[[l_idx + 1L]] else LBBNN$out_layer
          for (r in dead_rows) {
            l_curr$bias_mean[r]$fill_(0.0)
            if (!is.null(l_curr$bias_active) && length(l_curr$bias_active) >= r) {
              l_curr$bias_active[r] <- FALSE
            }
            if (!is.null(l_curr$bias_grad_mask)) {
              l_curr$bias_grad_mask[r]$fill_(0.0)
            }
            l_next$alpha_active_path[, r]$fill_(0.0)
            l_next$weight_mean[, r]$fill_(0.0)
          }
        }
      }

      # Backward sweep: zero neurons with 0 outgoing edges and all their incoming edges/biases
      for (l_idx in rev(seq_len(n_hid))) {
        l_curr <- LBBNN$layers$children[[l_idx]]
        n_curr <- as.integer(l_curr$out_features)
        l_next <- if (l_idx < n_hid) LBBNN$layers$children[[l_idx + 1L]] else LBBNN$out_layer
        next_act <- as.matrix(l_next$alpha_active_path$detach()$cpu())[, seq_len(n_curr), drop = FALSE] > 0.5
        dead_rows <- which(colSums(next_act) == 0L)
        if (length(dead_rows) > 0L) {
          for (r in dead_rows) {
            l_curr$alpha_active_path[r, ]$fill_(0.0)
            l_curr$weight_mean[r, ]$fill_(0.0)
            l_curr$bias_mean[r]$fill_(0.0)
            if (!is.null(l_curr$bias_active) && length(l_curr$bias_active) >= r) {
              l_curr$bias_active[r] <- FALSE
            }
            if (!is.null(l_curr$bias_grad_mask)) {
              l_curr$bias_grad_mask[r]$fill_(0.0)
            }
          }
        }
      }
    }
  })
  invisible(NULL)
}

#' @title Count Effective Continuous Parameters Under Unified Option A Scoring
#' @keywords internal
count_unified_k_eff <- function(LBBNN) {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  out_act <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  bias_act <- if (!is.null(LBBNN$out_layer$bias_active)) {
    as.logical(LBBNN$out_layer$bias_active)
  } else {
    rep(TRUE, q_out)
  }
  k_tot <- as.numeric(sum(out_act) + sum(bias_act))
  out_snapped <- names(LBBNN$out_layer$snapped_rationals)
  if (!is.null(out_snapped) && length(out_snapped) > 0L) {
    out_edge_snapped <- sum(!grepl("^bias_", out_snapped))
    k_tot <- k_tot - 1.0 * out_edge_snapped
  }

  for (l in LBBNN$layers$children) {
    act_m <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
    if (!any(act_m)) next
    act_vec <- if (!is.null(l$act_vec)) l$act_vec else rep("cont", nrow(act_m))
    lam_m <- if (!is.null(l$lambda_grad_mask)) {
      as.matrix(l$lambda_grad_mask$detach()$cpu()) > 0.5
    } else {
      matrix(TRUE, nrow = nrow(act_m), ncol = ncol(act_m))
    }
    b_act <- if (!is.null(l$bias_active)) {
      as.logical(l$bias_active)
    } else if (!is.null(l$bias_grad_mask)) {
      as.numeric(l$bias_grad_mask$detach()$cpu()) > 0.5
    } else {
      rep(TRUE, nrow(act_m))
    }
    snapped_keys <- if (!is.null(l$snapped_rationals)) names(l$snapped_rationals) else character(0)

    for (r in seq_len(nrow(act_m))) {
      cols_r <- which(act_m[r, ] & lam_m[r, ])
      if (length(cols_r) == 0L && !any(act_m[r, ])) next
      op_r <- act_vec[r]
      if (op_r == "clog") next
      if (op_r %in% c("logic_and", "logic_or")) {
        k_tot <- k_tot + 0.5 * length(cols_r)
      } else {
        for (c_i in cols_r) {
          key <- paste0(r, "_", c_i)
          if (!(key %in% snapped_keys)) {
            k_tot <- k_tot + 1.0
          }
        }
        if (isTRUE(b_act[r])) {
          b_key <- paste0("bias_", r)
          if (!(b_key %in% snapped_keys)) {
            k_tot <- k_tot + 1.0
          }
        }
      }
    }
  }
  max(1.0, k_tot)
}

#' @title Exact Weakly Regularized Readout Update and Unified Laplace Score S(M)
#' @keywords internal
refit_readout_ridge_and_score <- function(LBBNN, train_full, prior_sd_post = 5.0, F_cached = NULL) {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  n <- as.numeric(train_full$n)
  out_act <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
  for (r_out in seq_len(q_out)) {
    if (!any(out_act[r_out, ])) {
      return(list(valid = FALSE, score = -Inf, bic = Inf))
    }
  }

  F_all <- if (!is.null(F_cached)) {
    F_cached
  } else {
    torch::with_no_grad({
      as.matrix(extract_mpm_features(LBBNN, train_full$x)$detach()$cpu())
    })
  }
  if (any(!is.finite(F_all))) {
    return(list(valid = FALSE, score = -Inf, bic = Inf))
  }

  y_raw <- if (q_out == 1L) {
    matrix(as.numeric(train_full$y$cpu()), ncol = 1L)
  } else {
    as.matrix(train_full$y$cpu())
  }
  bias_act <- if (!is.null(LBBNN$out_layer$bias_active) && length(LBBNN$out_layer$bias_active) >= q_out) {
    as.logical(LBBNN$out_layer$bias_active)
  } else {
    rep(TRUE, q_out)
  }
  prior_prec <- 1.0 / (prior_sd_post^2)
  if (identical(LBBNN$problem_type, "binary classification")) {
    cols <- which(out_act[1L, ])
    use_int <- isTRUE(bias_act[1L])
    y_r <- as.numeric(y_raw[, 1L])
    X_tr <- if (length(cols) > 0L) F_all[, cols, drop = FALSE] else matrix(nrow = nrow(F_all), ncol = 0L)
    if (use_int) X_tr <- cbind(1.0, X_tr)
    d_act <- ncol(X_tr)
    if (d_act == 0L) {
      return(list(valid = FALSE, score = -Inf, bic = Inf))
    }

    beta_cur <- numeric(d_act)
    torch::with_no_grad({
      off <- 0L
      if (use_int) {
        beta_cur[1L] <- as.numeric(LBBNN$out_layer$bias_mean[1L]$detach()$cpu())
        off <- 1L
      }
      if (length(cols) > 0L) {
        w_row <- as.numeric(LBBNN$out_layer$weight_mean[1L, ]$detach()$cpu())
        beta_cur[(off + 1L):d_act] <- w_row[cols]
      }
    })
    beta_cur[!is.finite(beta_cur)] <- 0.0
    beta_cur <- pmin(pmax(beta_cur, -20.0), 20.0)

    calc_obj <- function(b_vec) {
      eta_v <- pmin(pmax(as.numeric(X_tr %*% b_vec), -25.0), 25.0)
      p_v <- 1.0 / (1.0 + exp(-eta_v))
      bce_v <- -sum(y_r * log(pmax(p_v, 1e-12)) + (1.0 - y_r) * log(pmax(1.0 - p_v, 1e-12)))
      list(obj = bce_v + 0.5 * prior_prec * sum(b_vec^2), bce = bce_v, p = p_v)
    }

    cur_ev <- calc_obj(beta_cur)
    if (!is.finite(cur_ev$obj)) {
      beta_cur <- numeric(d_act)
      cur_ev <- calc_obj(beta_cur)
    }
    for (it in seq_len(12L)) {
      w_v <- pmax(cur_ev$p * (1.0 - cur_ev$p), 1e-6)
      grad_v <- as.numeric(crossprod(X_tr, cur_ev$p - y_r)) + prior_prec * beta_cur
      H_mat <- crossprod(X_tr, X_tr * w_v) + diag(prior_prec + 1e-7, d_act)
      step_v <- tryCatch(
        as.numeric(solve(H_mat, grad_v)),
        error = function(e) {
          tryCatch(
            as.numeric(solve(H_mat + diag(1e-4, d_act), grad_v)),
            error = function(e2) rep(0.0, d_act)
          )
        }
      )
      if (any(!is.finite(step_v)) || max(abs(step_v)) < 1e-6) break
      alpha_ls <- 1.0
      accepted <- FALSE
      for (ls_i in seq_len(8L)) {
        cand_b <- beta_cur - alpha_ls * step_v
        cand_ev <- calc_obj(cand_b)
        if (is.finite(cand_ev$obj) && cand_ev$obj <= cur_ev$obj + 1e-9) {
          beta_cur <- cand_b
          cur_ev <- cand_ev
          accepted <- TRUE
          break
        }
        alpha_ls <- 0.5 * alpha_ls
      }
      if (!accepted) break
    }
    if (!is.finite(cur_ev$bce) || any(!is.finite(beta_cur))) {
      return(list(valid = FALSE, score = -Inf, bic = Inf))
    }

    torch::with_no_grad({
      LBBNN$out_layer$weight_mean[1L, ]$fill_(0.0)
      if (use_int) {
        LBBNN$out_layer$bias_mean[1L]$fill_(as.numeric(beta_cur[1L]))
        off <- 1L
      } else {
        LBBNN$out_layer$bias_mean[1L]$fill_(0.0)
        off <- 0L
      }
      for (idx_k in seq_along(cols)) {
        LBBNN$out_layer$weight_mean[1L, cols[idx_k]]$fill_(as.numeric(beta_cur[idx_k + off]))
      }
    })

    k_eff <- count_unified_k_eff(LBBNN)
    log_prior <- compute_active_log_prior(LBBNN)
    bic_raw <- 2.0 * cur_ev$bce + k_eff * log(n)
    score <- -0.5 * bic_raw + log_prior
    if (!is.finite(score)) {
      return(list(valid = FALSE, score = -Inf, bic = Inf))
    }
    return(list(valid = TRUE, score = score, bic = -2.0 * score, k_eff = k_eff, log_prior = log_prior, bce_sum = cur_ev$bce))
  }

  mse_vec <- numeric(q_out)

  torch::with_no_grad({
    for (r_out in seq_len(q_out)) {
      cols <- which(out_act[r_out, ])
      use_int <- isTRUE(bias_act[r_out])
      y_r <- y_raw[, r_out]
      X_tr <- if (length(cols) > 0L) F_all[, cols, drop = FALSE] else matrix(nrow = nrow(F_all), ncol = 0L)
      if (use_int) X_tr <- cbind(1.0, X_tr)

      XtX_ols <- crossprod(X_tr) + diag(1e-8, ncol(X_tr))
      beta_ols <- tryCatch(
        solve(XtX_ols, crossprod(X_tr, y_r)),
        error = function(e) tryCatch(stats::lm.fit(X_tr, y_r)$coefficients, error = function(e2) rep(0.0, ncol(X_tr)))
      )
      beta_ols[!is.finite(beta_ols)] <- 0.0
      s2_ols <- mean((y_r - as.numeric(X_tr %*% beta_ols))^2)
      eff_prec <- max(1e-8, (if (is.finite(s2_ols)) s2_ols else 1.0) * prior_prec)

      XtX <- crossprod(X_tr) + diag(eff_prec, ncol(X_tr))
      Xty <- crossprod(X_tr, y_r)
      beta_hat <- tryCatch(
        solve(XtX, Xty),
        error = function(e) tryCatch(stats::lm.fit(X_tr, y_r)$coefficients, error = function(e2) beta_ols)
      )
      beta_hat[!is.finite(beta_hat)] <- 0.0
      pred_r <- as.numeric(X_tr %*% beta_hat)
      mse_r <- mean((y_r - pred_r)^2)
      if (!is.finite(mse_r)) {
        return(list(valid = FALSE, score = -Inf, bic = Inf))
      }
      mse_vec[r_out] <- max(mse_r, 1e-12)

      LBBNN$out_layer$weight_mean[r_out, ]$fill_(0.0)
      if (use_int) {
        LBBNN$out_layer$bias_mean[r_out]$fill_(as.numeric(beta_hat[1]))
        off <- 1L
      } else {
        LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
        off <- 0L
      }
      for (idx_k in seq_along(cols)) {
        LBBNN$out_layer$weight_mean[r_out, cols[idx_k]]$fill_(as.numeric(beta_hat[idx_k + off]))
      }
    }
  })

  k_eff <- count_unified_k_eff(LBBNN)
  log_prior <- compute_active_log_prior(LBBNN)
  bic_raw <- sum(n * log(mse_vec)) + k_eff * log(n)
  score <- -0.5 * bic_raw + log_prior
  if (!is.finite(score)) {
    return(list(valid = FALSE, score = -Inf, bic = Inf))
  }
  list(valid = TRUE, score = score, bic = -2.0 * score, k_eff = k_eff, log_prior = log_prior, mse_vec = mse_vec)
}

#' @title Uniform Top-Down Greedy Laplace Pruning Pass (Zero Heuristics)
#' @keywords internal
prune_top_down_laplace <- function(LBBNN,
                                   train_full,
                                   prior_sd_post,
                                   eval_debias_loss,
                                   lbfgs_steps = 50L,
                                   top_k_refit = 6L) {
  n_hid <- length(LBBNN$layers$children)

  apply_cand <- function(layer_level, cand) {
    torch::with_no_grad({
      if (layer_level == (n_hid + 1L)) {
        LBBNN$out_layer$alpha_active_path[cand$row, cand$col]$fill_(0.0)
        LBBNN$out_layer$weight_mean[cand$row, cand$col]$fill_(0.0)
      } else {
        l_c <- LBBNN$layers$children[[layer_level]]
        if (cand$type == "edge") {
          l_c$alpha_active_path[cand$row, cand$col]$fill_(0.0)
          l_c$weight_mean[cand$row, cand$col]$fill_(0.0)
        } else {
          if (!is.null(l_c$bias_active)) l_c$bias_active[cand$row] <- FALSE
          if (!is.null(l_c$bias_grad_mask)) l_c$bias_grad_mask[cand$row]$fill_(0.0)
          l_c$bias_mean[cand$row]$fill_(0.0)
        }
      }
    })
  }

  eval_cand <- function(base_state, layer_level, cand, F_cached = NULL, refit_internal = FALSE) {
    restore_mpm_state(LBBNN, base_state)
    apply_cand(layer_level, cand)
    prune_dead_paths_bidirectional(LBBNN)
    res <- refit_readout_ridge_and_score(
      LBBNN, train_full,
      prior_sd_post = prior_sd_post,
      F_cached = if (!isTRUE(refit_internal)) F_cached else NULL
    )
    if (!isTRUE(res$valid)) {
      return(res)
    }
    if (isTRUE(refit_internal)) {
      run_lbfgs_total_steps(LBBNN, eval_debias_loss, total_steps = lbfgs_steps)
      res <- refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
    }
    res
  }

  need_polish_sync <- FALSE
  for (layer_level in seq.int(n_hid + 1L, 1L, by = -1L)) {
    if (layer_level <= n_hid && isTRUE(need_polish_sync)) {
      run_lbfgs_total_steps(LBBNN, eval_debias_loss, total_steps = 25L)
      refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      need_polish_sync <- FALSE
    }

    repeat {
      base_state <- snapshot_mpm_state(LBBNN)
      curr_res <- refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      if (!isTRUE(curr_res$valid)) break
      curr_score <- curr_res$score

      cands <- list()
      F_cached <- NULL
      if (layer_level == (n_hid + 1L)) {
        out_act <- as.matrix(LBBNN$out_layer$alpha_active_path$detach()$cpu()) > 0.5
        for (r_out in seq_len(nrow(out_act))) {
          cols <- which(out_act[r_out, ])
          if (length(cols) <= 1L) next
          for (c_in in cols) {
            cands[[length(cands) + 1L]] <- list(type = "edge", row = r_out, col = c_in)
          }
        }
        if (length(cands) > 0L) {
          F_cached <- torch::with_no_grad({
            as.matrix(extract_mpm_features(LBBNN, train_full$x)$detach()$cpu())
          })
        }
      } else {
        l_curr <- LBBNN$layers$children[[layer_level]]
        act_l <- as.matrix(l_curr$alpha_active_path$detach()$cpu()) > 0.5
        lam_l <- if (!is.null(l_curr$lambda_grad_mask)) {
          as.matrix(l_curr$lambda_grad_mask$detach()$cpu()) > 0.5
        } else {
          matrix(TRUE, nrow = nrow(act_l), ncol = ncol(act_l))
        }
        b_act <- if (!is.null(l_curr$bias_active)) {
          as.logical(l_curr$bias_active)
        } else if (!is.null(l_curr$bias_grad_mask)) {
          as.numeric(l_curr$bias_grad_mask$detach()$cpu()) > 0.5
        } else {
          rep(TRUE, nrow(act_l))
        }
        for (r in seq_len(nrow(act_l))) {
          cols <- which(act_l[r, ] & lam_l[r, ])
          for (c_in in cols) {
            cands[[length(cands) + 1L]] <- list(type = "edge", row = r, col = c_in)
          }
          if (any(act_l[r, ]) && isTRUE(b_act[r])) {
            cands[[length(cands) + 1L]] <- list(type = "bias", row = r, col = 0L)
          }
        }
      }

      if (length(cands) == 0L) {
        restore_mpm_state(LBBNN, base_state)
        break
      }

      # 1. Fast linear-screening pass (refit_internal = FALSE)
      lin_scores <- rep(-Inf, length(cands))
      for (k in seq_along(cands)) {
        rk <- eval_cand(base_state, layer_level, cands[[k]], F_cached = F_cached, refit_internal = FALSE)
        if (isTRUE(rk$valid)) lin_scores[k] <- rk$score
      }

      best_lin <- suppressWarnings(max(lin_scores))
      if (is.finite(best_lin) && best_lin > curr_score + 1e-6) {
        k_best <- which.max(lin_scores)
        eval_cand(base_state, layer_level, cands[[k_best]], F_cached = F_cached, refit_internal = FALSE)
        need_polish_sync <- TRUE
        next
      }

      # 2. Co-adaptation ridge pass (refit_internal = TRUE)
      valid_idx <- which(is.finite(lin_scores))
      if (length(valid_idx) == 0L) {
        restore_mpm_state(LBBNN, base_state)
        break
      }
      ord <- valid_idx[order(lin_scores[valid_idx], decreasing = TRUE)]
      n_try <- if (length(ord) <= 8L) length(ord) else min(as.integer(top_k_refit), length(ord))
      try_idx <- ord[seq_len(n_try)]

      best_ref_score <- curr_score
      best_ref_state <- NULL
      for (idx_c in try_idx) {
        rr <- eval_cand(base_state, layer_level, cands[[idx_c]], F_cached = NULL, refit_internal = TRUE)
        if (isTRUE(rr$valid) && rr$score > best_ref_score + 1e-6) {
          best_ref_score <- rr$score
          best_ref_state <- snapshot_mpm_state(LBBNN)
        }
      }

      if (!is.null(best_ref_state)) {
        restore_mpm_state(LBBNN, best_ref_state)
        need_polish_sync <- FALSE
        next
      }

      restore_mpm_state(LBBNN, base_state)
      break
    }
  }
  invisible(NULL)
}

#' @title Initialize Explicit Mask of Locked Symbolic Constants Across All Hidden Layers
#' @keywords internal
init_locked_mask <- function(LBBNN) {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  layers_lm <- lapply(seq_along(LBBNN$layers$children), function(l_idx) {
    l <- LBBNN$layers$children[[l_idx]]
    nr <- as.integer(l$out_features)
    nc <- as.integer(l$in_features)
    wl <- matrix(FALSE, nrow = nr, ncol = nc)
    wv <- as.matrix(l$weight_mean$detach()$cpu())
    bl <- rep(FALSE, nr)
    bv <- as.numeric(l$bias_mean$detach()$cpu())
    if (!is.null(l$bias_active)) {
      dead_b <- !as.logical(l$bias_active)
      bl[dead_b] <- TRUE
      bv[dead_b] <- 0.0
    } else if (!is.null(l$bias_grad_mask)) {
      dead_b <- as.numeric(l$bias_grad_mask$detach()$cpu()) <= 0.5
      bl[dead_b] <- TRUE
      bv[dead_b] <- 0.0
    }
    if (!is.null(l$snapped_rationals) && length(l$snapped_rationals) > 0L) {
      for (nm in names(l$snapped_rationals)) {
        ent <- l$snapped_rationals[[nm]]
        if (grepl("^bias_", nm)) {
          bl[ent$row] <- TRUE
          bv[ent$row] <- ent$q_val
        } else {
          wl[ent$row, ent$col] <- TRUE
          wv[ent$row, ent$col] <- ent$q_val
        }
      }
    }
    list(weight_locked = wl, weight_val = wv, bias_locked = bl, bias_val = bv)
  })
  out_bl <- if (!is.null(LBBNN$out_layer$bias_active)) !as.logical(LBBNN$out_layer$bias_active) else rep(FALSE, q_out)
  list(layers = layers_lm, out_bias_locked = out_bl)
}

#' @title Clamp All Locked Constants and Freeze Their Gradient Masks
#' @keywords internal
enforce_locked_mask <- function(LBBNN, locked_mask) {
  torch::with_no_grad({
    for (l_idx in seq_along(LBBNN$layers$children)) {
      l <- LBBNN$layers$children[[l_idx]]
      lm_l <- locked_mask$layers[[l_idx]]
      rc_mat <- which(lm_l$weight_locked, arr.ind = TRUE)
      if (nrow(rc_mat) > 0L) {
        for (i_rc in seq_len(nrow(rc_mat))) {
          r <- rc_mat[i_rc, 1L]
          c_in <- rc_mat[i_rc, 2L]
          l$weight_mean[r, c_in]$fill_(lm_l$weight_val[r, c_in])
          if (!is.null(l$weight_grad_mask)) l$weight_grad_mask[r, c_in]$fill_(0.0)
        }
      }
      b_idx <- which(lm_l$bias_locked)
      if (length(b_idx) > 0L) {
        for (r in b_idx) {
          l$bias_mean[r]$fill_(lm_l$bias_val[r])
          if (!is.null(l$bias_grad_mask)) l$bias_grad_mask[r]$fill_(0.0)
        }
      }
    }
    if (length(locked_mask$out_bias_locked) > 0L) {
      for (ro in which(locked_mask$out_bias_locked)) {
        if (!is.null(LBBNN$out_layer$bias_active)) LBBNN$out_layer$bias_active[ro] <- FALSE
        LBBNN$out_layer$bias_mean[ro]$fill_(0.0)
      }
    }
  })
  LBBNN$enforce_constraints()
  invisible(NULL)
}

#' @title Guarded Conditional MAP Polish Over Active Unlocked Parameters
#' @keywords internal
polish_unlocked_weights <- function(LBBNN, locked_mask, train_x, train_y, prior_sd_post, lbfgs_steps = 20L) {
  train_full_loc <- list(x = train_x, y = train_y, n = as.integer(dim(train_x)[1]))
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  n_tr_num <- as.numeric(train_full_loc$n)
  dev <- LBBNN$device

  enforce_locked_mask(LBBNN, locked_mask)
  pre_res <- refit_readout_ridge_and_score(LBBNN, train_full_loc, prior_sd_post = prior_sd_post)
  if (!isTRUE(pre_res$valid) || lbfgs_steps <= 0L) {
    return(pre_res)
  }

  has_unlocked <- FALSE
  for (l_idx in seq_along(LBBNN$layers$children)) {
    l <- LBBNN$layers$children[[l_idx]]
    act_m <- as.matrix(l$alpha_active_path$detach()$cpu()) > 0.5
    lam_m <- if (!is.null(l$lambda_grad_mask)) as.matrix(l$lambda_grad_mask$detach()$cpu()) > 0.5 else act_m
    wl <- locked_mask$layers[[l_idx]]$weight_locked
    if (any(act_m & lam_m & !wl)) {
      has_unlocked <- TRUE
      break
    }
    b_act <- if (!is.null(l$bias_active)) as.logical(l$bias_active) else rep(TRUE, nrow(act_m))
    bl <- locked_mask$layers[[l_idx]]$bias_locked
    if (any((rowSums(act_m) > 0) & b_act & !bl)) {
      has_unlocked <- TRUE
      break
    }
  }
  if (!has_unlocked) {
    return(pre_res)
  }

  eval_unlocked_loss <- function() {
    out <- LBBNN(train_x, MPM = TRUE)
    if (identical(LBBNN$problem_type, "binary classification")) {
      out_1d <- if (length(dim(out)) > 1L) out$squeeze(dim = 2L) else out
      y_t <- if (length(dim(train_y)) > 1L && dim(train_y)[2] == 1L) train_y$squeeze(dim = 2L) else train_y
      p_hat <- torch::torch_clamp(out_1d, min = 1e-6, max = 1.0 - 1e-6)
      loss_fit <- torch::nnf_binary_cross_entropy(p_hat, y_t, reduction = "mean")
    } else if (q_out == 1L) {
      out_s <- out$squeeze(dim = 2L)
      y_t <- if (length(dim(train_y)) > 1L && dim(train_y)[2] == 1L) train_y$squeeze(dim = 2L) else train_y
      loss_fit <- 0.5 * torch::torch_log(torch::torch_mean((out_s - y_t)^2) + 1e-12)
    } else {
      mse_v <- torch::torch_mean((out - train_y)^2, dim = 1L)
      loss_fit <- 0.5 * torch::torch_sum(torch::torch_log(mse_v + 1e-12))
    }
    l2_pen <- torch::torch_tensor(0.0, device = dev)
    for (li in seq_along(LBBNN$layers$children)) {
      l <- LBBNN$layers$children[[li]]
      w_m <- l$alpha_active_path * (if (!is.null(l$weight_grad_mask)) l$weight_grad_mask else 1.0)
      l2_pen <- l2_pen + torch::torch_sum((l$weight_mean * w_m)^2)
      if (!is.null(l$bias_grad_mask)) {
        b_m <- (torch::torch_sum(l$alpha_active_path, dim = 2L) > 0)$to(dtype = torch::torch_float32()) * l$bias_grad_mask
        l2_pen <- l2_pen + torch::torch_sum((l$bias_mean * b_m)^2)
      }
    }
    l2_pen <- l2_pen + torch::torch_sum((LBBNN$out_layer$weight_mean * LBBNN$out_layer$alpha_active_path)^2)
    b_out_act <- if (!is.null(LBBNN$out_layer$bias_active)) {
      torch::torch_tensor(as.numeric(LBBNN$out_layer$bias_active), dtype = torch::torch_float32(), device = dev)
    } else {
      torch::torch_ones(q_out, device = dev)
    }
    l2_pen <- l2_pen + torch::torch_sum((LBBNN$out_layer$bias_mean * b_out_act)^2)
    loss_fit + (0.5 / (n_tr_num * (prior_sd_post^2))) * l2_pen
  }

  pre_state <- snapshot_mpm_state(LBBNN)
  pre_loss <- tryCatch(as.numeric(eval_unlocked_loss()$item()), error = function(e) Inf)
  if (!is.finite(pre_loss)) {
    return(pre_res)
  }

  opt_pol <- torch::optim_lbfgs(
    LBBNN$parameters,
    lr = 1.0,
    max_iter = as.integer(lbfgs_steps),
    line_search_fn = "strong_wolfe"
  )
  closure <- function() {
    opt_pol$zero_grad()
    ld <- eval_unlocked_loss()
    ld$backward()
    LBBNN$mask_frozen_grads()
    torch::with_no_grad({
      for (li in seq_along(LBBNN$layers$children)) {
        l <- LBBNN$layers$children[[li]]
        lm_l <- locked_mask$layers[[li]]
        if (!is.null(l$weight_mean$grad)) {
          rc_m <- which(lm_l$weight_locked, arr.ind = TRUE)
          if (nrow(rc_m) > 0L) {
            for (ii in seq_len(nrow(rc_m))) {
              l$weight_mean$grad[rc_m[ii, 1L], rc_m[ii, 2L]]$fill_(0.0)
            }
          }
        }
        if (!is.null(l$bias_mean$grad)) {
          bi <- which(lm_l$bias_locked)
          if (length(bi) > 0L) {
            for (r in bi) l$bias_mean$grad[r]$fill_(0.0)
          }
        }
      }
      if (!is.null(LBBNN$out_layer$bias_mean$grad)) {
        for (ro in which(locked_mask$out_bias_locked)) {
          LBBNN$out_layer$bias_mean$grad[ro]$fill_(0.0)
        }
      }
    })
    ld
  }
  tryCatch(opt_pol$step(closure), error = function(e) NULL)
  enforce_locked_mask(LBBNN, locked_mask)
  post_res <- refit_readout_ridge_and_score(LBBNN, train_full_loc, prior_sd_post = prior_sd_post)
  post_loss <- tryCatch(as.numeric(eval_unlocked_loss()$item()), error = function(e) Inf)

  if (!isTRUE(post_res$valid) || !is.finite(post_res$score) || !is.finite(post_loss) ||
    post_res$score < pre_res$score - 1e-8) {
    restore_mpm_state(LBBNN, pre_state)
    enforce_locked_mask(LBBNN, locked_mask)
    return(pre_res)
  }
  post_res
}

#' @title Uniform Bottom-Up Farey Formatting Under Option A Conditional MAP Scoring (allow_zero_snap = FALSE)
#' @keywords internal
snap_bottom_up_laplace <- function(LBBNN,
                                   train_full,
                                   prior_sd_post,
                                   eval_debias_loss = NULL,
                                   snap_tol = 0.08,
                                   delta_bic_cutoff = 0.0,
                                   polish_steps = 40L,
                                   max_inner_passes = 4L,
                                   verbose = FALSE) {
  cands <- get_rational_candidates(q_max = 6L, max_abs = 3.0, pi_mult = FALSE)
  cands_nz <- cands[cands$val != 0.0, , drop = FALSE]
  phase_int <- get_rational_candidates(q_max = 2L, max_abs = 2.0, pi_mult = FALSE)
  phase_pi <- get_rational_candidates(q_max = 4L, max_abs = 2.0, pi_mult = TRUE)
  phase_cands <- rbind(phase_int[phase_int$val != 0.0, , drop = FALSE], phase_pi[phase_pi$val != 0.0, , drop = FALSE])
  phase_cands <- phase_cands[!duplicated(round(phase_cands$val, 10)), , drop = FALSE]
  shift_cands <- get_rational_candidates(q_max = 4L, max_abs = 2.0, pi_mult = FALSE)

  records <- list()
  n_hid <- length(LBBNN$layers$children)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  locked_mask <- init_locked_mask(LBBNN)

  for (l_idx in seq_len(n_hid)) {
    l_curr <- LBBNN$layers$children[[l_idx]]
    for (pass_i in seq_len(as.integer(max_inner_passes))) {
      enforce_locked_mask(LBBNN, locked_mask)
      h1_res <- refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      if (!isTRUE(h1_res$valid)) break
      h1_state <- snapshot_mpm_state(LBBNN)
      act_curr <- as.matrix(l_curr$alpha_active_path$detach()$cpu()) > 0.5
      w_curr <- as.matrix(l_curr$weight_mean$detach()$cpu())
      b_curr <- as.numeric(l_curr$bias_mean$detach()$cpu())
      b_act <- if (!is.null(l_curr$bias_active)) as.logical(l_curr$bias_active) else rep(TRUE, nrow(act_curr))
      lm_l <- locked_mask$layers[[l_idx]]

      elig <- list()
      # 1. clog/log -> exp non-zero rational exponents (l_idx >= 2)
      if (l_idx >= 2L) {
        l_prev <- LBBNN$layers$children[[l_idx - 1L]]
        for (r_exp in which(l_curr$act_vec == "exp")) {
          u_cols <- which(act_curr[r_exp, ] & !lm_l$weight_locked[r_exp, ])
          u_cols <- u_cols[u_cols <= l_prev$out_features & (l_prev$act_vec[u_cols] %in% c("clog", "log"))]
          if (length(u_cols) >= 2L && length(u_cols) <= 4L) {
            q_near <- numeric(length(u_cols))
            q_lbl_near <- character(length(u_cols))
            all_within <- TRUE
            for (j in seq_along(u_cols)) {
              c_in <- u_cols[j]
              diffs_j <- abs(cands_nz$val - w_curr[r_exp, c_in])
              bp_j <- which.min(diffs_j)
              if (length(bp_j) == 1L && diffs_j[bp_j] < snap_tol) {
                q_near[j] <- cands_nz$val[bp_j]
                q_lbl_near[j] <- cands_nz$label[bp_j]
              } else {
                all_within <- FALSE
                break
              }
            }
            if (isTRUE(all_within)) {
              elig[[length(elig) + 1L]] <- list(
                kind = "neuron_weights", row = r_exp, cols = u_cols,
                w_origs = w_curr[r_exp, u_cols], q_vals = q_near, q_labels = q_lbl_near
              )
            }
          }
          for (c_in in u_cols) {
            w_val <- w_curr[r_exp, c_in]
            diffs <- abs(cands_nz$val - w_val)
            ord <- order(diffs)
            keep <- ord[diffs[ord] < snap_tol]
            if (length(keep) > 0L) {
              for (ki in keep[seq_len(min(2L, length(keep)))]) {
                elig[[length(elig) + 1L]] <- list(
                  kind = "weight", row = r_exp, col = c_in, w_orig = w_val,
                  q_val = cands_nz$val[ki], q_label = cands_nz$label[ki]
                )
              }
            }
          }
        }
      }
      # 2. sin/cos incoming weights to pi / rational multiples
      for (r_tr in which(l_curr$act_vec %in% c("sin", "cos"))) {
        u_cols_tr <- which(act_curr[r_tr, ] & !lm_l$weight_locked[r_tr, ])
        if (length(u_cols_tr) >= 2L && length(u_cols_tr) <= 4L) {
          q_near <- numeric(length(u_cols_tr))
          q_lbl_near <- character(length(u_cols_tr))
          all_within <- TRUE
          for (j in seq_along(u_cols_tr)) {
            c_in <- u_cols_tr[j]
            diffs_j <- abs(phase_cands$val - w_curr[r_tr, c_in])
            bp_j <- which.min(diffs_j)
            if (length(bp_j) == 1L && diffs_j[bp_j] < snap_tol) {
              q_near[j] <- phase_cands$val[bp_j]
              q_lbl_near[j] <- phase_cands$label[bp_j]
            } else {
              all_within <- FALSE
              break
            }
          }
          if (isTRUE(all_within)) {
            elig[[length(elig) + 1L]] <- list(
              kind = "neuron_weights", row = r_tr, cols = u_cols_tr,
              w_origs = w_curr[r_tr, u_cols_tr], q_vals = q_near, q_labels = q_lbl_near
            )
          }
        }
        for (c_in in u_cols_tr) {
          w_val <- w_curr[r_tr, c_in]
          diffs <- abs(phase_cands$val - w_val)
          ord <- order(diffs)
          keep <- ord[diffs[ord] < snap_tol]
          if (length(keep) > 0L) {
            for (ki in keep[seq_len(min(2L, length(keep)))]) {
              elig[[length(elig) + 1L]] <- list(
                kind = "weight", row = r_tr, col = c_in, w_orig = w_val,
                q_val = phase_cands$val[ki], q_label = phase_cands$label[ki]
              )
            }
          }
        }
      }
      # 3. Hidden continuous neuron biases (e.g. shifts -> 0, +/-0.5, +/-1)
      for (r_c in which(!(l_curr$act_vec %in% c("clog", "logic_and", "logic_or")))) {
        if (!any(act_curr[r_c, ]) || !isTRUE(b_act[r_c]) || lm_l$bias_locked[r_c]) next
        b_val <- b_curr[r_c]
        diffs <- abs(shift_cands$val - b_val)
        ord <- order(diffs)
        keep <- ord[diffs[ord] < snap_tol]
        if (length(keep) > 0L) {
          for (ki in keep[seq_len(min(2L, length(keep)))]) {
            elig[[length(elig) + 1L]] <- list(
              kind = "bias", row = r_c, col = 0L, w_orig = b_val,
              q_val = shift_cands$val[ki], q_label = shift_cands$label[ki]
            )
          }
        }
      }

      if (length(elig) == 0L) break

      best_gain <- 0.0
      best_cand <- NULL
      best_state <- NULL
      best_lm <- NULL

      for (cand in elig) {
        restore_mpm_state(LBBNN, h1_state)
        lm_try <- locked_mask
        if (cand$kind == "neuron_weights") {
          for (j in seq_along(cand$cols)) {
            col_j <- cand$cols[j]
            key_s <- paste0(cand$row, "_", col_j)
            lm_try$layers[[l_idx]]$weight_locked[cand$row, col_j] <- TRUE
            lm_try$layers[[l_idx]]$weight_val[cand$row, col_j] <- cand$q_vals[j]
            l_curr$snapped_rationals[[key_s]] <- list(
              row = cand$row, col = col_j, w_debiased = cand$w_origs[j],
              q_val = cand$q_vals[j], q_label = cand$q_labels[j]
            )
          }
        } else if (cand$kind == "weight") {
          key_s <- paste0(cand$row, "_", cand$col)
          lm_try$layers[[l_idx]]$weight_locked[cand$row, cand$col] <- TRUE
          lm_try$layers[[l_idx]]$weight_val[cand$row, cand$col] <- cand$q_val
          l_curr$snapped_rationals[[key_s]] <- list(
            row = cand$row, col = cand$col, w_debiased = cand$w_orig,
            q_val = cand$q_val, q_label = cand$q_label
          )
        } else {
          key_s <- paste0("bias_", cand$row)
          lm_try$layers[[l_idx]]$bias_locked[cand$row] <- TRUE
          lm_try$layers[[l_idx]]$bias_val[cand$row] <- cand$q_val
          if (abs(cand$q_val) < 1e-9) {
            if (!is.null(l_curr$bias_active)) l_curr$bias_active[cand$row] <- FALSE
          } else {
            l_curr$snapped_rationals[[key_s]] <- list(
              row = cand$row, col = 0L, w_debiased = cand$w_orig,
              q_val = cand$q_val, q_label = cand$q_label
            )
          }
        }
        h0_res <- polish_unlocked_weights(
          LBBNN = LBBNN, locked_mask = lm_try,
          train_x = train_full$x, train_y = train_full$y,
          prior_sd_post = prior_sd_post, lbfgs_steps = 20L
        )
        if (isTRUE(h0_res$valid) && is.finite(h0_res$score)) {
          gain <- h0_res$score - h1_res$score
          if (gain > best_gain + 1e-9) {
            best_gain <- gain
            best_cand <- cand
            best_state <- snapshot_mpm_state(LBBNN)
            best_lm <- lm_try
          }
        }
      }

      if (!is.null(best_cand) && best_gain > 0.0) {
        restore_mpm_state(LBBNN, best_state)
        locked_mask <- best_lm
        enforce_locked_mask(LBBNN, locked_mask)
        if (best_cand$kind == "neuron_weights") {
          for (j in seq_along(best_cand$cols)) {
            records[[length(records) + 1L]] <- list(
              layer = l_idx, row = best_cand$row, col = best_cand$cols[j],
              w_debiased = best_cand$w_origs[j], q_val = best_cand$q_vals[j],
              q_label = best_cand$q_labels[j], delta_score = best_gain
            )
            if (isTRUE(verbose)) {
              message(sprintf(
                "[Stage 2 Snap] Layer %d neuron_weight[%d,%d] %.4f -> %s (joint dScore = +%.3f)",
                l_idx, best_cand$row, best_cand$cols[j],
                best_cand$w_origs[j], best_cand$q_labels[j], best_gain
              ))
            }
          }
        } else if (best_cand$kind == "weight" || abs(best_cand$q_val) >= 1e-9) {
          records[[length(records) + 1L]] <- list(
            layer = l_idx, row = best_cand$row, col = best_cand$col,
            w_debiased = best_cand$w_orig, q_val = best_cand$q_val,
            q_label = best_cand$q_label, delta_score = best_gain
          )
          if (isTRUE(verbose)) {
            message(sprintf(
              "[Stage 2 Snap] Layer %d %s[%d,%d] %.4f -> %s (dScore = +%.3f)",
              l_idx, best_cand$kind, best_cand$row, best_cand$col,
              best_cand$w_orig, best_cand$q_label, best_gain
            ))
          }
        }
      } else {
        restore_mpm_state(LBBNN, h1_state)
        enforce_locked_mask(LBBNN, locked_mask)
        break
      }
    }
  }

  # Final unlocked polish over all active unlocked parameters across layers 1..n_hid
  polish_unlocked_weights(
    LBBNN = LBBNN, locked_mask = locked_mask,
    train_x = train_full$x, train_y = train_full$y,
    prior_sd_post = prior_sd_post, lbfgs_steps = polish_steps
  )

  # 4. Snap near-zero output intercepts under exact Laplace Bayes factor (k_H0 = k_H1 - 1)
  for (r_out in seq_len(q_out)) {
    b_act_out <- if (!is.null(LBBNN$out_layer$bias_active)) isTRUE(LBBNN$out_layer$bias_active[r_out]) else TRUE
    if (!b_act_out || locked_mask$out_bias_locked[r_out]) next
    b_out <- as.numeric(LBBNN$out_layer$bias_mean[r_out]$detach()$cpu())
    if (abs(b_out) < snap_tol) {
      curr_res <- refit_readout_ridge_and_score(LBBNN, train_full, prior_sd_post = prior_sd_post)
      saved_state <- snapshot_mpm_state(LBBNN)
      lm_try <- locked_mask
      lm_try$out_bias_locked[r_out] <- TRUE
      enforce_locked_mask(LBBNN, lm_try)
      res_now <- polish_unlocked_weights(
        LBBNN = LBBNN, locked_mask = lm_try,
        train_x = train_full$x, train_y = train_full$y,
        prior_sd_post = prior_sd_post, lbfgs_steps = 15L
      )
      if (isTRUE(res_now$valid) && res_now$score > curr_res$score) {
        locked_mask <- lm_try
      } else {
        restore_mpm_state(LBBNN, saved_state)
        enforce_locked_mask(LBBNN, locked_mask)
      }
    }
  }

  records
}

#' @title Guarded L-BFGS Polish Over Active MPM Weights
#' @keywords internal
run_lbfgs_polish <- function(LBBNN, eval_debias_loss, n_steps = 4L, max_iter = 25L) {
  best_loss <- tryCatch(as.numeric(eval_debias_loss()$item()), error = function(e) Inf)
  if (!is.finite(best_loss)) {
    return(invisible(NULL))
  }
  best_state <- snapshot_mpm_state(LBBNN)

  opt_pol <- torch::optim_lbfgs(
    LBBNN$parameters,
    lr = 1.0, max_iter = as.integer(max_iter),
    line_search_fn = "strong_wolfe"
  )
  for (ep in seq_len(n_steps)) {
    closure <- function() {
      opt_pol$zero_grad()
      loss_d <- eval_debias_loss()
      loss_d$backward()
      LBBNN$mask_frozen_grads()
      if (!is.null(LBBNN$out_layer$bias_active) && !is.null(LBBNN$out_layer$bias_mean$grad)) {
        ba <- LBBNN$out_layer$bias_active
        for (ro in seq_along(ba)) {
          if (!isTRUE(ba[ro])) LBBNN$out_layer$bias_mean$grad[ro]$fill_(0.0)
        }
      }
      loss_d
    }
    tryCatch(opt_pol$step(closure), error = function(e) NULL)
    LBBNN$enforce_constraints()
    if (!is.null(LBBNN$out_layer$bias_active)) {
      torch::with_no_grad({
        for (ro in seq_along(LBBNN$out_layer$bias_active)) {
          if (!isTRUE(LBBNN$out_layer$bias_active[ro])) LBBNN$out_layer$bias_mean[ro]$fill_(0.0)
        }
      })
    }
    loss_now <- tryCatch(as.numeric(eval_debias_loss()$item()), error = function(e) NA_real_)
    if (is.finite(loss_now) && loss_now <= best_loss + 1e-8) {
      best_loss <- loss_now
      best_state <- snapshot_mpm_state(LBBNN)
    } else {
      restore_mpm_state(LBBNN, best_state)
      break
    }
  }
  invisible(NULL)
}

#' @title Backward Readout Pruning with Active Hidden Refit Strictly Within MPM
#' @keywords internal
prune_readout_with_refit <- function(LBBNN,
                                     train_full,
                                     val_full,
                                     eval_debias_loss,
                                     prior_sd = 10.0,
                                     device = "cpu") {
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  if (is.null(LBBNN$out_layer$bias_active)) {
    LBBNN$out_layer$bias_active <- rep(TRUE, q_out)
  }

  # Count free active parameters reachable from output row r_out
  count_row_k <- function(r_out) {
    act_out <- as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5
    use_int <- isTRUE(LBBNN$out_layer$bias_active[r_out])
    k_tot <- as.numeric(sum(act_out) + as.integer(use_int))
    n_hid <- length(LBBNN$layers$children)
    if (n_hid == 0L) {
      return(k_tot)
    }

    # Trace backwards from columns connected to row r_out
    active_prev <- which(act_out[seq_len(as.integer(LBBNN$layers$children[[n_hid]]$out_features))])
    for (l_idx in rev(seq_len(n_hid))) {
      if (length(active_prev) == 0L) break
      l <- LBBNN$layers$children[[l_idx]]
      act_l <- as.matrix(l$alpha_active_path$cpu()) > 0.5
      w_mask <- if (!is.null(l$weight_grad_mask)) as.matrix(l$weight_grad_mask$cpu()) > 0.5 else matrix(TRUE, nrow(act_l), ncol(act_l))
      k_tot <- k_tot + sum(act_l[active_prev, , drop = FALSE] & w_mask[active_prev, , drop = FALSE])
      if (!is.null(l$bias_grad_mask)) {
        b_mask <- as.numeric(l$bias_grad_mask$cpu()) > 0.5
        b_vals <- as.numeric(l$bias_mean$detach()$cpu())
        for (r_j in active_prev) {
          if (b_mask[r_j] && any(act_l[r_j, ]) && abs(b_vals[r_j]) > 1e-6) k_tot <- k_tot + 1.0
        }
      }
      if (l_idx > 1L) {
        n_prev <- as.integer(LBBNN$layers$children[[l_idx - 1L]]$out_features)
        active_prev <- which(colSums(act_l[active_prev, seq_len(n_prev), drop = FALSE]) > 0)
      } else {
        active_prev <- integer(0)
      }
    }
    k_tot
  }

  for (r_out in seq_len(q_out)) {
    single_tested_hi <- FALSE
    single_tested_lo <- FALSE
    repeat {
      act_cols <- which(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5)
      use_int <- isTRUE(LBBNN$out_layer$bias_active[r_out])
      if (length(act_cols) == 0L || (length(act_cols) == 1L && !use_int)) break

      k_curr <- count_row_k(r_out)
      curr_bic <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr, out_row = r_out)$bic
      base_state <- snapshot_mpm_state(LBBNN)
      best_bic <- curr_bic
      best_state <- NULL

      # Test dropping each active readout column (with hidden MPM L-BFGS + OLS refit)
      cand_cols <- if (length(act_cols) > 10L) {
        w_mag <- abs(as.numeric(LBBNN$out_layer$weight_mean[r_out, act_cols]$cpu()))
        act_cols[order(w_mag)][seq_len(8L)]
      } else {
        act_cols
      }

      eval_candidate_state <- function(do_polish = TRUE, n_steps = 2L, max_iter = 20L) {
        if (!is.null(LBBNN$propagate_active_paths)) {
          LBBNN$propagate_active_paths()
        }
        refit_output_ols(LBBNN, train_full)
        if (isTRUE(do_polish)) {
          run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = n_steps, max_iter = max_iter)
          absorb_exp_biases(LBBNN)
          refit_output_ols(LBBNN, train_full)
        }
        compute_mpm_bic(LBBNN, val_full$x, val_full$y, count_row_k(r_out), out_row = r_out)$bic
      }

      # Fast column-drop screening using closed-form OLS + single polish on best drop
      best_drop_bic <- Inf
      best_drop_c <- NA_integer_
      for (c_try in cand_cols) {
        if (is.na(c_try)) next
        if (length(act_cols) == 1L && !use_int) next
        restore_mpm_state(LBBNN, base_state)
        torch::with_no_grad({
          LBBNN$out_layer$alpha_active_path[r_out, as.integer(c_try)]$fill_(0.0)
          LBBNN$out_layer$weight_mean[r_out, as.integer(c_try)]$fill_(0.0)
        })
        bic_cheap <- eval_candidate_state(do_polish = FALSE)
        if (is.finite(bic_cheap) && bic_cheap < best_drop_bic) {
          best_drop_bic <- bic_cheap
          best_drop_c <- as.integer(c_try)
        }
      }
      if (!is.na(best_drop_c) && is.finite(best_drop_bic)) {
        restore_mpm_state(LBBNN, base_state)
        torch::with_no_grad({
          LBBNN$out_layer$alpha_active_path[r_out, best_drop_c]$fill_(0.0)
          LBBNN$out_layer$weight_mean[r_out, best_drop_c]$fill_(0.0)
        })
        cand_bic <- eval_candidate_state(do_polish = TRUE, n_steps = 2L, max_iter = 20L)
        if (is.finite(cand_bic) && cand_bic < best_bic - 1e-6) {
          best_bic <- cand_bic
          best_state <- snapshot_mpm_state(LBBNN)
        }
      }

      # Targeted single-column escape check for univariate models (active hidden exp / nonlinear cols prioritized)
      if (q_out == 1L && length(act_cols) > 1L && length(act_cols) <= 16L &&
        ((!single_tested_hi) || (length(act_cols) <= 4L && !single_tested_lo))) {
        n_hid_l <- length(LBBNN$layers$children)
        n_last_hid <- if (n_hid_l >= 1L) as.integer(LBBNN$layers$children[[n_hid_l]]$out_features) else 0L
        hid_cols <- act_cols[act_cols <= n_last_hid]
        if (length(hid_cols) > 0L) {
          restore_mpm_state(LBBNN, base_state)
          F_tr_mat <- as.matrix(extract_mpm_features(LBBNN, train_full$x)$cpu())
          y_tr_r <- if (q_out == 1L) as.numeric(train_full$y$cpu()) else as.numeric(train_full$y[, r_out]$cpu())
          cors <- abs(suppressWarnings(stats::cor(F_tr_mat[, hid_cols, drop = FALSE], y_tr_r)))
          cors[!is.finite(cors)] <- 0.0
          nonlin_ops <- c("exp", "sin", "cos", "square", "cube", "cb", "sqrt", "inv", "log")
          last_acts <- if (n_hid_l >= 1L && !is.null(LBBNN$layers$children[[n_hid_l]]$act_vec)) {
            LBBNN$layers$children[[n_hid_l]]$act_vec
          } else {
            NULL
          }
          is_exp <- if (!is.null(last_acts)) last_acts[hid_cols] == "exp" else rep(FALSE, length(hid_cols))
          is_nl <- if (!is.null(last_acts)) last_acts[hid_cols] %in% nonlin_ops else rep(FALSE, length(hid_cols))
          exp_ord <- hid_cols[is_exp][order(cors[is_exp], decreasing = TRUE)]
          top2_exp <- exp_ord[seq_len(min(2L, length(exp_ord)))]
          nl_ord <- hid_cols[is_nl][order(cors[is_nl], decreasing = TRUE)]
          oth_ord <- hid_cols[!is_nl][order(cors[!is_nl], decreasing = TRUE)]
          single_cands <- unique(c(top2_exp, nl_ord, oth_ord))
          single_cands <- single_cands[is.finite(single_cands)]
          single_cands <- single_cands[seq_len(min(4L, length(single_cands)))]

          for (c_keep in single_cands) {
            if (is.na(c_keep) || length(c_keep) == 0L) next
            has_hid_cont <- TRUE
            if (n_hid_l == 1L && !is.null(LBBNN$layers$children[[1L]]$act_vec)) {
              op_k <- LBBNN$layers$children[[1L]]$act_vec[c_keep]
              if (op_k %in% c("clog", "logic_and", "logic_or")) has_hid_cont <- FALSE
            }

            for (int_flag in c(FALSE, TRUE)) {
              if (!isTRUE(use_int) && isTRUE(int_flag)) next
              restore_mpm_state(LBBNN, base_state)
              torch::with_no_grad({
                for (c_drop in setdiff(act_cols, c_keep)) {
                  if (is.na(c_drop)) next
                  LBBNN$out_layer$alpha_active_path[r_out, as.integer(c_drop)]$fill_(0.0)
                  LBBNN$out_layer$weight_mean[r_out, as.integer(c_drop)]$fill_(0.0)
                }
                LBBNN$out_layer$bias_active[r_out] <- int_flag
                if (!isTRUE(int_flag)) LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
              })
              if (c_keep %in% top2_exp) {
                if (!is.null(LBBNN$propagate_active_paths)) {
                  LBBNN$propagate_active_paths()
                }
                prune_and_refit_mpm(
                  LBBNN, train_full, val_full,
                  device = device,
                  prune_out = FALSE, eval_debias_loss = eval_debias_loss
                )
                run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 3L, max_iter = 20L)
                absorb_exp_biases(LBBNN)
                refit_output_ols(LBBNN, train_full)
                cand_bic <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, count_row_k(r_out), out_row = r_out)$bic
              } else {
                cand_bic <- eval_candidate_state(do_polish = has_hid_cont, n_steps = 3L, max_iter = 20L)
              }
              if (is.finite(cand_bic) && cand_bic < best_bic - 1e-6) {
                best_bic <- cand_bic
                best_state <- snapshot_mpm_state(LBBNN)
              }
            }
          }
        }
        single_tested_hi <- TRUE
        if (length(act_cols) <= 4L) single_tested_lo <- TRUE
      }

      # Test dropping intercept on row r_out
      if (isTRUE(use_int) && length(act_cols) >= 1L) {
        restore_mpm_state(LBBNN, base_state)
        LBBNN$out_layer$bias_active[r_out] <- FALSE
        torch::with_no_grad({
          LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
        })
        cand_bic <- eval_candidate_state(do_polish = TRUE, n_steps = 2L, max_iter = 20L)
        if (is.finite(cand_bic) && cand_bic < best_bic - 1e-6) {
          best_bic <- cand_bic
          best_state <- snapshot_mpm_state(LBBNN)
        }
      }

      if (!is.null(best_state)) {
        restore_mpm_state(LBBNN, best_state)
      } else {
        restore_mpm_state(LBBNN, base_state)
        break
      }
    }
  }
  invisible(NULL)
}

#' @title Refit Output Linear Layer via Closed-Form Conjugate OLS on Active Basis Features
#' @keywords internal
refit_output_ols <- function(LBBNN, train_full, prior_prec = 1e-7) {
  torch::with_no_grad({
    feat_ten <- extract_mpm_features(LBBNN, train_full$x)
    F_all <- as.matrix(feat_ten$cpu())
    q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
    y_raw <- if (q_out == 1L) {
      matrix(as.numeric(train_full$y$cpu()), ncol = 1L)
    } else {
      as.matrix(train_full$y$cpu())
    }

    for (r_out in seq_len(q_out)) {
      y_r <- y_raw[, r_out]
      act_out <- as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu())
      active_cols <- which(act_out > 0.5)
      use_int <- if (!is.null(LBBNN$out_layer$bias_active) && length(LBBNN$out_layer$bias_active) >= r_out) {
        isTRUE(LBBNN$out_layer$bias_active[r_out])
      } else {
        TRUE
      }

      if (length(active_cols) == 0L) {
        LBBNN$out_layer$bias_mean[r_out]$fill_(if (use_int) mean(y_r) else 0.0)
        next
      }

      F_mat <- F_all[, active_cols, drop = FALSE]
      X_des <- if (use_int) cbind(1.0, F_mat) else F_mat
      XtX <- crossprod(X_des) + diag(prior_prec, ncol(X_des))
      Xty <- crossprod(X_des, y_r)
      beta <- tryCatch(
        solve(XtX, Xty),
        error = function(e) tryCatch(stats::lm.fit(X_des, y_r)$coefficients, error = function(e2) rep(0.0, ncol(X_des)))
      )
      beta[!is.finite(beta)] <- 0.0

      offset_idx <- 0L
      if (use_int) {
        LBBNN$out_layer$bias_mean[r_out]$fill_(as.numeric(beta[1]))
        offset_idx <- 1L
      } else {
        LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
      }
      for (idx_k in seq_along(active_cols)) {
        col_j <- active_cols[idx_k]
        LBBNN$out_layer$weight_mean[r_out, col_j]$fill_(as.numeric(beta[idx_k + offset_idx]))
      }
    }
  })
}

#' @title Bayesian Laplace & Normal-Inverse-Gamma Readout Post-Training
#' @description
#' Computes exact conjugate normal-inverse-gamma (or weakly informative Laplace
#' prior) readout posteriors conditional on the active MPM symbolic features for
#' univariate or multivariate outputs \eqn{\bm{y}_i \in \mathbb{R}^q}. Optionally
#' runs backward marginal-likelihood / BIC pruning on each output row when
#' \code{prune_readout = TRUE}, propagates surviving active paths backwards
#' through hidden layers, and stores posterior means, standard errors,
#' \code{cred_level} Student-\eqn{t} credible intervals, and noise variance
#' estimates \eqn{\hat{\sigma}_{\epsilon,r}^2} on \code{LBBNN$readout_posterior}.
#' @param LBBNN A trained \code{\link{lbbnn_net}} object.
#' @param train_dl Training \code{torch::dataloader} or extracted tensor list.
#' @param val_dl Optional validation dataloader or extracted tensor list for
#'   readout pruning BIC comparisons (defaults to \code{train_dl}).
#' @param prior_sd Numeric weakly informative post-training slab SD
#'   \eqn{\sigma_{\text{post}}} (default \code{10.0}).
#' @param cred_level Numeric credible level (default \code{0.95}).
#' @param prune_readout Logical, whether to backward-prune low-amplitude readout
#'   paths via validation BIC (default \code{FALSE}).
#' @param delta_bic_cutoff Numeric BIC acceptance threshold for pruning
#'   (default \code{0.0}).
#' @param snap_output_weights Logical, whether to test rational/integer snapping
#'   on readout coefficients after storing continuous posteriors (default \code{FALSE}).
#' @param snap_tol Numeric tolerance for optional readout snapping (default \code{0.08}).
#' @param var_names Optional covariate names for labeling skip features.
#' @param device Compute device.
#' @return Invisibly returns the \code{readout_posterior} list.
#' @export
post_train_laplace <- function(LBBNN,
                               train_dl,
                               val_dl = NULL,
                               prior_sd = 10.0,
                               cred_level = 0.95,
                               prune_readout = FALSE,
                               delta_bic_cutoff = 0.0,
                               snap_output_weights = FALSE,
                               snap_tol = 0.08,
                               var_names = NULL,
                               device = "cpu") {
  train_full <- extract_dl_tensors(train_dl, device = device)
  val_full <- if (is.null(val_dl)) train_full else extract_dl_tensors(val_dl, device = device)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  prior_prec <- 1.0 / (prior_sd^2)

  torch::with_no_grad({
    F_tr_all <- as.matrix(extract_mpm_features(LBBNN, train_full$x)$cpu())
    F_va_all <- as.matrix(extract_mpm_features(LBBNN, val_full$x)$cpu())
    y_tr_all <- if (q_out == 1L) {
      matrix(as.numeric(train_full$y$cpu()), ncol = 1L)
    } else {
      as.matrix(train_full$y$cpu())
    }
    y_va_all <- if (q_out == 1L) {
      matrix(as.numeric(val_full$y$cpu()), ncol = 1L)
    } else {
      as.matrix(val_full$y$cpu())
    }
    n_tr <- nrow(F_tr_all)
    n_va <- nrow(F_va_all)

    bias_active <- logical(q_out)
    for (r_out in seq_len(q_out)) {
      b_val <- as.numeric(LBBNN$out_layer$bias_mean[r_out]$cpu())
      if (!is.null(LBBNN$out_layer$bias_active) && length(LBBNN$out_layer$bias_active) >= r_out) {
        bias_active[r_out] <- isTRUE(LBBNN$out_layer$bias_active[r_out])
      } else {
        bias_active[r_out] <- abs(b_val) > 1e-9
      }
    }
    LBBNN$out_layer$bias_active <- bias_active

    # Helper to compute conjugate Laplace/NIG fit + Bayesian posterior score for row r_out
    fit_nig_row <- function(F_tr, y_tr, F_va, y_va, cols, use_int, r_out = NULL) {
      if (length(cols) == 0L && !use_int) {
        return(NULL)
      }
      X_tr <- if (length(cols) > 0L) F_tr[, cols, drop = FALSE] else matrix(nrow = n_tr, ncol = 0L)
      X_va <- if (length(cols) > 0L) F_va[, cols, drop = FALSE] else matrix(nrow = n_va, ncol = 0L)
      if (use_int) {
        X_tr <- cbind(1.0, X_tr)
        X_va <- cbind(1.0, X_va)
      }
      XtX_ols <- crossprod(X_tr) + diag(1e-8, ncol(X_tr))
      beta_ols <- tryCatch(
        solve(XtX_ols, crossprod(X_tr, y_tr)),
        error = function(e) tryCatch(stats::lm.fit(X_tr, y_tr)$coefficients, error = function(e2) rep(0.0, ncol(X_tr)))
      )
      beta_ols[!is.finite(beta_ols)] <- 0.0
      s2_ols <- mean((y_tr - as.numeric(X_tr %*% beta_ols))^2)
      eff_prec <- max(1e-8, (if (is.finite(s2_ols)) s2_ols else 1.0) * prior_prec)
      XtX <- crossprod(X_tr) + diag(eff_prec, ncol(X_tr))
      V_mat <- tryCatch(solve(XtX), error = function(e) MASS::ginv(XtX))
      beta_hat <- as.numeric(V_mat %*% crossprod(X_tr, y_tr))
      pred_va <- as.numeric(X_va %*% beta_hat)
      mse_va <- max(mean((y_va - pred_va)^2), 1e-12)
      k_eff <- ncol(X_tr)
      log_prior_m <- if (!is.null(r_out)) {
        compute_active_log_prior(LBBNN, out_row = r_out, active_out_cols = cols)
      } else {
        0.0
      }
      bic_va <- n_va * log(mse_va) + k_eff * log(n_va) - 2.0 * log_prior_m

      res_tr <- y_tr - as.numeric(X_tr %*% beta_hat)
      df_res <- max(1L, n_tr - ncol(X_tr))
      sigma2_hat <- sum(res_tr^2) / df_res
      se_hat <- sqrt(pmax(sigma2_hat * diag(V_mat), 1e-16))
      t_crit <- stats::qt(1.0 - (1.0 - cred_level) / 2.0, df = df_res)
      list(
        beta = beta_hat,
        se = se_hat,
        V_mat = V_mat,
        sigma2_hat = sigma2_hat,
        ci_low = beta_hat - t_crit * se_hat,
        ci_high = beta_hat + t_crit * se_hat,
        sigma_eps = sqrt(sigma2_hat),
        df = df_res,
        bic = bic_va,
        mse_va = mse_va
      )
    }

    # Optional backward BIC readout pruning per output equation
    any_pruned <- FALSE
    if (isTRUE(prune_readout)) {
      for (r_out in seq_len(q_out)) {
        act_cols <- which(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5)
        use_int <- bias_active[r_out]
        y_tr <- y_tr_all[, r_out]
        y_va <- y_va_all[, r_out]
        if (length(act_cols) <= 1L && !use_int) next

        repeat {
          curr_fit <- fit_nig_row(F_tr_all, y_tr, F_va_all, y_va, act_cols, use_int, r_out = r_out)
          if (is.null(curr_fit)) break
          best_bic <- curr_fit$bic
          best_action <- NULL

          if (length(act_cols) > 1L) {
            for (c_try in act_cols) {
              cand_cols <- setdiff(act_cols, c_try)
              cand_fit <- fit_nig_row(F_tr_all, y_tr, F_va_all, y_va, cand_cols, use_int, r_out = r_out)
              if (!is.null(cand_fit) && (cand_fit$bic - curr_fit$bic) < delta_bic_cutoff) {
                if (cand_fit$bic < best_bic) {
                  best_bic <- cand_fit$bic
                  best_action <- list(type = "col", val = c_try)
                }
              }
            }
          }
          if (isTRUE(use_int) && length(act_cols) >= 1L) {
            cand_fit <- fit_nig_row(F_tr_all, y_tr, F_va_all, y_va, act_cols, FALSE, r_out = r_out)
            if (!is.null(cand_fit) && (cand_fit$bic - curr_fit$bic) < delta_bic_cutoff) {
              if (cand_fit$bic < best_bic) {
                best_bic <- cand_fit$bic
                best_action <- list(type = "int")
              }
            }
          }
          if (is.null(best_action)) break
          any_pruned <- TRUE
          if (best_action$type == "col") {
            act_cols <- setdiff(act_cols, best_action$val)
            LBBNN$out_layer$alpha_active_path[r_out, best_action$val]$fill_(0.0)
            LBBNN$out_layer$weight_mean[r_out, best_action$val]$fill_(0.0)
          } else {
            use_int <- FALSE
            bias_active[r_out] <- FALSE
            LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
          }
        }
      }
      LBBNN$out_layer$bias_active <- bias_active
      if (any_pruned && !is.null(LBBNN$propagate_active_paths)) {
        LBBNN$propagate_active_paths()
      }
    }

    # Compute & store exact conjugate posteriors across all outputs r = 1, ..., q_out
    eq_posts <- vector("list", q_out)
    cov_list <- vector("list", q_out)
    sum_rows <- list()
    n_hid <- length(LBBNN$layers$children)
    n_prev <- if (n_hid >= 1L) LBBNN$layers$children[[n_hid]]$out_features else LBBNN$sizes[1]

    for (r_out in seq_len(q_out)) {
      act_cols <- which(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5)
      use_int <- bias_active[r_out]
      y_tr <- y_tr_all[, r_out]
      y_va <- y_va_all[, r_out]

      if (length(act_cols) == 0L && !use_int) {
        use_int <- TRUE
        bias_active[r_out] <- TRUE
      }
      fit_r <- fit_nig_row(F_tr_all, y_tr, F_va_all, y_va, act_cols, use_int, r_out = r_out)

      # Write continuous posterior mean onto out_layer
      if (use_int) {
        LBBNN$out_layer$bias_mean[r_out]$fill_(fit_r$beta[1])
        off <- 1L
      } else {
        LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
        off <- 0L
      }
      LBBNN$out_layer$weight_mean[r_out, ]$fill_(0.0)
      for (idx_k in seq_along(act_cols)) {
        LBBNN$out_layer$weight_mean[r_out, act_cols[idx_k]]$fill_(fit_r$beta[idx_k + off])
      }

      term_labels <- character(0)
      col_indices <- integer(0)
      if (use_int) {
        term_labels <- c(term_labels, "(Intercept)")
        col_indices <- c(col_indices, 0L)
      }
      for (c_j in act_cols) {
        lbl <- if (isTRUE(LBBNN$input_skip) && c_j > n_prev) {
          v_idx <- c_j - n_prev
          if (!is.null(var_names) && v_idx <= length(var_names)) paste0("skip:", var_names[v_idx]) else paste0("skip:x", v_idx)
        } else {
          paste0("L", n_hid, "_N", c_j)
        }
        term_labels <- c(term_labels, lbl)
        col_indices <- c(col_indices, c_j)
      }

      df_r <- data.frame(
        output_idx = r_out,
        term = term_labels,
        col_idx = col_indices,
        estimate = fit_r$beta,
        se = fit_r$se,
        ci_low = fit_r$ci_low,
        ci_high = fit_r$ci_high,
        sigma_eps = fit_r$sigma_eps,
        df = fit_r$df,
        stringsAsFactors = FALSE
      )
      eq_posts[[r_out]] <- df_r
      cov_list[[r_out]] <- list(
        V_mat = fit_r$V_mat,
        act_cols = act_cols,
        use_int = use_int,
        beta = fit_r$beta,
        sigma2_hat = fit_r$sigma2_hat,
        sigma_eps = fit_r$sigma_eps,
        df = fit_r$df
      )
      sum_rows[[length(sum_rows) + 1L]] <- df_r

      # Optional integer/rational snapping on readout multiplier after recording continuous posterior
      if (isTRUE(snap_output_weights) && !isTRUE(prune_readout)) {
        cands <- get_rational_candidates()
        k_curr_r <- as.numeric(length(act_cols) + if (use_int) 1L else 0L)
        for (idx_k in seq_along(act_cols)) {
          c_out <- act_cols[idx_k]
          w_o <- fit_r$beta[idx_k + off]
          diffs_o <- abs(cands$val - w_o)
          bi <- which.min(diffs_o)
          if (diffs_o[bi] < (0.5 * snap_tol) && cands$val[bi] != 0) {
            bic_b <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr_r, out_row = r_out)$bic
            saved_wo <- LBBNN$out_layer$weight_mean[r_out, c_out]$clone()
            LBBNN$out_layer$weight_mean[r_out, c_out]$fill_(cands$val[bi])
            bic_a <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr_r - 0.5, out_row = r_out)$bic
            if ((bic_a - bic_b) < 2.0) {
              k_curr_r <- k_curr_r - 0.5
              LBBNN$out_layer$snapped_rationals[[paste0(r_out, "_", c_out)]] <- list(
                row = r_out, col = c_out, w_debiased = w_o,
                q_val = cands$val[bi], q_label = cands$label[bi]
              )
            } else {
              LBBNN$out_layer$weight_mean[r_out, c_out]$copy_(saved_wo)
            }
          }
        }
      }
    }

    LBBNN$readout_posterior <- list(
      equations = eq_posts,
      cov_info = cov_list,
      summary_df = do.call(rbind, sum_rows),
      cred_level = cred_level,
      prior_sd = prior_sd
    )
  })

  invisible(LBBNN$readout_posterior)
}

#' @title BIC-Guided Pruning of Weak Active Paths and Output OLS Refit
#' @keywords internal
prune_and_refit_mpm <- function(LBBNN,
                                train_full,
                                val_full,
                                debias_lr = 0.005,
                                device = "cpu",
                                prune_out = TRUE,
                                eval_debias_loss = NULL) {
  refit_output_ols(LBBNN, train_full)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])

  # Count active free parameters (weights + active non-zero hidden biases + readout)
  count_active <- function() {
    k <- as.numeric(q_out)
    for (l in LBBNN$layers$children) {
      act_m <- as.matrix(l$alpha_active_path$cpu())
      w_m <- if (!is.null(l$weight_grad_mask)) as.matrix(l$weight_grad_mask$cpu()) else matrix(1, nrow(act_m), ncol(act_m))
      k <- k + sum(act_m * w_m > 0.5)
      b_m <- if (!is.null(l$bias_grad_mask)) as.numeric(l$bias_grad_mask$cpu()) > 0.5 else rep(TRUE, nrow(act_m))
      b_v <- as.numeric(l$bias_mean$detach()$cpu())
      for (r_i in seq_len(nrow(act_m))) {
        if (b_m[r_i] && any(act_m[r_i, ] > 0.5) && is.finite(b_v[r_i]) && abs(b_v[r_i]) > 1e-6) {
          k <- k + 1.0
        }
      }
    }
    k <- k + sum(as.matrix(LBBNN$out_layer$alpha_active_path$cpu()) > 0.5)
    k
  }

  # Helper: compute deterministic MPM input matrix entering hidden layer l_idx
  get_layer_input_mat <- function(x_ten, l_idx) {
    torch::with_no_grad({
      x_raw <- x_ten$view(c(-1, LBBNN$sizes[1]))
      if (l_idx == 1L) {
        return(as.matrix(x_raw$cpu()))
      }
      h <- x_raw
      for (li in seq_len(l_idx - 1L)) {
        l_i <- LBBNN$layers$children[[li]]
        x_in <- if (li == 1L || !isTRUE(LBBNN$input_skip)) h else torch::torch_cat(c(h, x_raw), dim = 2L)
        h <- l_i(x_in, MPM = TRUE)
      }
      x_target <- if (isTRUE(LBBNN$input_skip)) torch::torch_cat(c(h, x_raw), dim = 2L) else h
      as.matrix(x_target$cpu())
    })
  }

  # 1. Prune weak incoming edges & redundant hidden biases top-down strictly within M_MPM if score improves
  for (l_idx in rev(seq_along(LBBNN$layers$children))) {
    l <- LBBNN$layers$children[[l_idx]]
    if (is.null(l$act_vec)) next
    target_rows <- which(!(l$act_vec %in% c("clog", "log")))
    n_prev_l <- as.integer(l$in_features) - (if (l_idx > 1L && isTRUE(LBBNN$input_skip)) as.integer(LBBNN$sizes[1]) else 0L)
    for (r in target_rows) {
      act_row <- as.numeric(l$alpha_active_path[r, ]$cpu())
      active_cols <- which(act_row > 0.5)
      is_logic_r <- l$act_vec[r] %in% c("logic_and", "logic_or")
      if (length(active_cols) > 1L) {
        w_row <- abs(as.numeric(l$weight_mean[r, active_cols]$cpu()))
        is_skip_col <- active_cols > n_prev_l
        has_hid_col <- any(!is_skip_col)
        ord <- if (has_hid_col && (l$act_vec[r] %in% c("sin", "cos"))) {
          active_cols[order(!is_skip_col, w_row)]
        } else {
          active_cols[order(w_row)]
        }
        for (c_try in ord) {
          cur_act_cols <- which(as.numeric(l$alpha_active_path[r, ]$cpu()) > 0.5)
          if (length(cur_act_cols) <= 1L || !(c_try %in% cur_act_cols)) next
          k_curr <- count_active()
          res_curr <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr)
          bic_curr <- res_curr$bic
          saved_state <- snapshot_mpm_state(LBBNN)

          keep_cols <- setdiff(cur_act_cols, c_try)
          beta_proj <- NULL
          b_free <- FALSE
          if (!is_logic_r) {
            U_mat <- get_layer_input_mat(train_full$x, l_idx)
            w_old_all <- as.numeric(l$weight_mean[r, ]$cpu())
            b_old <- as.numeric(l$bias_mean[r]$cpu())
            b_free <- (is.null(l$bias_grad_mask) || as.numeric(l$bias_grad_mask[r]$cpu()) > 0.5) &&
              !(l$act_vec[r] %in% c("exp", "clog", "logic_and", "logic_or"))
            z_old <- as.numeric(U_mat[, cur_act_cols, drop = FALSE] %*% w_old_all[cur_act_cols]) + b_old
            X_keep <- U_mat[, keep_cols, drop = FALSE]
            if (b_free) X_keep <- cbind(1.0, X_keep)
            beta_proj <- tryCatch(
              solve(crossprod(X_keep) + diag(1e-6, ncol(X_keep)), crossprod(X_keep, z_old)),
              error = function(e) NULL
            )
          }

          torch::with_no_grad({
            l$alpha_active_path[r, c_try]$fill_(0.0)
            l$weight_mean[r, c_try]$fill_(0.0)
            if (!is.null(beta_proj) && all(is.finite(beta_proj))) {
              off_b <- 0L
              if (b_free) {
                l$bias_mean[r]$fill_(as.numeric(beta_proj[1]))
                off_b <- 1L
              }
              for (ik in seq_along(keep_cols)) {
                ck <- keep_cols[ik]
                if (is.null(l$weight_grad_mask) || as.numeric(l$weight_grad_mask[r, ck]$cpu()) > 0.5) {
                  l$weight_mean[r, ck]$fill_(as.numeric(beta_proj[ik + off_b]))
                }
              }
            }
          })
          if (!is.null(LBBNN$propagate_active_paths)) {
            LBBNN$propagate_active_paths()
          }
          refit_output_ols(LBBNN, train_full)
          k_after_drop <- count_active()
          res_cheap <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_after_drop)
          if (!is.null(eval_debias_loss) && is.finite(res_cheap$bic) &&
            (res_cheap$mse <= 10.0 * max(res_curr$mse, 1e-12) || res_cheap$bic <= bic_curr + 100.0)) {
            run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 3L, max_iter = 25L)
            absorb_exp_biases(LBBNN)
            consolidate_id_into_readout(LBBNN)
            refit_output_ols(LBBNN, train_full)
            bic_new <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, count_active())$bic
          } else {
            bic_new <- res_cheap$bic
          }

          if (!is.finite(bic_new) || bic_new > bic_curr) {
            restore_mpm_state(LBBNN, saved_state)
          } else {
            consolidate_id_into_readout(LBBNN)
          }
        }
      }

      cur_act_cols <- which(as.numeric(l$alpha_active_path[r, ]$cpu()) > 0.5)
      if (!is_logic_r && length(cur_act_cols) >= 1L && !is.null(l$bias_grad_mask)) {
        b_mask_r <- as.numeric(l$bias_grad_mask[r]$cpu()) > 0.5
        b_val_r <- as.numeric(l$bias_mean[r]$cpu())
        if (isTRUE(b_mask_r) && is.finite(b_val_r) && abs(b_val_r) > 1e-6) {
          k_curr <- count_active()
          res_curr <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr)
          bic_curr <- res_curr$bic
          saved_state <- snapshot_mpm_state(LBBNN)

          U_mat <- get_layer_input_mat(train_full$x, l_idx)
          w_old_all <- as.numeric(l$weight_mean[r, ]$cpu())
          u_lin <- as.numeric(U_mat[, cur_act_cols, drop = FALSE] %*% w_old_all[cur_act_cols])
          gam <- 1.0 + (b_val_r * mean(u_lin)) / max(mean(u_lin^2), 1e-8)
          gam <- max(0.25, min(4.0, gam))

          torch::with_no_grad({
            for (ck in cur_act_cols) {
              if (is.null(l$weight_grad_mask) || as.numeric(l$weight_grad_mask[r, ck]$cpu()) > 0.5) {
                l$weight_mean[r, ck]$mul_(gam)
              }
            }
            l$bias_mean[r]$fill_(0.0)
            l$bias_grad_mask[r]$fill_(0.0)
          })
          refit_output_ols(LBBNN, train_full)
          res_cheap <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, count_active())
          if (!is.null(eval_debias_loss) && is.finite(res_cheap$bic) &&
            (res_cheap$mse <= 10.0 * max(res_curr$mse, 1e-12) || res_cheap$bic <= bic_curr + 100.0)) {
            run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 3L, max_iter = 25L)
            absorb_exp_biases(LBBNN)
            consolidate_id_into_readout(LBBNN)
            refit_output_ols(LBBNN, train_full)
            bic_new <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, count_active())$bic
          } else {
            bic_new <- res_cheap$bic
          }

          if (!is.finite(bic_new) || bic_new > bic_curr) {
            restore_mpm_state(LBBNN, saved_state)
          } else {
            consolidate_id_into_readout(LBBNN)
          }
        }
      }
    }
  }

  # 2. Prune weak output-layer edges per output dimension r = 1, ..., q_out if BIC improves
  if (isTRUE(prune_out)) {
    for (r_out in seq_len(q_out)) {
      act_out <- as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu())
      active_cols <- which(act_out > 0.5)
      if (length(active_cols) > 1L) {
        w_out <- abs(as.numeric(LBBNN$out_layer$weight_mean[r_out, active_cols]$cpu()))
        ord_out <- active_cols[order(w_out)]
        for (c_try in ord_out) {
          if (sum(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5) <= 1L) break
          k_curr <- 1.0 + sum(as.numeric(LBBNN$out_layer$alpha_active_path[r_out, ]$cpu()) > 0.5)
          bic_curr <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr, out_row = r_out)$bic
          saved_out_w <- LBBNN$out_layer$weight_mean$clone()
          saved_out_b <- LBBNN$out_layer$bias_mean$clone()

          torch::with_no_grad({
            LBBNN$out_layer$alpha_active_path[r_out, c_try]$fill_(0.0)
          })
          refit_output_ols(LBBNN, train_full)
          bic_new <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_curr - 1.0, out_row = r_out)$bic

          if (bic_new > bic_curr) {
            torch::with_no_grad({
              LBBNN$out_layer$alpha_active_path[r_out, c_try]$fill_(1.0)
              LBBNN$out_layer$weight_mean$copy_(saved_out_w)
              LBBNN$out_layer$bias_mean$copy_(saved_out_b)
            })
          }
        }
      }
    }
  }

  # Propagate output pruning backwards across arbitrary hidden depth L >= 2
  LBBNN$propagate_active_paths()
}

#' @title Stage 2B Rational Exponent & Phase Constant Snapping
#' @keywords internal
snap_rational_exponents <- function(LBBNN,
                                    train_full,
                                    val_full,
                                    snap_tol = 0.08,
                                    delta_bic_cutoff = 2.0,
                                    eval_debias_loss = NULL,
                                    allow_zero_snap = TRUE,
                                    verbose = FALSE) {
  cands <- get_rational_candidates(q_max = 6L, max_abs = 3.0, pi_mult = FALSE)
  cands_exp <- if (isTRUE(allow_zero_snap)) cands else cands[cands$val != 0.0, , drop = FALSE]
  phase_int <- get_rational_candidates(q_max = 2L, max_abs = 2.0, pi_mult = FALSE)
  phase_pi <- get_rational_candidates(q_max = 4L, max_abs = 2.0, pi_mult = TRUE)
  phase_cands <- rbind(phase_int, phase_pi[phase_pi$val != 0.0, , drop = FALSE])
  shift_cands <- get_rational_candidates(q_max = 4L, max_abs = 2.0, pi_mult = FALSE)
  records <- list()
  n_hid <- length(LBBNN$layers$children)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  if (n_hid < 1L) {
    return(records)
  }

  # Base active free parameter count
  k_free <- as.numeric(q_out) + sum(as.matrix(LBBNN$out_layer$alpha_active_path$cpu()) > 0.5)
  for (l in LBBNN$layers$children) {
    w_m <- if (!is.null(l$weight_grad_mask)) as.matrix(l$weight_grad_mask$cpu()) else matrix(1.0, nrow(l$alpha_active_path), ncol(l$alpha_active_path))
    k_free <- k_free + sum(as.matrix(l$alpha_active_path$cpu()) * w_m > 0.5)
  }

  for (l_idx in seq_len(n_hid)) {
    absorb_exp_biases(LBBNN)
    l_curr <- LBBNN$layers$children[[l_idx]]
    act_curr <- as.matrix(l_curr$alpha_active_path$cpu())
    w_curr <- as.matrix(l_curr$weight_mean$cpu())

    # 1. Snap clog/log -> exp exponents (requires l_idx >= 2)
    if (l_idx >= 2L) {
      l_prev <- LBBNN$layers$children[[l_idx - 1L]]
      exp_rows <- which(l_curr$act_vec == "exp")
      for (r_exp in exp_rows) {
        active_cols <- which(act_curr[r_exp, ] > 0.5)
        for (c_in in active_cols) {
          if (act_curr[r_exp, c_in] <= 0.5) next
          if (c_in > l_prev$out_features) next
          src_op <- l_prev$act_vec[c_in]
          if (!src_op %in% c("clog", "log")) next

          w_val <- w_curr[r_exp, c_in]
          diffs <- abs(cands_exp$val - w_val)
          best_idx <- which.min(diffs)
          q_val <- cands_exp$val[best_idx]
          q_label <- cands_exp$label[best_idx]
          dist_q <- diffs[best_idx]

          if (dist_q < snap_tol) {
            bic_before <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free)$bic
            saved_state <- snapshot_mpm_state(LBBNN)

            torch::with_no_grad({
              l_curr$weight_mean[r_exp, c_in]$fill_(q_val)
              if (!is.null(l_curr$weight_grad_mask)) {
                l_curr$weight_grad_mask[r_exp, c_in]$fill_(0.0)
              }
              if (q_val == 0) {
                l_curr$alpha_active_path[r_exp, c_in]$fill_(0.0)
              }
            })
            if (q_val == 0 && !is.null(LBBNN$propagate_active_paths)) {
              LBBNN$propagate_active_paths()
            }
            if (!is.null(eval_debias_loss) && (q_val == 0 || l_idx < n_hid)) {
              run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 1L, max_iter = 15L)
              absorb_exp_biases(LBBNN)
            }
            refit_output_ols(LBBNN, train_full)
            k_new <- if (q_val == 0) (k_free - 1.0) else (k_free - 0.5)
            bic_after <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_new)$bic
            delta_bic <- bic_after - bic_before

            if (is.finite(delta_bic) && delta_bic < delta_bic_cutoff) {
              k_free <- k_new
              act_curr <- as.matrix(l_curr$alpha_active_path$cpu())
              w_curr <- as.matrix(l_curr$weight_mean$cpu())
              if (q_val != 0) {
                key <- paste0(r_exp, "_", c_in)
                l_curr$snapped_rationals[[key]] <- list(
                  row = r_exp, col = c_in,
                  w_debiased = w_val, q_val = q_val, q_label = q_label,
                  delta_bic = delta_bic
                )
                records[[length(records) + 1L]] <- l_curr$snapped_rationals[[key]]
              }
              if (isTRUE(verbose)) {
                message(sprintf(
                  "[Stage 2B] Snapped Layer %d exp[%d, %d] weight %.4f -> %s (dBIC = %.2f)",
                  l_idx, r_exp, c_in, w_val, q_label, delta_bic
                ))
              }
            } else {
              restore_mpm_state(LBBNN, saved_state)
            }
          }
        }
      }
      absorb_exp_biases(LBBNN)
      act_curr <- as.matrix(l_curr$alpha_active_path$cpu())
      w_curr <- as.matrix(l_curr$weight_mean$cpu())
    }

    # 2. Snap phase constants (e.g. pi, 1, -1) on incoming edges to sin/cos neurons
    trig_rows <- which(l_curr$act_vec %in% c("sin", "cos"))
    for (r_tr in trig_rows) {
      active_cols <- which(act_curr[r_tr, ] > 0.5)
      for (c_in in active_cols) {
        w_val <- as.numeric(l_curr$weight_mean[r_tr, c_in]$cpu())
        diffs_p <- abs(phase_cands$val - w_val)
        bp <- which.min(diffs_p)
        if (diffs_p[bp] < snap_tol && phase_cands$val[bp] != 0) {
          bic_before <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free)$bic
          saved_w <- l_curr$weight_mean[r_tr, c_in]$clone()
          saved_out_w <- LBBNN$out_layer$weight_mean$clone()
          saved_out_b <- LBBNN$out_layer$bias_mean$clone()

          torch::with_no_grad({
            l_curr$weight_mean[r_tr, c_in]$fill_(phase_cands$val[bp])
          })
          refit_output_ols(LBBNN, train_full)
          bic_after <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free - 0.5)$bic
          if ((bic_after - bic_before) < delta_bic_cutoff) {
            k_free <- k_free - 0.5
            key <- paste0(r_tr, "_", c_in)
            l_curr$snapped_rationals[[key]] <- list(
              row = r_tr, col = c_in, w_debiased = w_val,
              q_val = phase_cands$val[bp], q_label = phase_cands$label[bp],
              delta_bic = bic_after - bic_before
            )
            records[[length(records) + 1L]] <- l_curr$snapped_rationals[[key]]
          } else {
            torch::with_no_grad({
              l_curr$weight_mean[r_tr, c_in]$copy_(saved_w)
              LBBNN$out_layer$weight_mean$copy_(saved_out_w)
              LBBNN$out_layer$bias_mean$copy_(saved_out_b)
            })
          }
        }
      }
    }

    # 3. Snap hidden continuous neuron biases (e.g. square/sin/id shifts -> 0, +/-0.5, +/-1) via Laplace BF
    cont_rows <- which(!(l_curr$act_vec %in% c("clog", "logic_and", "logic_or")))
    for (r_c in cont_rows) {
      if (sum(act_curr[r_c, ] > 0.5) == 0L) next
      b_val <- as.numeric(l_curr$bias_mean[r_c]$cpu())
      diffs_b <- abs(shift_cands$val - b_val)
      bb <- which.min(diffs_b)
      if (diffs_b[bb] < snap_tol && diffs_b[bb] > 1e-6) {
        bic_before <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free)$bic
        saved_b <- l_curr$bias_mean[r_c]$clone()
        saved_out_w <- LBBNN$out_layer$weight_mean$clone()
        saved_out_b <- LBBNN$out_layer$bias_mean$clone()
        torch::with_no_grad({
          l_curr$bias_mean[r_c]$fill_(shift_cands$val[bb])
        })
        refit_output_ols(LBBNN, train_full)
        bic_after <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free - 0.5)$bic
        if ((bic_after - bic_before) < delta_bic_cutoff) {
          k_free <- k_free - 0.5
        } else {
          torch::with_no_grad({
            l_curr$bias_mean[r_c]$copy_(saved_b)
            LBBNN$out_layer$weight_mean$copy_(saved_out_w)
            LBBNN$out_layer$bias_mean$copy_(saved_out_b)
          })
        }
      }
    }
  }

  # 3. Check if output-layer intercepts are within snap_tol of zero across all q_out outputs
  k_free <- count_model_k_eff(LBBNN)
  torch::with_no_grad({
    if (is.null(LBBNN$out_layer$bias_active)) {
      LBBNN$out_layer$bias_active <- rep(TRUE, q_out)
    }
    for (r_out in seq_len(q_out)) {
      b_out <- as.numeric(LBBNN$out_layer$bias_mean[r_out]$cpu())
      if (abs(b_out) < snap_tol) {
        bic_before <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free, out_row = r_out)$bic
        saved_b <- LBBNN$out_layer$bias_mean[r_out]$clone()
        LBBNN$out_layer$bias_mean[r_out]$fill_(0.0)
        bic_after <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_free - 0.5, out_row = r_out)$bic
        if ((bic_after - bic_before) < delta_bic_cutoff) {
          k_free <- k_free - 0.5
          LBBNN$out_layer$bias_active[r_out] <- FALSE
          LBBNN$out_layer$snapped_rationals[[paste0("bias_", r_out)]] <- list(
            row = r_out, col = 0L, w_debiased = b_out, q_val = 0, q_label = "0"
          )
        } else {
          LBBNN$out_layer$bias_mean[r_out]$copy_(saved_b)
        }
      }
    }
  })

  records
}

#' @title Stage 2 Joint Integer-Exponent and Phase-Locked Trigonometric Refinement
#' @keywords internal
refine_joint_exp_trig_snapping <- function(LBBNN,
                                           train_full,
                                           val_full,
                                           snap_tol = 0.08,
                                           delta_bic_cutoff = 2.0,
                                           prior_sd_post = 10.0,
                                           prune_readout = TRUE,
                                           eval_debias_loss = NULL,
                                           device = "cpu") {
  if (is.null(eval_debias_loss)) {
    return(invisible(NULL))
  }
  n_hid <- length(LBBNN$layers$children)
  if (n_hid < 2L) {
    return(invisible(NULL))
  }
  phase_pi <- get_rational_candidates(q_max = 4L, max_abs = 2.0, pi_mult = TRUE)
  phase_pi <- phase_pi[phase_pi$val != 0.0, , drop = FALSE]

  for (l_idx in 2:n_hid) {
    l_prev <- LBBNN$layers$children[[l_idx - 1L]]
    l_curr <- LBBNN$layers$children[[l_idx]]
    if (is.null(l_prev$act_vec) || is.null(l_curr$act_vec)) next
    trig_rows_j <- which(l_curr$act_vec %in% c("sin", "cos"))
    if (length(trig_rows_j) == 0L) next

    for (r_s in trig_rows_j) {
      if (l_idx == n_hid && sum(as.numeric(LBBNN$out_layer$alpha_active_path[, r_s]$cpu()) > 0.5) == 0L) next
      ac_s <- which(as.numeric(l_curr$alpha_active_path[r_s, ]$cpu()) > 0.5)
      if (length(ac_s) != 1L || ac_s[1] > l_prev$out_features || !identical(l_prev$act_vec[ac_s[1]], "exp")) next

      r_e <- ac_s[1]
      ac_e <- which(as.numeric(l_prev$alpha_active_path[r_e, ]$cpu()) > 0.5)
      w_e <- as.numeric(l_prev$weight_mean[r_e, ac_e]$cpu())
      w_int <- round(w_e)
      if (length(ac_e) < 1L || any(w_int == 0) || any(abs(w_e - w_int) >= 2.5 * snap_tol)) next

      k_before <- count_model_k_eff(LBBNN)
      bic_before <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_before)$bic
      saved_state <- snapshot_mpm_state(LBBNN)
      saved_s_prev <- l_prev$snapped_rationals
      saved_s_curr <- l_curr$snapped_rationals
      saved_s_out <- LBBNN$out_layer$snapped_rationals
      key_s <- paste0(r_s, "_", r_e)

      torch::with_no_grad({
        for (idx_c in seq_along(ac_e)) {
          c_e <- ac_e[idx_c]
          qv <- w_int[idx_c]
          l_prev$weight_mean[r_e, c_e]$fill_(qv)
          if (!is.null(l_prev$weight_grad_mask)) {
            l_prev$weight_grad_mask[r_e, c_e]$fill_(0.0)
          }
          l_prev$snapped_rationals[[paste0(r_e, "_", c_e)]] <- list(
            row = r_e, col = c_e,
            w_debiased = w_e[idx_c], q_val = qv,
            q_label = as.character(as.integer(qv)), delta_bic = 0.0
          )
        }
        l_prev$bias_mean[r_e]$fill_(0.0)

        b_s <- as.numeric(l_curr$bias_mean[r_s]$cpu())
        if (is.finite(b_s) && abs(b_s) > 1e-6) {
          x_raw <- train_full$x$view(c(-1, LBBNN$sizes[1]))
          h_u <- x_raw
          for (li in seq_len(l_idx - 1L)) {
            l_li <- LBBNN$layers$children[[li]]
            x_li <- if (li == 1L || !isTRUE(LBBNN$input_skip)) h_u else torch::torch_cat(c(h_u, x_raw), dim = 2L)
            h_u <- l_li(x_li, MPM = TRUE)
          }
          u_vec <- as.numeric(h_u[, r_e]$cpu())
          w_old <- as.numeric(l_curr$weight_mean[r_s, r_e]$cpu())
          u_lin <- w_old * u_vec
          gam <- 1.0 + (b_s * mean(u_lin)) / max(mean(u_lin^2), 1e-8)
          gam <- max(0.25, min(4.0, gam))
          l_curr$weight_mean[r_s, r_e]$fill_(w_old * gam)
          l_curr$bias_mean[r_s]$fill_(0.0)
          if (!is.null(l_curr$bias_grad_mask)) {
            l_curr$bias_grad_mask[r_s]$fill_(0.0)
          }
        }
        if (!is.null(l_curr$weight_grad_mask)) {
          l_curr$weight_grad_mask[r_s, r_e]$fill_(1.0)
        }
        l_curr$snapped_rationals[[key_s]] <- NULL
      })

      run_lbfgs_polish(LBBNN, eval_debias_loss, n_steps = 4L, max_iter = 25L)
      absorb_exp_biases(LBBNN)
      refit_output_ols(LBBNN, train_full)

      w_s_now <- as.numeric(l_curr$weight_mean[r_s, r_e]$cpu())
      dp <- abs(phase_pi$val - w_s_now)
      bp <- which.min(dp)
      if (length(bp) == 1L && is.finite(dp[bp]) && dp[bp] < 1.8 * snap_tol) {
        torch::with_no_grad({
          l_curr$weight_mean[r_s, r_e]$fill_(phase_pi$val[bp])
          if (!is.null(l_curr$weight_grad_mask)) {
            l_curr$weight_grad_mask[r_s, r_e]$fill_(0.0)
          }
          l_curr$snapped_rationals[[key_s]] <- list(
            row = r_s, col = r_e, w_debiased = w_s_now,
            q_val = phase_pi$val[bp], q_label = phase_pi$label[bp],
            delta_bic = 0.0
          )
        })
        refit_output_ols(LBBNN, train_full)
      }

      consolidate_and_select_nig_subspace(
        LBBNN = LBBNN, train_full = train_full, val_full = val_full,
        prior_sd = prior_sd_post, prune_readout = prune_readout
      )
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
        prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = FALSE, snap_tol = snap_tol, device = device
      )
      k_after <- count_model_k_eff(LBBNN)
      bic_after <- compute_mpm_bic(LBBNN, val_full$x, val_full$y, k_after)$bic
      if (!is.finite(bic_after) || (bic_after - bic_before) >= delta_bic_cutoff) {
        restore_mpm_state(LBBNN, saved_state)
        l_prev$snapped_rationals <- saved_s_prev
        l_curr$snapped_rationals <- saved_s_curr
        LBBNN$out_layer$snapped_rationals <- saved_s_out
        post_train_laplace(
          LBBNN = LBBNN, train_dl = train_full, val_dl = val_full,
          prior_sd = prior_sd_post, prune_readout = FALSE, delta_bic_cutoff = 0.0,
          snap_output_weights = FALSE, snap_tol = snap_tol, device = device
        )
      }
    }
  }
  invisible(NULL)
}

#' @title Build Active Unlocked MPM Parameter Map
#' @description Extracts all active, unlocked continuous weights and biases across
#'   hidden and readout layers of an \code{lbbnn_net} / \code{lbbnn_symbolic_net}
#'   alongside detached base tensors and sparse projection maps for pure functional
#'   differentiable forward evaluation.
#' @param LBBNN A trained and MPM-extracted \code{lbbnn_net} model.
#' @return A list with \code{k_free}, \code{theta_init}, \code{meta},
#'   \code{hidden}, \code{out}, and \code{device}.
#' @export
build_mpm_param_map <- function(LBBNN) {
  device <- LBBNN$device
  n_hid <- length(LBBNN$layers$children)
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])

  meta_rows <- list()
  theta_init <- numeric(0)
  next_idx <- 1L

  make_layer_spec <- function(layer, layer_idx, is_out = FALSE) {
    out_f <- as.integer(layer$out_features)
    in_f <- as.integer(layer$in_features)
    act_m <- as.matrix(layer$alpha_active_path$detach()$cpu()) > 0.5
    lam_m <- if (!is.null(layer$lambda_grad_mask)) {
      as.matrix(layer$lambda_grad_mask$detach()$cpu()) > 0.5
    } else {
      matrix(TRUE, nrow = out_f, ncol = in_f)
    }
    w_gm <- if (!is.null(layer$weight_grad_mask)) {
      as.matrix(layer$weight_grad_mask$detach()$cpu()) > 0.5
    } else {
      matrix(TRUE, nrow = out_f, ncol = in_f)
    }
    snapped_keys <- if (!is.null(layer$snapped_rationals)) names(layer$snapped_rationals) else character(0)

    b_act <- if (!is.null(layer$bias_active)) {
      as.logical(layer$bias_active)
    } else {
      rep(TRUE, out_f)
    }
    b_gm <- if (!is.null(layer$bias_grad_mask)) {
      as.numeric(layer$bias_grad_mask$detach()$cpu()) > 0.5
    } else {
      rep(TRUE, out_f)
    }
    b_inc <- if (isTRUE(layer$bias_inclusion_prob) && !is.null(layer$bias_lambda_l) && !isTRUE(layer$debias_mode)) {
      as.numeric(torch::torch_sigmoid(layer$bias_lambda_l)$detach()$cpu()) > 0.5
    } else {
      rep(TRUE, out_f)
    }
    row_active <- rowSums(act_m) > 0

    w_mat_val <- as.matrix(layer$weight_mean$detach()$cpu()) * as.matrix(layer$alpha_active_path$detach()$cpu())
    b_vec_val <- as.numeric(layer$bias_mean$detach()$cpu()) * as.numeric(b_inc)

    w_base <- w_mat_val
    b_base <- b_vec_val

    w_rows <- integer(0)
    w_cols <- integer(0)
    w_theta_idx <- integer(0)
    for (r in seq_len(out_f)) {
      for (c in seq_len(in_f)) {
        is_free_w <- act_m[r, c] && w_gm[r, c] && (is_out || lam_m[r, c]) && !(paste0(r, "_", c) %in% snapped_keys)
        if (is_free_w) {
          w_rows <- c(w_rows, r)
          w_cols <- c(w_cols, c)
          w_theta_idx <- c(w_theta_idx, next_idx)
          theta_init <<- c(theta_init, as.numeric(w_mat_val[r, c]))
          w_base[r, c] <- 0.0
          meta_rows[[length(meta_rows) + 1L]] <<- data.frame(
            layer = as.integer(layer_idx),
            kind = "weight",
            row = as.integer(r),
            col = as.integer(c),
            flat_idx = as.integer(next_idx),
            stringsAsFactors = FALSE
          )
          next_idx <<- next_idx + 1L
        }
      }
    }

    b_rows <- integer(0)
    b_theta_idx <- integer(0)
    for (r in seq_len(out_f)) {
      b_elig_row <- if (is_out) TRUE else row_active[r]
      is_free_b <- b_elig_row && isTRUE(b_act[r]) && isTRUE(b_gm[r]) && isTRUE(b_inc[r]) && !(paste0("bias_", r) %in% snapped_keys)
      if (is_free_b) {
        b_rows <- c(b_rows, r)
        b_theta_idx <- c(b_theta_idx, next_idx)
        theta_init <<- c(theta_init, as.numeric(b_vec_val[r]))
        b_base[r] <- 0.0
        meta_rows[[length(meta_rows) + 1L]] <<- data.frame(
          layer = as.integer(layer_idx),
          kind = "bias",
          row = as.integer(r),
          col = NA_integer_,
          flat_idx = as.integer(next_idx),
          stringsAsFactors = FALSE
        )
        next_idx <<- next_idx + 1L
      }
    }

    idx_w_t <- NULL
    B_w <- NULL
    if (length(w_theta_idx) > 0L) {
      idx_w_t <- torch::torch_tensor(as.integer(w_theta_idx), dtype = torch::torch_long(), device = device)
      bw_mat <- matrix(0.0, nrow = length(w_theta_idx), ncol = out_f * in_f)
      for (k in seq_along(w_theta_idx)) {
        pos <- (w_rows[k] - 1L) * in_f + w_cols[k]
        bw_mat[k, pos] <- 1.0
      }
      B_w <- torch::torch_tensor(bw_mat, dtype = torch::torch_float32(), device = device)
    }

    idx_b_t <- NULL
    B_b <- NULL
    if (length(b_theta_idx) > 0L) {
      idx_b_t <- torch::torch_tensor(as.integer(b_theta_idx), dtype = torch::torch_long(), device = device)
      bb_mat <- matrix(0.0, nrow = length(b_theta_idx), ncol = out_f)
      for (k in seq_along(b_theta_idx)) {
        bb_mat[k, b_rows[k]] <- 1.0
      }
      B_b <- torch::torch_tensor(bb_mat, dtype = torch::torch_float32(), device = device)
    }

    clog_g_diag <- list()
    if (!is_out && !is.null(layer$op_groups)) {
      for (g_idx in seq_along(layer$op_groups)) {
        grp <- layer$op_groups[[g_idx]]
        if (identical(grp$op, "clog")) {
          c_cols <- grp$clog_cols
          idx <- grp$indices
          g_vals <- vapply(seq_along(idx), function(ii) {
            if (act_m[idx[ii], c_cols[ii]]) 1.0 else 0.0
          }, numeric(1))
          clog_g_diag[[g_idx]] <- torch::torch_tensor(g_vals, dtype = torch::torch_float32(), device = device)$view(c(1L, 1L, length(idx)))
        }
      }
    }

    list(
      out_features = out_f,
      in_features = in_f,
      base_w = torch::torch_tensor(w_base, dtype = torch::torch_float32(), device = device),
      base_b = torch::torch_tensor(b_base, dtype = torch::torch_float32(), device = device),
      idx_w_t = idx_w_t,
      B_w = B_w,
      idx_b_t = idx_b_t,
      B_b = B_b,
      clog_g_diag = clog_g_diag,
      act_mask_t = layer$alpha_active_path$detach()
    )
  }

  hidden_specs <- vector("list", n_hid)
  for (l_idx in seq_len(n_hid)) {
    hidden_specs[[l_idx]] <- make_layer_spec(LBBNN$layers$children[[l_idx]], layer_idx = l_idx, is_out = FALSE)
  }
  out_spec <- make_layer_spec(LBBNN$out_layer, layer_idx = n_hid + 1L, is_out = TRUE)

  meta_df <- if (length(meta_rows) > 0L) {
    do.call(rbind, meta_rows)
  } else {
    data.frame(
      layer = integer(0), kind = character(0), row = integer(0),
      col = integer(0), flat_idx = integer(0), stringsAsFactors = FALSE
    )
  }
  rownames(meta_df) <- NULL

  list(
    k_free = length(theta_init),
    theta_init = as.numeric(theta_init),
    meta = meta_df,
    hidden = hidden_specs,
    out = out_spec,
    device = device
  )
}

#' @title Functional Differentiable Forward Pass for Fixed-Mask Symbolic MPM
#' @description Evaluates \code{LBBNN} functionally on 1D (\code{k_free}) or batched
#'   2D (\code{S x k_free}) parameter tensors without mutating module parameters,
#'   preserving clean autograd gradients with respect to \code{theta_vec}.
#' @param LBBNN A trained \code{lbbnn_net} / \code{lbbnn_symbolic_net}.
#' @param x_ten Input \code{torch_tensor} of shape \code{(n, p)}.
#' @param theta_vec Parameter \code{torch_tensor} of shape \code{(k_free)} or \code{(S, k_free)}.
#' @param param_map Object returned by \code{build_mpm_param_map(LBBNN)}.
#' @return A \code{torch_tensor} of shape \code{(n, Q)} (for 1D \code{theta_vec})
#'   or \code{(S, n, Q)} (for batched 2D \code{theta_vec}).
#' @export
forward_symbolic_mpm_functional <- function(LBBNN, x_ten, theta_vec, param_map) {
  was_1d <- is.null(theta_vec) || length(dim(theta_vec)) <= 1L
  if (is.null(theta_vec) || param_map$k_free == 0L) {
    S <- if (!is.null(theta_vec) && length(dim(theta_vec)) == 2L) as.integer(dim(theta_vec)[1]) else 1L
    theta_mat <- torch::torch_zeros(c(S, 0L), dtype = torch::torch_float32(), device = param_map$device)
  } else if (was_1d) {
    S <- 1L
    theta_mat <- theta_vec$unsqueeze(1L)
  } else {
    S <- as.integer(dim(theta_vec)[1])
    theta_mat <- theta_vec
  }

  x_in <- x_ten$view(c(-1L, as.integer(LBBNN$sizes[1])))
  n_obs <- as.integer(dim(x_in)[1])
  p_in <- as.integer(dim(x_in)[2])
  x_3d <- x_in$unsqueeze(1L)$expand(c(S, n_obs, p_in))

  build_layer_wb <- function(sp) {
    out_f <- sp$out_features
    in_f <- sp$in_features
    w_eff <- sp$base_w$unsqueeze(1L)$expand(c(S, out_f, in_f))
    if (!is.null(sp$idx_w_t) && param_map$k_free > 0L) {
      w_delta <- torch::torch_matmul(theta_mat$index_select(2L, sp$idx_w_t), sp$B_w)$view(c(S, out_f, in_f))
      w_eff <- w_eff + w_delta
    }
    b_eff <- sp$base_b$unsqueeze(1L)$unsqueeze(2L)$expand(c(S, 1L, out_f))
    if (!is.null(sp$idx_b_t) && param_map$k_free > 0L) {
      b_delta <- torch::torch_matmul(theta_mat$index_select(2L, sp$idx_b_t), sp$B_b)$unsqueeze(2L)
      b_eff <- b_eff + b_delta
    }
    list(w = w_eff, b = b_eff)
  }

  n_hid <- length(LBBNN$layers$children)
  h <- NULL
  for (l_idx in seq_len(n_hid)) {
    l <- LBBNN$layers$children[[l_idx]]
    sp <- param_map$hidden[[l_idx]]
    h_in <- if (l_idx == 1L) {
      x_3d
    } else if (isTRUE(LBBNN$input_skip)) {
      torch::torch_cat(list(h, x_3d), dim = 3L)
    } else {
      h
    }
    wb <- build_layer_wb(sp)

    if (isTRUE(LBBNN$is_symbolic) && !is.null(l$op_groups)) {
      out_chunks <- vector("list", length(l$op_groups))
      for (g_idx in seq_along(l$op_groups)) {
        grp <- l$op_groups[[g_idx]]
        op_spec <- get_symbolic_op(grp$op)
        if (identical(op_spec$type, "clog")) {
          x_pos <- h_in$index_select(3L, grp$clog_cols_t)
          log_x <- clog(x_pos, eps = l$eps)
          out_chunks[[g_idx]] <- log_x * sp$clog_g_diag[[g_idx]]
        } else if (identical(op_spec$type, "logic")) {
          idx_t <- grp$idx_t
          g_sub <- sp$act_mask_t$index_select(1L, idx_t)
          w_sub <- wb$w$index_select(2L, idx_t)
          s_list <- vector("list", S)
          for (s in seq_len(S)) {
            s_list[[s]] <- op_spec$forward(
              h_in[s, , ], weight = w_sub[s, , ], gate = g_sub, MPM = TRUE,
              tau_L = l$tau_logic, mode = l$logic_mode, eps = l$eps
            )
          }
          out_chunks[[g_idx]] <- torch::torch_stack(s_list, dim = 1L)
        } else {
          idx_t <- grp$idx_t
          w_sub <- wb$w$index_select(2L, idx_t)
          b_sub <- wb$b$index_select(3L, idx_t)
          z_sub <- torch::torch_matmul(h_in, w_sub$transpose(2L, 3L)) + b_sub
          out_chunks[[g_idx]] <- op_spec$forward(z_sub, eps = l$eps)
        }
      }
      h <- if (length(out_chunks) == 1L) out_chunks[[1L]] else torch::torch_cat(out_chunks, dim = 3L)
    } else {
      z_lin <- torch::torch_matmul(h_in, wb$w$transpose(2L, 3L)) + wb$b
      h <- LBBNN$act(z_lin)
    }
  }

  h_out_in <- if (isTRUE(LBBNN$input_skip)) {
    if (n_hid == 0L) x_3d else torch::torch_cat(list(h, x_3d), dim = 3L)
  } else {
    h
  }
  wb_out <- build_layer_wb(param_map$out)
  out <- torch::torch_matmul(h_out_in, wb_out$w$transpose(2L, 3L)) + wb_out$b
  if (!isTRUE(LBBNN$raw_output)) {
    out <- LBBNN$out(out)
  }
  if (was_1d) {
    return(out$squeeze(1L))
  }
  out
}

#' @title Full-Covariance Cholesky Weight-Only Variational Post-Training
#' @description Fits a full-covariance Gaussian variational posterior
#'   \eqn{\mathcal{N}(\bm{\mu}, \bm{L}\bm{L}^\top)} over all active, unlocked
#'   continuous weights and biases across hidden and readout layers paired with
#'   exact coordinate-ascent inverse-Gamma noise posteriors
#'   \eqn{\prod_{r=1}^Q \mathrm{InvGamma}(\sigma_{\epsilon,r}^2; a_r, b_r)}
#'   under the exact Phase I/II prior (\eqn{\mathcal{N}(\bm{0}, \sigma_w^2 \bm{I})},
#'   Jeffreys \eqn{p(\sigma_{\epsilon,r}^2) \propto 1/\sigma_{\epsilon,r}^2}).
#' @param LBBNN A pruned and optionally snapped \code{lbbnn_net} model.
#' @param train_dl Training dataloader or list with \code{x} and \code{y}.
#' @param prior_sd Numeric prior slab standard deviation (default \code{5.0}).
#' @param steps Integer number of Adam VI steps (default \code{400L}).
#' @param mc_draws Integer number of antithetic Monte Carlo draws per step (default \code{32L}).
#' @param lr Initial Adam learning rate in preconditioned coordinates (default \code{0.01}).
#' @param device Compute device (default \code{"cpu"}).
#' @param diagonal_only Logical; if \code{TRUE}, restricts the variational
#'   covariance factor to its diagonal (mean-field Gaussian VI; default \code{FALSE}).
#' @return Invisibly returns the fitted posterior list stored at
#'   \code{LBBNN$fullcov_vi_posterior}.
#' @export
post_train_fullcov_vi <- function(LBBNN,
                                  train_dl,
                                  prior_sd = 5.0,
                                  steps = 300L,
                                  mc_draws = 24L,
                                  lr = 0.01,
                                  device = "cpu",
                                  diagonal_only = FALSE) {
  t_start_vi <- proc.time()[[3]]
  train_full <- extract_dl_tensors(train_dl, device = device)
  x_t <- train_full$x$to(dtype = torch::torch_float32(), device = device)
  n_obs <- as.integer(dim(x_t)[1])
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  y_t <- train_full$y$to(dtype = torch::torch_float32(), device = device)$view(c(n_obs, q_out))$unsqueeze(1L)

  pmap <- build_mpm_param_map(LBBNN)
  k_free <- as.integer(pmap$k_free)
  prior_sd <- as.numeric(prior_sd)
  prior_var <- prior_sd^2
  sse_floor <- 1e-12 * n_obs
  method_lbl <- if (isTRUE(diagonal_only)) "meanfield_vi" else "fullcov_vi"
  is_bin <- identical(LBBNN$problem_type, "binary classification")

  make_gaussian_sampler <- function(mu_v, L_m, ig_a, ig_b) {
    force(mu_v); force(L_m); force(ig_a); force(ig_b); force(k_free); force(q_out); force(is_bin)
    function(n_draws = 2000L) {
      n_draws <- as.integer(n_draws)
      th <- if (k_free == 0L) {
        matrix(numeric(0), nrow = n_draws, ncol = 0L)
      } else {
        mu_mat <- matrix(mu_v, nrow = n_draws, ncol = k_free, byrow = TRUE)
        xi_mat <- matrix(stats::rnorm(n_draws * k_free), nrow = n_draws, ncol = k_free)
        mu_mat + xi_mat %*% t(L_m)
      }
      if (isTRUE(is_bin)) {
        sig2 <- matrix(NA_real_, nrow = n_draws, ncol = q_out)
      } else {
        sig2 <- matrix(0.0, nrow = n_draws, ncol = q_out)
        for (r in seq_len(q_out)) {
          sig2[, r] <- 1.0 / pmax(stats::rgamma(n_draws, shape = ig_a[r], rate = ig_b[r]), 1e-24)
        }
      }
      list(theta = th, sigma2 = sig2)
    }
  }

  if (k_free == 0L) {
    if (isTRUE(is_bin)) {
      ig_a <- rep(NA_real_, q_out)
      ig_b <- rep(NA_real_, q_out)
    } else {
      torch::with_no_grad({
        preds_0 <- forward_symbolic_mpm_functional(LBBNN, x_t, NULL, pmap)$view(c(1L, n_obs, q_out))
        sse_0 <- torch::torch_clamp(torch::torch_sum((preds_0 - y_t)^2, dim = 2L)$squeeze(1L), min = sse_floor)
        sse_num <- as.numeric(sse_0$cpu())
      })
      ig_a <- rep(0.5 * n_obs, q_out)
      ig_b <- 0.5 * sse_num
    }
    post <- list(
      method = method_lbl,
      mu = numeric(0),
      L = matrix(numeric(0), nrow = 0L, ncol = 0L),
      Sigma = matrix(numeric(0), nrow = 0L, ncol = 0L),
      invgamma_a = ig_a,
      invgamma_b = ig_b,
      param_map = pmap,
      prior_sd = prior_sd,
      elbo_history = numeric(0),
      k_free = 0L,
      fit_sec = as.numeric(proc.time()[[3]] - t_start_vi),
      sample_fn = make_gaussian_sampler(numeric(0), matrix(numeric(0), 0L, 0L), ig_a, ig_b)
    )
    if (!isTRUE(diagonal_only)) LBBNN$fullcov_vi_posterior <- post
    LBBNN$conditional_posterior <- post
    return(invisible(post))
  }

  # Invertible diagonal Gauss-Newton / Fisher preconditioning (exact same N(mu, L L^T) family)
  theta_map_num <- pmap$theta_init
  torch::with_no_grad({
    theta_map_t <- torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device)
    f0 <- forward_symbolic_mpm_functional(LBBNN, x_t, theta_map_t, pmap)$view(c(1L, n_obs, q_out))
    if (isTRUE(is_bin)) {
      p0_num <- pmin(pmax(as.numeric(f0$squeeze()$cpu()), 1e-4), 1.0 - 1e-4)
      w_fish_inv <- 1.0 / pmax(p0_num * (1.0 - p0_num), 1e-4)
    } else {
      sse0 <- torch::torch_clamp(torch::torch_sum((f0 - y_t)^2, dim = 2L)$squeeze(1L), min = sse_floor)
      tau0_num <- n_obs / as.numeric(sse0$cpu())
    }

    deltas <- 1e-3 * pmax(1.0, abs(theta_map_num))
    pert_mat <- matrix(theta_map_num, nrow = 2L * k_free, ncol = k_free, byrow = TRUE)
    for (j in seq_len(k_free)) {
      pert_mat[2L * j - 1L, j] <- theta_map_num[j] + deltas[j]
      pert_mat[2L * j, j] <- theta_map_num[j] - deltas[j]
    }
    pert_t <- torch::torch_tensor(pert_mat, dtype = torch::torch_float32(), device = device)
    f_pert <- forward_symbolic_mpm_functional(LBBNN, x_t, pert_t, pmap)
    h_diag <- numeric(k_free)
    for (j in seq_len(k_free)) {
      df_j <- (f_pert$narrow(1L, 2L * j - 1L, 1L) - f_pert$narrow(1L, 2L * j, 1L)) / (2.0 * deltas[j])
      if (isTRUE(is_bin)) {
        df_num <- as.numeric(df_j$squeeze()$cpu())
        h_diag[j] <- sum((df_num^2) * w_fish_inv) + 1.0 / prior_var
      } else {
        j_sq_r <- as.numeric(torch::torch_sum(df_j^2, dim = 2L)$squeeze(1L)$cpu())
        h_diag[j] <- sum(tau0_num * j_sq_r) + 1.0 / prior_var
      }
      if (!is.finite(h_diag[j]) || h_diag[j] <= 0.0) h_diag[j] <- 1.0 / prior_var
    }
    d_scale <- pmin(pmax(1.0 / sqrt(h_diag), 1e-5), 1.0)
    d_scale_t <- torch::torch_tensor(d_scale, dtype = torch::torch_float32(), device = device)
  })

  # Raw Cholesky parameters in D-scaled coordinates
  mu_z <- torch::torch_zeros(k_free, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
  init_z_diag <- 0.5
  rho0 <- log(exp(max(init_z_diag - 1e-6, 1e-6)) - 1.0)
  L_z_init <- diag(rep(rho0, k_free), nrow = k_free, ncol = k_free)
  L_z_raw <- torch::torch_tensor(L_z_init, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)

  tril_strict <- if (isTRUE(diagonal_only)) {
    torch::torch_zeros(c(k_free, k_free), dtype = torch::torch_float32(), device = device)
  } else {
    torch::torch_tril(
      torch::torch_ones(c(k_free, k_free), dtype = torch::torch_float32(), device = device),
      diagonal = -1L
    )
  }

  n_half <- max(1L, as.integer(floor(mc_draws / 2L)))
  steps <- max(1L, as.integer(steps))

  opt <- torch::optim_adam(
    params = list(
      list(params = list(mu_z), lr = lr),
      list(params = list(L_z_raw), lr = 3.0 * lr)
    )
  )

  elbo_history <- rep(NA_real_, steps)
  best_mu_num <- theta_map_num
  best_L_num <- diag(d_scale * init_z_diag, nrow = k_free, ncol = k_free)

  build_mu_L <- function() {
    mu_vec <- theta_map_t + d_scale_t * mu_z
    L_z_diag <- torch::nnf_softplus(torch::torch_diag(L_z_raw)) + 1e-6
    L_z <- L_z_raw * tril_strict + torch::torch_diag(L_z_diag)
    L_mat <- d_scale_t$unsqueeze(2L) * L_z
    L_diag <- d_scale_t * L_z_diag
    list(mu = mu_vec, L = L_mat, L_diag = L_diag)
  }

  for (st in seq_len(steps)) {
    cos_mult <- if (steps > 1L) 0.5 * (1.0 + cos(pi * (st - 1L) / (steps - 1L))) else 1.0
    opt$param_groups[[1]]$lr <- lr * (0.1 + 0.9 * cos_mult)
    opt$param_groups[[2]]$lr <- (3.0 * lr) * (0.1 + 0.9 * cos_mult)

    ql <- build_mu_L()
    xi_half <- torch::torch_randn(c(n_half, k_free), dtype = torch::torch_float32(), device = device)
    xi <- torch::torch_cat(list(xi_half, -xi_half), dim = 1L)
    theta_s <- ql$mu$unsqueeze(1L) + torch::torch_matmul(xi, ql$L$t())

    preds <- forward_symbolic_mpm_functional(LBBNN, x_t, theta_s, pmap)
    kl_q <- 0.5 * (
      (torch::torch_sum(ql$L^2) + torch::torch_sum(ql$mu^2)) / prior_var -
        k_free +
        k_free * log(prior_var) -
        2.0 * torch::torch_sum(torch::torch_log(ql$L_diag))
    )

    if (isTRUE(is_bin)) {
      p_s <- torch::torch_clamp(preds, min = 1e-6, max = 1.0 - 1e-6)
      bce_per_draw <- torch::torch_sum(-y_t * torch::torch_log(p_s) - (1.0 - y_t) * torch::torch_log(1.0 - p_s), dim = 2L)
      nll_hat <- torch::torch_mean(bce_per_draw)
      loss <- nll_hat + kl_q
      elbo_val <- as.numeric((-nll_hat$detach() - kl_q$detach())$cpu())
    } else {
      sse_hat <- torch::torch_mean(torch::torch_sum((preds - y_t)^2, dim = 2L), dim = 1L)
      sse_det <- torch::torch_clamp(sse_hat$detach(), min = sse_floor)
      tau_r_t <- n_obs / sse_det
      loss <- 0.5 * torch::torch_sum(tau_r_t * sse_hat) + kl_q
      elbo_val <- as.numeric((-0.5 * torch::torch_sum(n_obs * torch::torch_log(2.0 * pi * sse_det / n_obs) + n_obs) - kl_q$detach())$cpu())
    }

    if (is.finite(as.numeric(loss$detach()$cpu())) && is.finite(elbo_val)) {
      elbo_history[st] <- elbo_val
      opt$zero_grad()
      loss$backward()
      torch::nn_utils_clip_grad_norm_(list(mu_z, L_z_raw), max_norm = 5.0)
      opt$step()

      torch::with_no_grad({
        ql_now <- build_mu_L()
        mu_chk <- as.numeric(ql_now$mu$cpu())
        L_chk <- as.matrix(ql_now$L$cpu())
        if (all(is.finite(mu_chk)) && all(is.finite(L_chk))) {
          best_mu_num <- mu_chk
          best_L_num <- L_chk
        }
      })
    } else {
      torch::with_no_grad({
        opt$zero_grad()
      })
    }
  }

  best_L_num[upper.tri(best_L_num)] <- 0.0
  if (isTRUE(diagonal_only)) {
    best_L_num[lower.tri(best_L_num)] <- 0.0
  }
  best_Sigma_num <- best_L_num %*% t(best_L_num)
  best_Sigma_num <- 0.5 * (best_Sigma_num + t(best_Sigma_num))

  # Final exact CAVI noise posterior refresh (regression only)
  if (isTRUE(is_bin)) {
    invgamma_a <- rep(NA_real_, q_out)
    invgamma_b <- rep(NA_real_, q_out)
  } else {
    n_half_final <- max(32L, n_half)
    torch::with_no_grad({
      mu_fin_t <- torch::torch_tensor(best_mu_num, dtype = torch::torch_float32(), device = device)
      L_fin_t <- torch::torch_tensor(best_L_num, dtype = torch::torch_float32(), device = device)
      xi_h <- torch::torch_randn(c(n_half_final, k_free), dtype = torch::torch_float32(), device = device)
      xi_f <- torch::torch_cat(list(xi_h, -xi_h), dim = 1L)
      theta_f <- mu_fin_t$unsqueeze(1L) + torch::torch_matmul(xi_f, L_fin_t$t())
      preds_f <- forward_symbolic_mpm_functional(LBBNN, x_t, theta_f, pmap)
      sse_f <- torch::torch_mean(torch::torch_sum((preds_f - y_t)^2, dim = 2L), dim = 1L)
      sse_f_clamped <- torch::torch_clamp(sse_f, min = sse_floor)
      invgamma_b <- 0.5 * as.numeric(sse_f_clamped$cpu())
    })
    invgamma_a <- rep(0.5 * n_obs, q_out)
  }

  post <- list(
    method = method_lbl,
    mu = best_mu_num,
    L = best_L_num,
    Sigma = best_Sigma_num,
    invgamma_a = invgamma_a,
    invgamma_b = invgamma_b,
    param_map = pmap,
    prior_sd = prior_sd,
    elbo_history = elbo_history,
    k_free = k_free,
    fit_sec = as.numeric(proc.time()[[3]] - t_start_vi),
    sample_fn = make_gaussian_sampler(best_mu_num, best_L_num, invgamma_a, invgamma_b)
  )
  if (!isTRUE(diagonal_only)) {
    LBBNN$fullcov_vi_posterior <- post
  }
  LBBNN$conditional_posterior <- post
  invisible(post)
}

#' @title Modular Conditional Posterior Dispatcher (Stage II-b)
#' @description Fits a conditional posterior over all active, unlocked continuous
#'   parameters \eqn{\bm{\theta}_{\mathcal{M}^*} \in \mathbb{R}^{k_{\text{free}}}}
#'   under the exact shared Phase I/II prior (\eqn{\mathcal{N}(\bm{0}, \sigma_w^2 \bm{I})},
#'   Jeffreys \eqn{p(\sigma_{\epsilon,r}^2) \propto 1/\sigma_{\epsilon,r}^2}) strictly
#'   within the locked pruned and Farey-snapped graph \eqn{\mathcal{M}^* \subseteq \mathcal{M}_{\text{MPM}}}.
#' @param LBBNN A Stage II-a pruned and optionally snapped \code{lbbnn_net} model.
#' @param train_dl Training dataloader or list with \code{x} and \code{y}.
#' @param method Character posterior approximation backend: \code{"fullcov_vi"} (default),
#'   \code{"meanfield_vi"}, \code{"full_laplace"}, \code{"mnf"}, \code{"readout_laplace"},
#'   or \code{"none"}.
#' @param prior_sd Numeric prior slab standard deviation (default \code{5.0}).
#' @param steps Integer number of optimization steps for VI/MNF backends (default \code{300L}).
#' @param mc_draws Integer number of antithetic Monte Carlo draws per step (default \code{24L}).
#' @param lr Numeric initial Adam learning rate for VI/MNF backends (default \code{0.01}).
#' @param device Compute device (default \code{"cpu"}).
#' @param ... Optional extra arguments (reserved for future backend extensions).
#' @return Invisibly returns the standardized posterior list stored at
#'   \code{LBBNN$conditional_posterior}.
#' @export
post_train_conditional_posterior <- function(LBBNN,
                                             train_dl,
                                             method = c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace", "none"),
                                             prior_sd = 5.0,
                                             steps = 300L,
                                             mc_draws = 24L,
                                             lr = 0.01,
                                             device = "cpu",
                                             ...) {
  method <- match.arg(method)
  t_start_cp <- proc.time()[[3]]
  prior_sd <- as.numeric(prior_sd)
  prior_var <- prior_sd^2

  if (identical(method, "fullcov_vi")) {
    return(post_train_fullcov_vi(
      LBBNN = LBBNN, train_dl = train_dl, prior_sd = prior_sd,
      steps = steps, mc_draws = mc_draws, lr = lr, device = device,
      diagonal_only = FALSE
    ))
  }
  if (identical(method, "meanfield_vi")) {
    return(post_train_fullcov_vi(
      LBBNN = LBBNN, train_dl = train_dl, prior_sd = prior_sd,
      steps = steps, mc_draws = mc_draws, lr = lr, device = device,
      diagonal_only = TRUE
    ))
  }

  train_full <- extract_dl_tensors(train_dl, device = device)
  x_t <- train_full$x$to(dtype = torch::torch_float32(), device = device)
  n_obs <- as.integer(dim(x_t)[1])
  q_out <- as.integer(LBBNN$sizes[length(LBBNN$sizes)])
  y_t <- train_full$y$to(dtype = torch::torch_float32(), device = device)$view(c(n_obs, q_out))$unsqueeze(1L)
  sse_floor <- 1e-12 * n_obs

  pmap <- build_mpm_param_map(LBBNN)
  k_free <- as.integer(pmap$k_free)
  theta_map_num <- pmap$theta_init

  if (identical(method, "none")) {
    is_bin_cp <- identical(LBBNN$problem_type, "binary classification")
    if (isTRUE(is_bin_cp)) {
      ig_a <- rep(NA_real_, q_out)
      ig_b <- rep(NA_real_, q_out)
    } else {
      torch::with_no_grad({
        th_t <- if (k_free > 0L) torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device) else NULL
        preds_0 <- forward_symbolic_mpm_functional(LBBNN, x_t, th_t, pmap)$view(c(1L, n_obs, q_out))
        sse_0 <- torch::torch_clamp(torch::torch_sum((preds_0 - y_t)^2, dim = 2L)$squeeze(1L), min = sse_floor)
        sse_num <- as.numeric(sse_0$cpu())
      })
      ig_a <- rep(0.5 * n_obs, q_out)
      ig_b <- 0.5 * sse_num
    }
    sample_none <- function(n_draws = 2000L) {
      n_draws <- as.integer(n_draws)
      th <- if (k_free == 0L) {
        matrix(numeric(0), nrow = n_draws, ncol = 0L)
      } else {
        matrix(theta_map_num, nrow = n_draws, ncol = k_free, byrow = TRUE)
      }
      if (isTRUE(is_bin_cp)) {
        sig2 <- matrix(NA_real_, nrow = n_draws, ncol = q_out)
      } else {
        sig2 <- matrix(0.0, nrow = n_draws, ncol = q_out)
        for (r in seq_len(q_out)) {
          sig2[, r] <- 1.0 / pmax(stats::rgamma(n_draws, shape = ig_a[r], rate = ig_b[r]), 1e-24)
        }
      }
      list(theta = th, sigma2 = sig2)
    }
    post <- list(
      method = "none",
      mu = theta_map_num,
      param_map = pmap,
      k_free = k_free,
      invgamma_a = ig_a,
      invgamma_b = ig_b,
      prior_sd = prior_sd,
      fit_sec = as.numeric(proc.time()[[3]] - t_start_cp),
      sample_fn = sample_none
    )
    LBBNN$conditional_posterior <- post
    return(invisible(post))
  }

  if (identical(method, "readout_laplace")) {
    if (is.null(LBBNN$readout_posterior) || is.null(LBBNN$readout_posterior$cov_info)) {
      post_train_laplace(
        LBBNN = LBBNN, train_dl = train_full, val_dl = train_full,
        prior_sd = prior_sd, prune_readout = FALSE, delta_bic_cutoff = 0.0,
        snap_output_weights = FALSE, device = device
      )
    }
    rp <- LBBNN$readout_posterior
    cov_info <- rp$cov_info
    n_hid <- length(LBBNN$layers$children)
    out_layer_idx <- n_hid + 1L
    meta <- pmap$meta
    ig_a <- numeric(q_out)
    ig_b <- numeric(q_out)
    ro_specs <- vector("list", q_out)

    for (r in seq_len(q_out)) {
      ci <- cov_info[[r]]
      ig_a[r] <- 0.5 * ci$df
      ig_b[r] <- 0.5 * ci$df * ci$sigma2_hat
      beta_hat <- as.numeric(ci$beta)
      V_mat <- 0.5 * (ci$V_mat + t(ci$V_mat))
      ee_v <- eigen(V_mat, symmetric = TRUE)
      V_chol <- t(ee_v$vectors %*% diag(sqrt(pmax(ee_v$values, 1e-18)), nrow = length(beta_hat), ncol = length(beta_hat)) %*% t(ee_v$vectors))
      V_chol <- t(tryCatch(chol(V_mat + diag(1e-18, nrow(V_mat))), error = function(e) ee_v$vectors %*% diag(sqrt(pmax(ee_v$values, 1e-18)), nrow(V_mat), ncol(V_mat))))

      # Map columns of ci$beta into pmap$meta flat_idx
      fi_map <- integer(length(beta_hat))
      pos <- 1L
      if (isTRUE(ci$use_int)) {
        idx_b <- which(meta$layer == out_layer_idx & meta$kind == "bias" & meta$row == r)
        fi_map[pos] <- if (length(idx_b) == 1L) meta$flat_idx[idx_b] else NA_integer_
        pos <- pos + 1L
      }
      if (length(ci$act_cols) > 0L) {
        for (c_in in ci$act_cols) {
          idx_w <- which(meta$layer == out_layer_idx & meta$kind == "weight" & meta$row == r & meta$col == c_in)
          fi_map[pos] <- if (length(idx_w) == 1L) meta$flat_idx[idx_w] else NA_integer_
          pos <- pos + 1L
        }
      }
      ro_specs[[r]] <- list(beta = beta_hat, V_mat = V_mat, df = ci$df, s2 = ci$sigma2_hat, fi_map = fi_map)
    }

    sample_ro <- function(n_draws = 2000L) {
      n_draws <- as.integer(n_draws)
      th <- if (k_free == 0L) {
        matrix(numeric(0), nrow = n_draws, ncol = 0L)
      } else {
        matrix(theta_map_num, nrow = n_draws, ncol = k_free, byrow = TRUE)
      }
      sig2 <- matrix(0.0, nrow = n_draws, ncol = q_out)
      for (r in seq_len(q_out)) {
        sp_r <- ro_specs[[r]]
        s2_draw <- 1.0 / pmax(stats::rgamma(n_draws, shape = ig_a[r], rate = ig_b[r]), 1e-24)
        sig2[, r] <- s2_draw
        p_r <- length(sp_r$beta)
        if (k_free > 0L && p_r > 0L) {
          ee <- eigen(sp_r$V_mat, symmetric = TRUE)
          root_v <- ee$vectors %*% diag(sqrt(pmax(ee$values, 0.0)), nrow = p_r, ncol = p_r) %*% t(ee$vectors)
          z_m <- matrix(stats::rnorm(n_draws * p_r), nrow = n_draws, ncol = p_r)
          b_draws <- matrix(sp_r$beta, nrow = n_draws, ncol = p_r, byrow = TRUE) + (z_m %*% root_v) * sqrt(s2_draw)
          valid <- !is.na(sp_r$fi_map)
          if (any(valid)) {
            th[, sp_r$fi_map[valid]] <- b_draws[, valid, drop = FALSE]
          }
        }
      }
      list(theta = th, sigma2 = sig2)
    }

    post <- list(
      method = "readout_laplace",
      mu = theta_map_num,
      param_map = pmap,
      k_free = k_free,
      invgamma_a = ig_a,
      invgamma_b = ig_b,
      prior_sd = prior_sd,
      fit_sec = as.numeric(proc.time()[[3]] - t_start_cp),
      sample_fn = sample_ro
    )
    LBBNN$conditional_posterior <- post
    return(invisible(post))
  }

  # Handle k_free == 0 cleanly for full_laplace / mnf
  if (k_free == 0L) {
    return(post_train_conditional_posterior(
      LBBNN = LBBNN, train_dl = train_full, method = "none",
      prior_sd = prior_sd, device = device
    ))
  }

  if (identical(method, "full_laplace")) {
    torch::with_no_grad({
      th0_t <- torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device)
      f0 <- forward_symbolic_mpm_functional(LBBNN, x_t, th0_t, pmap)$view(c(1L, n_obs, q_out))
      sse0 <- torch::torch_clamp(torch::torch_sum((f0 - y_t)^2, dim = 2L)$squeeze(1L), min = sse_floor)
      tau0_num <- n_obs / as.numeric(sse0$cpu())
      tau0_t <- torch::torch_tensor(tau0_num, dtype = torch::torch_float32(), device = device)
    })

    theta_h <- torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
    f_h <- forward_symbolic_mpm_functional(LBBNN, x_t, theta_h, pmap)$view(c(1L, n_obs, q_out))
    sse_h <- torch::torch_sum((f_h - y_t)^2, dim = 2L)$squeeze(1L)
    nlp <- 0.5 * torch::torch_sum(tau0_t * sse_h) + (0.5 / prior_var) * torch::torch_sum(theta_h^2)
    g_vec <- torch::autograd_grad(nlp, theta_h, create_graph = TRUE)[[1L]]

    H_mat <- matrix(0.0, nrow = k_free, ncol = k_free)
    for (j in seq_len(k_free)) {
      hj_t <- torch::autograd_grad(
        g_vec[j], theta_h,
        retain_graph = (j < k_free),
        allow_unused = TRUE
      )[[1L]]
      if (!is.null(hj_t)) {
        col_j <- as.numeric(hj_t$detach()$cpu())
        col_j[!is.finite(col_j)] <- 0.0
        H_mat[j, ] <- col_j
      } else {
        H_mat[j, j] <- 1.0 / prior_var
      }
    }
    H_mat <- 0.5 * (H_mat + t(H_mat))
    ee_h <- eigen(H_mat, symmetric = TRUE)
    eig_floor <- max(1e-6, 1.0 / prior_var)
    min_hessian_eig <- as.numeric(min(ee_h$values))
    hessian_jitter_used <- isTRUE(any(!is.finite(ee_h$values)) || any(ee_h$values < eig_floor))
    eig_vals <- ifelse(is.finite(ee_h$values), pmax(ee_h$values, eig_floor), eig_floor)
    Sigma_num <- ee_h$vectors %*% diag(1.0 / eig_vals, nrow = k_free, ncol = k_free) %*% t(ee_h$vectors)
    Sigma_num <- 0.5 * (Sigma_num + t(Sigma_num))
    L_num <- tryCatch({
      L_tmp <- t(chol(Sigma_num))
      L_tmp[upper.tri(L_tmp)] <- 0.0
      L_tmp
    }, error = function(e1) {
      hessian_jitter_used <<- TRUE
      tryCatch({
        L_tmp <- t(chol(Sigma_num + diag(1e-8, nrow = k_free, ncol = k_free)))
        L_tmp[upper.tri(L_tmp)] <- 0.0
        L_tmp
      }, error = function(e2) {
        ee_h$vectors %*% diag(1.0 / sqrt(eig_vals), nrow = k_free, ncol = k_free)
      })
    })

    # Refresh exact CAVI (invgamma_a, invgamma_b) under fitted N(theta_map, Sigma_num)
    torch::with_no_grad({
      mu_fin_t <- torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device)
      L_fin_t <- torch::torch_tensor(L_num, dtype = torch::torch_float32(), device = device)
      xi_h <- torch::torch_randn(c(32L, k_free), dtype = torch::torch_float32(), device = device)
      xi_f <- torch::torch_cat(list(xi_h, -xi_h), dim = 1L)
      theta_f <- mu_fin_t$unsqueeze(1L) + torch::torch_matmul(xi_f, L_fin_t$t())
      preds_f <- forward_symbolic_mpm_functional(LBBNN, x_t, theta_f, pmap)
      sse_f <- torch::torch_mean(torch::torch_sum((preds_f - y_t)^2, dim = 2L), dim = 1L)
      sse_f_clamped <- torch::torch_clamp(sse_f, min = sse_floor)
      ig_b <- 0.5 * as.numeric(sse_f_clamped$cpu())
    })
    ig_a <- rep(0.5 * n_obs, q_out)

    sample_lap <- function(n_draws = 2000L) {
      n_draws <- as.integer(n_draws)
      mu_mat <- matrix(theta_map_num, nrow = n_draws, ncol = k_free, byrow = TRUE)
      xi_mat <- matrix(stats::rnorm(n_draws * k_free), nrow = n_draws, ncol = k_free)
      th <- mu_mat + xi_mat %*% t(L_num)
      sig2 <- matrix(0.0, nrow = n_draws, ncol = q_out)
      for (r in seq_len(q_out)) {
        sig2[, r] <- 1.0 / pmax(stats::rgamma(n_draws, shape = ig_a[r], rate = ig_b[r]), 1e-24)
      }
      list(theta = th, sigma2 = sig2)
    }

    post <- list(
      method = "full_laplace",
      mu = theta_map_num,
      L = L_num,
      Sigma = Sigma_num,
      H = H_mat,
      min_hessian_eig = min_hessian_eig,
      hessian_jitter_used = hessian_jitter_used,
      invgamma_a = ig_a,
      invgamma_b = ig_b,
      param_map = pmap,
      k_free = k_free,
      prior_sd = prior_sd,
      fit_sec = as.numeric(proc.time()[[3]] - t_start_cp),
      sample_fn = sample_lap
    )
    LBBNN$conditional_posterior <- post
    return(invisible(post))
  }

  # Method "mnf": joint invertible flow over all k_free unlocked parameters + exact CAVI sigma^2
  torch::with_no_grad({
    th0_t <- torch::torch_tensor(theta_map_num, dtype = torch::torch_float32(), device = device)
    f0 <- forward_symbolic_mpm_functional(LBBNN, x_t, th0_t, pmap)$view(c(1L, n_obs, q_out))
    sse0 <- torch::torch_clamp(torch::torch_sum((f0 - y_t)^2, dim = 2L)$squeeze(1L), min = sse_floor)
    tau0_num <- n_obs / as.numeric(sse0$cpu())

    deltas <- 1e-3 * pmax(1.0, abs(theta_map_num))
    pert_mat <- matrix(theta_map_num, nrow = 2L * k_free, ncol = k_free, byrow = TRUE)
    for (j in seq_len(k_free)) {
      pert_mat[2L * j - 1L, j] <- theta_map_num[j] + deltas[j]
      pert_mat[2L * j, j] <- theta_map_num[j] - deltas[j]
    }
    pert_t <- torch::torch_tensor(pert_mat, dtype = torch::torch_float32(), device = device)
    f_pert <- forward_symbolic_mpm_functional(LBBNN, x_t, pert_t, pmap)
    h_diag <- numeric(k_free)
    for (j in seq_len(k_free)) {
      df_j <- (f_pert$narrow(1L, 2L * j - 1L, 1L) - f_pert$narrow(1L, 2L * j, 1L)) / (2.0 * deltas[j])
      j_sq_r <- as.numeric(torch::torch_sum(df_j^2, dim = 2L)$squeeze(1L)$cpu())
      h_diag[j] <- sum(tau0_num * j_sq_r) + 1.0 / prior_var
      if (!is.finite(h_diag[j]) || h_diag[j] <= 0.0) h_diag[j] <- 1.0 / prior_var
    }
    d_scale <- pmin(pmax(1.0 / sqrt(h_diag), 1e-5), 1.0)
    d_scale_t <- torch::torch_tensor(d_scale, dtype = torch::torch_float32(), device = device)
  })

  mu_z <- torch::torch_zeros(k_free, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
  init_s_z <- 0.5
  rho0_mnf <- log(exp(max(init_s_z - 1e-6, 1e-6)) - 1.0)
  rho_z <- torch::torch_full(k_free, rho0_mnf, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
  flow_params <- list(mu_z, rho_z)

  if (k_free == 1L) {
    ash_a_raw <- torch::torch_tensor(log(exp(0.9) - 1.0), dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
    ash_b <- torch::torch_tensor(0.0, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
    flow_params <- c(flow_params, list(ash_a_raw, ash_b))
    flow_transform <- function(z) {
      a_pos <- torch::nnf_softplus(ash_a_raw) + 0.1
      arg <- a_pos * torch::torch_asinh(z) + ash_b
      u <- torch::torch_sinh(arg)
      s_z <- torch::nnf_softplus(rho_z) + 1e-6
      th <- th0_t$unsqueeze(1L) + d_scale_t$unsqueeze(1L) * (mu_z$unsqueeze(1L) + s_z$unsqueeze(1L) * u)
      ldj <- torch::torch_sum(
        torch::torch_log(d_scale_t * s_z * a_pos) +
          torch::torch_log(torch::torch_cosh(arg)) -
          0.5 * torch::torch_log(1.0 + z^2),
        dim = 2L
      )
      list(theta = th, log_det_j = ldj)
    }
  } else {
    h_flow <- 16L
    mask_1 <- as.numeric((seq_len(k_free) %% 2L) == 1L)
    masks_list <- list(
      torch::torch_tensor(mask_1, dtype = torch::torch_float32(), device = device),
      torch::torch_tensor(1.0 - mask_1, dtype = torch::torch_float32(), device = device)
    )
    couplings <- list()
    for (ci in 1:2) {
      w1 <- torch::torch_tensor(matrix(stats::rnorm(k_free * h_flow, 0.0, 0.05), nrow = h_flow, ncol = k_free), dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
      b1 <- torch::torch_zeros(h_flow, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
      w2 <- torch::torch_zeros(c(2L * k_free, h_flow), dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
      b2 <- torch::torch_zeros(2L * k_free, dtype = torch::torch_float32(), device = device, requires_grad = TRUE)
      couplings[[ci]] <- list(w1 = w1, b1 = b1, w2 = w2, b2 = b2, mask = masks_list[[ci]])
      flow_params <- c(flow_params, list(w1, b1, w2, b2))
    }

    flow_transform <- function(z) {
      u <- z
      ldj <- torch::torch_zeros(dim(z)[1], dtype = torch::torch_float32(), device = device)
      for (ci in 1:2) {
        cp <- couplings[[ci]]
        m_v <- cp$mask$unsqueeze(1L)
        u_m <- u * m_v
        hid <- torch::torch_tanh(torch::nnf_linear(u_m, cp$w1, cp$b1))
        st_raw <- torch::nnf_linear(hid, cp$w2, cp$b2)
        s_shift <- 1.5 * torch::torch_tanh(st_raw$narrow(2L, 1L, k_free)) * (1.0 - m_v)
        t_shift <- st_raw$narrow(2L, k_free + 1L, k_free) * (1.0 - m_v)
        u <- u_m + (1.0 - m_v) * (u * torch::torch_exp(s_shift) + t_shift)
        ldj <- ldj + torch::torch_sum(s_shift, dim = 2L)
      }
      s_z <- torch::nnf_softplus(rho_z) + 1e-6
      th <- th0_t$unsqueeze(1L) + d_scale_t$unsqueeze(1L) * (mu_z$unsqueeze(1L) + s_z$unsqueeze(1L) * u)
      ldj <- ldj + torch::torch_sum(torch::torch_log(d_scale_t * s_z))
      list(theta = th, log_det_j = ldj)
    }
  }

  n_half <- max(1L, as.integer(floor(mc_draws / 2L)))
  steps <- max(1L, as.integer(steps))
  opt_f <- torch::optim_adam(flow_params, lr = lr)
  elbo_history <- rep(NA_real_, steps)
  best_snap <- lapply(flow_params, function(p) p$detach()$clone())

  for (st in seq_len(steps)) {
    cos_mult <- if (steps > 1L) 0.5 * (1.0 + cos(pi * (st - 1L) / (steps - 1L))) else 1.0
    opt_f$param_groups[[1]]$lr <- lr * (0.1 + 0.9 * cos_mult)

    z_h <- torch::torch_randn(c(n_half, k_free), dtype = torch::torch_float32(), device = device)
    z_s <- torch::torch_cat(list(z_h, -z_h), dim = 1L)
    ft <- flow_transform(z_s)
    preds <- forward_symbolic_mpm_functional(LBBNN, x_t, ft$theta, pmap)
    sse_hat <- torch::torch_mean(torch::torch_sum((preds - y_t)^2, dim = 2L), dim = 1L)
    sse_det <- torch::torch_clamp(sse_hat$detach(), min = sse_floor)
    tau_r_t <- n_obs / sse_det

    log_q0 <- -0.5 * k_free * log(2.0 * pi) - 0.5 * torch::torch_sum(z_s^2, dim = 2L)
    log_qtheta <- log_q0 - ft$log_det_j
    log_ptheta <- -0.5 * k_free * log(2.0 * pi * prior_var) - (0.5 / prior_var) * torch::torch_sum(ft$theta^2, dim = 2L)
    kl_mc <- torch::torch_mean(log_qtheta - log_ptheta)

    loss <- 0.5 * torch::torch_sum(tau_r_t * sse_hat) + kl_mc
    elbo_val <- as.numeric((-0.5 * torch::torch_sum(n_obs * torch::torch_log(2.0 * pi * sse_det / n_obs) + n_obs) - kl_mc$detach())$cpu())

    if (is.finite(as.numeric(loss$detach()$cpu())) && is.finite(elbo_val)) {
      elbo_history[st] <- elbo_val
      opt_f$zero_grad()
      loss$backward()
      torch::nn_utils_clip_grad_norm_(flow_params, max_norm = 5.0)
      opt_f$step()
      torch::with_no_grad({
        if (all(vapply(flow_params, function(p) all(as.logical(torch::torch_isfinite(p)$cpu())), logical(1)))) {
          best_snap <- lapply(flow_params, function(p) p$detach()$clone())
        }
      })
    } else {
      torch::with_no_grad({
        opt_f$zero_grad()
      })
    }
  }

  torch::with_no_grad({
    for (pi_idx in seq_along(flow_params)) {
      flow_params[[pi_idx]]$copy_(best_snap[[pi_idx]])
    }
    z_hf <- torch::torch_randn(c(32L, k_free), dtype = torch::torch_float32(), device = device)
    z_f <- torch::torch_cat(list(z_hf, -z_hf), dim = 1L)
    th_f <- flow_transform(z_f)$theta
    preds_f <- forward_symbolic_mpm_functional(LBBNN, x_t, th_f, pmap)
    sse_f <- torch::torch_mean(torch::torch_sum((preds_f - y_t)^2, dim = 2L), dim = 1L)
    sse_f_clamped <- torch::torch_clamp(sse_f, min = sse_floor)
    ig_b <- 0.5 * as.numeric(sse_f_clamped$cpu())
    z_mu <- torch::torch_randn(c(500L, k_free), dtype = torch::torch_float32(), device = device)
    th_est <- flow_transform(z_mu)$theta
    mu_num <- as.numeric(torch::torch_mean(th_est, dim = 1L)$cpu())
  })
  ig_a <- rep(0.5 * n_obs, q_out)

  sample_mnf <- function(n_draws = 2000L) {
    n_draws <- as.integer(n_draws)
    th <- matrix(0.0, nrow = n_draws, ncol = k_free)
    torch::with_no_grad({
      z_all <- torch::torch_randn(c(n_draws, k_free), dtype = torch::torch_float32(), device = device)
      th_t <- flow_transform(z_all)$theta
      th <- as.matrix(th_t$cpu())
    })
    sig2 <- matrix(0.0, nrow = n_draws, ncol = q_out)
    for (r in seq_len(q_out)) {
      sig2[, r] <- 1.0 / pmax(stats::rgamma(n_draws, shape = ig_a[r], rate = ig_b[r]), 1e-24)
    }
    list(theta = th, sigma2 = sig2)
  }

  post <- list(
    method = "mnf",
    mu = mu_num,
    invgamma_a = ig_a,
    invgamma_b = ig_b,
    param_map = pmap,
    k_free = k_free,
    prior_sd = prior_sd,
    elbo_history = elbo_history,
    fit_sec = as.numeric(proc.time()[[3]] - t_start_cp),
    sample_fn = sample_mnf
  )
  LBBNN$conditional_posterior <- post
  invisible(post)
}
