#!/usr/bin/env Rscript
# =============================================================================
# Step 2: Gravitational Constant c_G Estimation & 95% Credible Interval Coverage
# Evaluates Bayesian Laplace / NIG readout posteriors conditional on the active
# clog -> exp MPM basis phi_i = M_star_i^{w_M} * T_i^{w_T} across all M = 100
# seeds for Synthetic Kepler (p = 10, sigma = 0.005) and the NASA Exoplanet
# Archive (n_tot = 939, 75/25 subsampling splits).
# =============================================================================

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
})
source("inst/benchmarks/bench_kepler.R")

G_SUN_CONST <- 6.67430e-11 # Theoretical SI G when c_G = (G * M_sun / (4 * pi^2))^(1/3) = 1.0000 AU * yr^(-2/3) * M_sun^(-1/3)
PRIOR_SD_POST <- 10.0
PRIOR_PREC <- 1.0 / (PRIOR_SD_POST^2)

parse_kepler_exponents <- function(formula_str) {
  # Default fallback if fractional/numeric exponent matches
  w_m <- NA_real_
  w_t <- NA_real_
  m_m <- regmatches(formula_str, regexec("M_star\\^\\(?(-?[0-9./]+)\\)?", formula_str))[[1]]
  if (length(m_m) >= 2L) {
    w_m <- eval(parse(text = m_m[2]))
  } else if (grepl("\\bM_star\\b", formula_str)) {
    w_m <- 1.0
  }
  m_t <- regmatches(formula_str, regexec("T\\^\\(?(-?[0-9./]+)\\)?", formula_str))[[1]]
  if (length(m_t) >= 2L) {
    w_t <- eval(parse(text = m_t[2]))
  } else if (grepl("\\bT\\b", formula_str)) {
    w_t <- 1.0
  }
  c(w_m = w_m, w_t = w_t)
}

compute_laplace_cg_row <- function(seed, M_star, T_orb, a_obs, w_m, w_t,
                                   include_intercept = FALSE, ref_cg = 1.0) {
  n <- length(a_obs)
  phi <- (M_star^w_m) * (T_orb^w_t)
  if (!include_intercept) {
    X <- matrix(phi, ncol = 1L)
  } else {
    X <- cbind(1.0, phi)
  }
  p_eff <- ncol(X)
  XtX_ols <- crossprod(X) + diag(1e-8, p_eff)
  beta_ols <- as.numeric(solve(XtX_ols, crossprod(X, a_obs)))
  s2_ols <- mean((a_obs - as.numeric(X %*% beta_ols))^2)
  eff_prec <- max(1e-8, (if (is.finite(s2_ols)) s2_ols else 1.0) * PRIOR_PREC)
  XtX <- crossprod(X) + diag(eff_prec, p_eff)
  V <- solve(XtX)
  beta_hat <- as.numeric(V %*% crossprod(X, a_obs))
  idx_phi <- p_eff
  c_g_hat <- beta_hat[idx_phi]

  res <- a_obs - as.numeric(X %*% beta_hat)
  df_res <- max(1L, n - p_eff)
  sigma2_hat <- sum(res^2) / df_res
  se_nig <- sqrt(sigma2_hat * V[idx_phi, idx_phi])
  t_crit <- stats::qt(0.975, df = df_res)
  ci_low_nig <- c_g_hat - t_crit * se_nig
  ci_high_nig <- c_g_hat + t_crit * se_nig

  # Analytic Gauss-Newton Laplace Hessian for joint (c_G, w_M, w_T) posterior
  mu_map <- as.numeric(c_g_hat * phi)
  res_map <- a_obs - mu_map
  sigma2_joint <- sum(res_map^2) / max(1L, n - 3L)
  J <- cbind(phi, mu_map * log(pmax(M_star, 1e-6)), mu_map * log(pmax(T_orb, 1e-6)))
  H_joint <- crossprod(J) / sigma2_joint + diag(PRIOR_PREC, 3L)
  V_joint <- tryCatch(solve(H_joint), error = function(e) matrix(NA_real_, 3, 3))
  se_joint <- if (all(is.finite(diag(V_joint))) && diag(V_joint)[1] > 0) sqrt(diag(V_joint)[1]) else se_nig
  t_joint <- stats::qt(0.975, df = max(1L, n - 3L))
  ci_low_joint <- c_g_hat - t_joint * se_joint
  ci_high_joint <- c_g_hat + t_joint * se_joint

  # Sandwich / HC1 robust SE (important for heteroscedastic astronomical observations)
  u_i <- as.numeric(X[, idx_phi] * res)
  bread <- 1.0 / sum(X[, idx_phi]^2)
  se_hc1 <- sqrt((n / df_res) * sum(u_i^2)) * bread
  ci_low_hc1 <- c_g_hat - t_crit * se_hc1
  ci_high_hc1 <- c_g_hat + t_crit * se_hc1

  data.frame(
    seed = seed,
    w_m = w_m,
    w_t = w_t,
    c_g_hat = c_g_hat,
    c_g_se = se_nig,
    c_g_ci_low = ci_low_nig,
    c_g_ci_high = ci_high_nig,
    g_si_hat = G_SUN_CONST * (c_g_hat^3),
    g_si_ci_low = G_SUN_CONST * (max(0, ci_low_nig)^3),
    g_si_ci_high = G_SUN_CONST * (ci_high_nig^3),
    sigma_eps = sqrt(sigma2_hat),
    df = df_res,
    cov_1_nig = as.integer(ci_low_nig <= ref_cg && ref_cg <= ci_high_nig),
    c_g_joint = c_g_hat,
    se_joint = se_joint,
    cov_1_joint = as.integer(ci_low_joint <= ref_cg && ref_cg <= ci_high_joint),
    se_hc1 = se_hc1,
    cov_1_hc1 = as.integer(ci_low_hc1 <= ref_cg && ref_cg <= ci_high_hc1),
    stringsAsFactors = FALSE
  )
}

run_all <- function() {
  # Helper to build NA row if structural recovery did not isolate M_star and T
  make_na_cg_row <- function(seed) {
    data.frame(
      seed = seed, w_m = NA_real_, w_t = NA_real_,
      c_g_hat = NA_real_, c_g_se = NA_real_, c_g_ci_low = NA_real_, c_g_ci_high = NA_real_,
      g_si_hat = NA_real_, g_si_ci_low = NA_real_, g_si_ci_high = NA_real_,
      sigma_eps = NA_real_, df = NA_integer_, cov_1_nig = 0L,
      c_g_joint = NA_real_, se_joint = NA_real_, cov_1_joint = 0L,
      se_hc1 = NA_real_, cov_1_hc1 = 0L,
      stringsAsFactors = FALSE
    )
  }

  # 1. Synthetic Kepler (M = 100 seeds from checkpointed MPM exponents & posteriors)
  syn_rows <- vector("list", 100L)
  for (s in seq_len(100L)) {
    ckpt <- readRDS(sprintf("results_baselines/kepler/checkpoints/seed_%04d.rds", s))
    row_ckpt <- if ("method" %in% names(ckpt)) ckpt[ckpt$method == "Symbolic-LBBNN", ][1, ] else ckpt[1, ]
    exps <- parse_kepler_exponents(row_ckpt$formula)
    if (!isTRUE(row_ckpt$structural_recovery == 1L) || !is.finite(exps["w_m"]) || !is.finite(exps["w_t"])) {
      syn_rows[[s]] <- make_na_cg_row(s)
      next
    }
    dat <- generate_kepler_data(n = 400, n_test = 200, p = 10, sigma = 0.005, seed = s)
    row_s <- compute_laplace_cg_row(
      seed = s, M_star = dat$x_train[, 1], T_orb = dat$x_train[, 2], a_obs = dat$y_train,
      w_m = exps["w_m"], w_t = exps["w_t"], include_intercept = FALSE, ref_cg = 1.0
    )
    if ("c_g_hat" %in% names(row_ckpt) && is.finite(row_ckpt$c_g_hat) &&
        "c_g_se" %in% names(row_ckpt) && is.finite(row_ckpt$c_g_se)) {
      row_s$c_g_hat <- row_ckpt$c_g_hat
      row_s$c_g_se <- row_ckpt$c_g_se
      row_s$c_g_ci_low <- row_ckpt$c_g_ci_low
      row_s$c_g_ci_high <- row_ckpt$c_g_ci_high
      row_s$g_si_hat <- row_ckpt$g_si_hat
      row_s$cov_1_nig <- as.integer(row_ckpt$cg_cov_1)
    }
    syn_rows[[s]] <- row_s
  }
  syn_df <- do.call(rbind, syn_rows)
  utils::write.csv(syn_df, "results_baselines/kepler/kepler_cg_coverage.csv", row.names = FALSE)

  # 2. NASA Exoplanet Archive (M = 100 subsampling splits + full archive reference)
  env <- new.env(parent = emptyenv())
  load("data/exoplanet.rda", envir = env)
  df <- env$exoplanet
  m_all <- pmax(as.numeric(df$hoststar_mass), 1e-3)
  t_all <- pmax(as.numeric(df$period) / 365.25, 1e-4)
  a_all <- as.numeric(df$semimajoraxis)
  valid <- is.finite(m_all) & is.finite(t_all) & is.finite(a_all) & (a_all > 0) &
           complete.cases(data.frame(df$mass, df$radius, df$eccentricity, df$hoststar_radius, df$hoststar_metallicity, df$hoststar_temperature))
  phi_full <- (m_all[valid]^(1 / 3)) * (t_all[valid]^(2 / 3))
  cg_full_emp <- sum(phi_full * a_all[valid]) / sum(phi_full^2)

  run_exo_cg <- function(ckpt_dir, out_csv, label) {
    real_rows <- vector("list", 100L)
    for (s in seq_len(100L)) {
      ckpt <- readRDS(sprintf("%s/seed_%04d.rds", ckpt_dir, s))
      row_ckpt <- if ("method" %in% names(ckpt)) ckpt[ckpt$method == "Symbolic-LBBNN", ][1, ] else ckpt[1, ]
      exps <- parse_kepler_exponents(row_ckpt$formula)
      if (!isTRUE(row_ckpt$structural_recovery == 1L) || !is.finite(exps["w_m"]) || !is.finite(exps["w_t"])) {
        row_na <- make_na_cg_row(s)
        row_na$cov_emp_nig <- 0L
        row_na$cov_emp_joint <- 0L
        row_na$cov_emp_hc1 <- 0L
        row_na$c_g_log <- NA_real_
        row_na$se_log <- NA_real_
        row_na$cov_1_log <- 0L
        real_rows[[s]] <- row_na
        next
      }
      w_m <- exps["w_m"]
      w_t <- exps["w_t"]
      dat <- load_exoplanet_benchmark(seed = s)
      row_s <- compute_laplace_cg_row(
        seed = s, M_star = dat$x_train[, 1], T_orb = dat$x_train[, 2], a_obs = dat$y_train,
        w_m = w_m, w_t = w_t, include_intercept = FALSE, ref_cg = 1.0
      )
      if ("c_g_hat" %in% names(row_ckpt) && is.finite(row_ckpt$c_g_hat) &&
          "c_g_se" %in% names(row_ckpt) && is.finite(row_ckpt$c_g_se)) {
        row_s$c_g_hat <- row_ckpt$c_g_hat
        row_s$c_g_se <- row_ckpt$c_g_se
        row_s$c_g_ci_low <- row_ckpt$c_g_ci_low
        row_s$c_g_ci_high <- row_ckpt$c_g_ci_high
        row_s$g_si_hat <- row_ckpt$g_si_hat
        row_s$cov_1_nig <- as.integer(row_ckpt$cg_cov_1)
      }
      row_s$cov_emp_nig <- as.integer(row_s$c_g_ci_low <= cg_full_emp && cg_full_emp <= row_s$c_g_ci_high)
      row_s$cov_emp_joint <- as.integer((row_s$c_g_joint - 1.96 * row_s$se_joint) <= cg_full_emp &&
                                        cg_full_emp <= (row_s$c_g_joint + 1.96 * row_s$se_joint))
      row_s$cov_emp_hc1 <- as.integer((row_s$c_g_hat - stats::qt(0.975, row_s$df) * row_s$se_hc1) <= cg_full_emp &&
                                      cg_full_emp <= (row_s$c_g_hat + stats::qt(0.975, row_s$df) * row_s$se_hc1))
      log_y <- log(pmax(dat$y_train, 1e-6))
      log_X <- log(pmax(dat$x_train[, 1:2, drop = FALSE], 1e-6))
      res_log <- log_y - (w_m * log_X[, 1] + w_t * log_X[, 2])
      ln_cg <- mean(res_log)
      se_ln_cg <- stats::sd(res_log) / sqrt(length(res_log))
      cg_log_hat <- exp(ln_cg)
      ci_log <- exp(ln_cg + c(-1, 1) * stats::qt(0.975, length(res_log) - 1) * se_ln_cg)
      row_s$c_g_log <- cg_log_hat
      row_s$se_log <- cg_log_hat * se_ln_cg
      row_s$cov_1_log <- as.integer(ci_log[1] <= 1.0 && 1.0 <= ci_log[2])
      real_rows[[s]] <- row_s
    }
    real_df <- do.call(rbind, real_rows)
    real_df$cg_full_archive <- cg_full_emp
    utils::write.csv(real_df, out_csv, row.names = FALSE)

    ok <- is.finite(real_df$c_g_hat)
    n_rec <- sum(ok)
    cat(sprintf("\n=== %s ===\n", label))
    cat(sprintf("n_recovered = %d/100 | Full-archive empirical c_G = %.6f\n", n_rec, cg_full_emp))
    cat(sprintf("c_G mean (SD) = %.6f (%.6f) | mean SE(NIG) = %.6f | mean SE(Joint) = %.6f | mean SE(HC1) = %.6f\n",
                mean(real_df$c_g_hat, na.rm = TRUE), stats::sd(real_df$c_g_hat, na.rm = TRUE),
                mean(real_df$c_g_se, na.rm = TRUE), mean(real_df$se_joint, na.rm = TRUE),
                mean(real_df$se_hc1, na.rm = TRUE)))
    cat(sprintf("Implied G (SI) = %.5e +/- %.2e m^3 kg^-1 s^-2\n",
                mean(real_df$g_si_hat, na.rm = TRUE), stats::sd(real_df$g_si_hat, na.rm = TRUE)))
    cat(sprintf("Unconditional (/100) cov of 1.0000: NIG=%.1f%% | Joint=%.1f%% | HC1=%.1f%% | Log=%.1f%%\n",
                100 * mean(real_df$cov_1_nig), 100 * mean(real_df$cov_1_joint),
                100 * mean(real_df$cov_1_hc1), 100 * mean(real_df$cov_1_log)))
    if (n_rec > 0L) {
      cat(sprintf("Conditional (/%d rec.) cov of 1.0000: NIG=%.1f%% | Joint=%.1f%% | HC1=%.1f%% | Log=%.1f%%\n",
                  n_rec,
                  100 * mean(real_df$cov_1_nig[ok]), 100 * mean(real_df$cov_1_joint[ok]),
                  100 * mean(real_df$cov_1_hc1[ok]), 100 * mean(real_df$cov_1_log[ok])))
      cat(sprintf("Conditional (/%d rec.) cov of full-archive c_G (%.4f): NIG=%.1f%% | Joint=%.1f%% | HC1=%.1f%%\n",
                  n_rec, cg_full_emp,
                  100 * mean(real_df$cov_emp_nig[ok]), 100 * mean(real_df$cov_emp_joint[ok]),
                  100 * mean(real_df$cov_emp_hc1[ok])))
    }
    cat(sprintf("Unconditional (/100) cov of full-archive c_G (%.4f): NIG=%.1f%% | Joint=%.1f%% | HC1=%.1f%%\n",
                cg_full_emp, 100 * mean(real_df$cov_emp_nig),
                100 * mean(real_df$cov_emp_joint), 100 * mean(real_df$cov_emp_hc1)))
    invisible(real_df)
  }

  cat("=== SYNTHETIC KEPLER (M=100, true c_G = 1.0000) ===\n")
  cat(sprintf("n_recovered = %d/100 | c_G mean (SD) = %.6f (%.6f) | mean SE = %.6f | 95%% NIG CI coverage = %.1f%%\n",
              sum(is.finite(syn_df$c_g_hat)),
              mean(syn_df$c_g_hat, na.rm = TRUE), stats::sd(syn_df$c_g_hat, na.rm = TRUE),
              mean(syn_df$c_g_se, na.rm = TRUE), 100 * mean(syn_df$cov_1_nig)))
  cat(sprintf("Implied G (SI) = %.5e +/- %.2e m^3 kg^-1 s^-2\n",
              mean(syn_df$g_si_hat, na.rm = TRUE), stats::sd(syn_df$g_si_hat, na.rm = TRUE)))
  cat(sprintf("Joint Laplace CI cov = %.1f%% | HC1 CI cov = %.1f%%\n",
              100 * mean(syn_df$cov_1_joint), 100 * mean(syn_df$cov_1_hc1)))

  run_exo_cg("results_baselines/kepler_real/checkpoints",
             "results_baselines/kepler_real/kepler_real_cg_coverage.csv",
             "NASA EXOPLANET ARCHIVE KNOB A (M=100 splits, n_train=704)")
  run_exo_cg("results_baselines/kepler_real/checkpoints_b2_genuine",
             "results_baselines/kepler_real/kepler_real_b2_cg_coverage.csv",
             "NASA EXOPLANET ARCHIVE KNOB B2 (M=100 splits, n_train=704)")
}

if (sys.nframe() == 0L) {
  run_all()
}
