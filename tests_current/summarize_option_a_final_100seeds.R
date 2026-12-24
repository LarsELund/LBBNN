#!/usr/bin/env Rscript
# ==============================================================================
# tests_current/summarize_option_a_final_100seeds.R
# Phase 4: Audit 400/400 Option A Final runs + 160/160 matched ablation +
# 100-seed UQ coverage summary + balanced 4-task x 9-method Joint GLMMs +
# FINAL_REPORT.md.
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(glmmTMB)
})

source("tests_current/option_a_final_helpers.R", local = FALSE)

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1L) args[1L] else "results_fullcov_vi_final_100seeds"
pre_dir <- "results_option_a_100seeds"
benchmarks <- c("kepler", "sindy_3d", "kepler_real", "friedman_3layer")

# ------------------------------------------------------------------------------
# 1. Verify split parity and audit all 400 Option A Final 100-seed rows + 160 ablation rows
# ------------------------------------------------------------------------------
verify_v12_split_parity()

opt_list <- list()
all_shas <- character(0)
for (bm in benchmarks) {
  p <- file.path(out_dir, paste0(bm, "_100seeds.csv"))
  stopifnot(file.exists(p))
  df <- utils::read.csv(p, stringsAsFactors = FALSE)
  stopifnot(
    nrow(df) == 100L,
    setequal(as.integer(df$seed), 1:100),
    all(!is.na(df$nested_ok) & as.logical(df$nested_ok)),
    all(!is.na(df$git_sha) & nzchar(df$git_sha) & df$git_sha != "UNCOMMITTED"),
    all(is.finite(df$edges)),
    all(is.finite(df$terms)),
    all(is.finite(df$var_tpr)),
    all(is.finite(df$var_fpr)),
    all(is.finite(df$support_recovery)),
    all(is.finite(df$exact_post)),
    all(is.finite(df$test_rmse_post)),
    all(is.finite(df$test_r2_post)),
    all(is.finite(df$pi95_cov)),
    all(is.finite(df$pi95_width)),
    all(is.finite(df$test_nll)),
    all(is.finite(df$sigma_hat_post)),
    all(!is.na(df$formula_post) & nzchar(df$formula_post))
  )
  all_shas <- unique(c(all_shas, df$git_sha))
  if (bm %in% c("kepler", "kepler_real")) {
    stopifnot(all(is.finite(df$exp_err_pre)), all(is.finite(df$exp_err_post)))
  }
  if (bm != "kepler_real") {
    stopifnot(all(is.finite(df$ci95_mean_cov)), all(is.finite(df$ci95_mean_width)))
  }
  if (bm == "sindy_3d") {
    stopifnot(
      all(is.finite(df$pi95_cov_q1)),
      all(is.finite(df$pi95_cov_q2)),
      all(is.finite(df$pi95_cov_q3)),
      all(is.finite(df$clean_r2_post))
    )
  }
  if (bm == "friedman_3layer") {
    stopifnot(
      all(is.finite(df$strict_exact_post)),
      all(is.finite(df$functional_exact_post)),
      all(is.finite(df$clean_r2_post))
    )
  }
  opt_list[[bm]] <- df[order(df$seed), , drop = FALSE]
}
stopifnot(length(all_shas) == 1L)
prod_sha <- all_shas[1L]
message(sprintf("[Audit OK] All 4 Option A Final benchmarks: 400/400 complete, seeds 1:100, git_sha=%s, nested_ok=100%%, 0 unexpected NAs.", prod_sha))

abl_csv <- file.path(out_dir, "ablation_c0_10seeds.csv")
abl_sum_csv <- file.path(out_dir, "ablation_c0_summary.csv")
stopifnot(file.exists(abl_csv), file.exists(abl_sum_csv))
abl_df <- utils::read.csv(abl_csv, stringsAsFactors = FALSE)
abl_sum_df <- utils::read.csv(abl_sum_csv, stringsAsFactors = FALSE)
stopifnot(nrow(abl_df) == 160L, all(as.logical(abl_df$nested_ok)), all(abl_df$git_sha == prod_sha))

# ------------------------------------------------------------------------------
# 2. Descriptive 100-seed summary (Accuracy, Sparsity, and UQ)
# ------------------------------------------------------------------------------
wilson_ci <- function(k, n, z = 1.959963984540054) {
  p <- k / n
  denom <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / denom
  half <- (z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n)) / denom
  c(lo = max(0, center - half), hi = min(1, center + half))
}

boot_ci <- function(x, B = 2000L, seed = 42L) {
  x <- x[is.finite(x)]
  if (length(x) <= 1L) return(c(lo = x[1], hi = x[1]))
  if (stats::sd(x) == 0) return(c(lo = x[1], hi = x[1]))
  set.seed(seed)
  n <- length(x)
  means <- vapply(seq_len(B), function(b) mean(x[sample.int(n, n, replace = TRUE)]), numeric(1))
  qs <- stats::quantile(means, probs = c(0.025, 0.975), names = FALSE)
  c(lo = qs[1], hi = qs[2])
}

binary_metrics <- c(
  "support_recovery", "exact_pre", "exact_post",
  "strict_exact_pre", "strict_exact_post",
  "functional_exact_pre", "functional_exact_post"
)
all_metrics <- c(
  "k_free", "raw_edges", "pre_edges", "edges", "raw_terms", "pre_terms", "terms",
  "raw_var_tpr", "var_tpr", "raw_var_fpr", "var_fpr",
  "support_recovery", "exact_pre", "exact_post",
  "strict_exact_pre", "strict_exact_post",
  "functional_exact_pre", "functional_exact_post",
  "exp_err_pre", "exp_err_post",
  "test_rmse_pre", "test_rmse_post", "test_rmse_vi",
  "test_r2_pre", "test_r2_post", "clean_r2_post",
  "pi95_cov", "pi95_cov_q1", "pi95_cov_q2", "pi95_cov_q3",
  "pi95_width", "test_nll", "ci95_mean_cov", "ci95_mean_width",
  "sigma_hat_post", "beta_ci95_cov",
  "ll_pi95_cov", "ll_ci95_mean_cov", "ll_test_nll", "vi_post_sec", "sec"
)

sum_rows <- list()
for (bm in benchmarks) {
  d <- opt_list[[bm]]
  for (mc in all_metrics) {
    if (!(mc %in% names(d))) next
    v <- as.numeric(d[[mc]])
    v <- v[is.finite(v)]
    if (length(v) == 0L) next
    ci <- if (mc %in% binary_metrics) {
      wilson_ci(sum(v > 0.5), length(v))
    } else {
      boot_ci(v, B = 2000L, seed = 42L)
    }
    qs <- stats::quantile(v, probs = c(0.25, 0.50, 0.75), names = FALSE)
    sum_rows[[length(sum_rows) + 1L]] <- data.frame(
      benchmark = bm,
      config_id = d$config_id[1],
      git_sha = prod_sha,
      metric = mc,
      n = length(v),
      mean = mean(v),
      sd = if (length(v) > 1L) stats::sd(v) else 0.0,
      ci_lo = ci[["lo"]],
      ci_hi = ci[["hi"]],
      median = qs[2],
      q25 = qs[1],
      q75 = qs[3],
      iqr = qs[3] - qs[1],
      stringsAsFactors = FALSE
    )
  }
}
sum_final_df <- do.call(rbind, sum_rows)
write_csv_atomic(sum_final_df, file.path(out_dir, "summary_100seeds.csv"))

# Dedicated UQ Calibration & Sharpness Table
true_sigmas <- c(kepler = 0.005, sindy_3d = 0.050, kepler_real = NA_real_, friedman_3layer = 1.000)
uq_rows <- list()
for (bm in benchmarks) {
  d <- opt_list[[bm]]
  stat_col <- function(col_nm) {
    v <- as.numeric(d[[col_nm]])
    v <- v[is.finite(v)]
    if (length(v) == 0L) return(c(mean = NA_real_, lo = NA_real_, hi = NA_real_, sd = NA_real_, n = 0))
    ci <- boot_ci(v, B = 2000L, seed = 42L)
    c(mean = mean(v), lo = ci[["lo"]], hi = ci[["hi"]], sd = if (length(v) > 1L) stats::sd(v) else 0.0, n = length(v))
  }
  p95 <- stat_col("pi95_cov")
  pq1 <- stat_col("pi95_cov_q1")
  pq2 <- stat_col("pi95_cov_q2")
  pq3 <- stat_col("pi95_cov_q3")
  pwid <- stat_col("pi95_width")
  nll <- stat_col("test_nll")
  m95 <- stat_col("ci95_mean_cov")
  mwid <- stat_col("ci95_mean_width")
  shat <- stat_col("sigma_hat_post")
  b95 <- stat_col("beta_ci95_cov")
  kf <- if ("k_free" %in% names(d)) stat_col("k_free") else c(mean = NA_real_)
  vsec <- if ("vi_post_sec" %in% names(d)) stat_col("vi_post_sec") else c(mean = NA_real_)
  ll_m95 <- if ("ll_ci95_mean_cov" %in% names(d)) stat_col("ll_ci95_mean_cov") else c(mean = NA_real_)
  sup_idx <- which(d$support_recovery == 1L & is.finite(d$ci95_mean_cov))
  ex_col <- if (bm == "friedman_3layer") d$strict_exact_post else d$exact_post
  ex_idx <- which(ex_col == 1L & is.finite(d$ci95_mean_cov))
  uq_rows[[bm]] <- data.frame(
    benchmark = bm,
    n = 100L,
    k_free_mean = kf[["mean"]],
    true_sigma_eps = true_sigmas[[bm]],
    sigma_hat_mean = shat[["mean"]],
    sigma_hat_ci_lo = shat[["lo"]],
    sigma_hat_ci_hi = shat[["hi"]],
    pi95_cov = p95[["mean"]],
    pi95_cov_lo = p95[["lo"]],
    pi95_cov_hi = p95[["hi"]],
    pi95_cov_q1 = pq1[["mean"]],
    pi95_cov_q2 = pq2[["mean"]],
    pi95_cov_q3 = pq3[["mean"]],
    pi95_width = pwid[["mean"]],
    test_nll = nll[["mean"]],
    ci95_mean_cov = m95[["mean"]],
    ci95_mean_cov_support = if (length(sup_idx) > 0L) mean(d$ci95_mean_cov[sup_idx]) else NA_real_,
    ci95_mean_support_n = length(sup_idx),
    ci95_mean_cov_exact = if (length(ex_idx) > 0L) mean(d$ci95_mean_cov[ex_idx]) else NA_real_,
    ci95_mean_exact_n = length(ex_idx),
    ci95_mean_width = mwid[["mean"]],
    beta_ci95_cov = b95[["mean"]],
    beta_ci95_n = as.integer(b95[["n"]]),
    ll_ci95_mean_cov = ll_m95[["mean"]],
    vi_sec_mean = vsec[["mean"]],
    stringsAsFactors = FALSE
  )
}
uq_df <- do.call(rbind, uq_rows)
write_csv_atomic(uq_df, file.path(out_dir, "uq_coverage_summary.csv"))

# ------------------------------------------------------------------------------
# 3. Side-by-side comparison vs. Pre-Fix Option A, V12 & all 8 baselines
# ------------------------------------------------------------------------------
pre_list <- list()
for (bm in benchmarks) {
  p_pre <- file.path(pre_dir, paste0(bm, "_option_a_100seeds.csv"))
  stopifnot(file.exists(p_pre))
  pre_list[[bm]] <- utils::read.csv(p_pre, stringsAsFactors = FALSE)
}

audit_fbms_friedman <- function(df_fb) {
  n <- nrow(df_fb)
  func <- integer(n)
  strict <- integer(n)
  for (i in seq_len(n)) {
    f <- df_fb$formula[i]
    terms_i <- trimws(strsplit(f, "\\+")[[1]])
    has_sin_x1x2 <- any(terms_i %in% c("sin_pi((x1*x2))", "sin_pi((x2*x1))"))
    has_bad_nl <- any(grepl("(sin|cos|p2|p3|exp|log|troot|sqrt)[^+]*x[45]", terms_i))
    has_x3 <- any(terms_i == "x3")
    has_quad_x3 <- any(terms_i %in% c("p2(x3)", "(x3*x3)"))
    has_trig_x3 <- any(grepl("(sin|cos)_(pi|rad)\\([^)]*x3", terms_i))
    func[i] <- as.integer(df_fb$exact_var_recovery[i] == 1L && has_sin_x1x2 && !has_bad_nl && df_fb$test_r2[i] > 0.93)
    strict[i] <- as.integer(func[i] == 1L && has_x3 && has_quad_x3 && !has_trig_x3)
  }
  list(functional_exact = func, strict_exact = strict)
}

audit_v12_friedman <- function(df_v12) {
  n <- nrow(df_v12)
  func <- integer(n)
  strict <- integer(n)
  cr2 <- numeric(n)
  for (i in seq_len(n)) {
    s <- as.integer(df_v12$seed[i])
    dat <- generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = s)
    df_te <- as.data.frame(dat$x_test)
    pr <- tryCatch(as.numeric(eval(parse(text = df_v12$formula[i]), envir = df_te)), error = function(e) rep(NA_real_, nrow(df_te)))
    ev <- evaluate_friedman_symbolic(df_v12$formula[i], pr, dat$x_test)
    func[i] <- ev$functional_exact
    strict[i] <- ev$strict_exact
    cr2[i] <- ev$clean_r2
  }
  list(functional_exact = func, strict_exact = strict, clean_r2 = cr2)
}

raw_kepler  <- utils::read.csv("results_baselines/kepler/raw_kepler_baselines.csv", stringsAsFactors = FALSE)
raw_real    <- utils::read.csv("results_baselines/kepler_real/raw_kepler_real_baselines.csv", stringsAsFactors = FALSE)
raw_real_b2 <- utils::read.csv("results_baselines/kepler_real/summary_kepler_real_b2_genuine.csv", stringsAsFactors = FALSE)
raw_nl      <- utils::read.csv("results_baselines/nonlinear/raw_nonlinear_baselines.csv", stringsAsFactors = FALSE)
raw_v12_fr  <- utils::read.csv("results_baselines/nonlinear/raw_friedman_3layer.csv", stringsAsFactors = FALSE)
raw_sindy   <- utils::read.csv("results_baselines/sindy_3d/raw_sindy_3d_baselines.csv", stringsAsFactors = FALSE)

v12_fr_aud <- audit_v12_friedman(raw_v12_fr)
fb_idx <- which(raw_nl$method == "FBMS-BGNLM")
fb_fr_aud <- audit_fbms_friedman(raw_nl[fb_idx, , drop = FALSE])
raw_nl$functional_exact <- 0L
raw_nl$strict_exact <- 0L
raw_nl$functional_exact[fb_idx] <- fb_fr_aud$functional_exact
raw_nl$strict_exact[fb_idx] <- fb_fr_aud$strict_exact
v12_nl_idx <- which(raw_nl$method == "Symbolic-LBBNN")
m_seed_v12 <- match(raw_nl$seed[v12_nl_idx], raw_v12_fr$seed)
raw_nl$functional_exact[v12_nl_idx] <- v12_fr_aud$functional_exact[m_seed_v12]
raw_nl$strict_exact[v12_nl_idx] <- v12_fr_aud$strict_exact[m_seed_v12]

make_comp_row <- function(bm_label, meth_label, n, supp, ex_strict, ex_func, tpr, fpr, exp_e, nterms, rmse, r2) {
  data.frame(
    benchmark = bm_label,
    method = meth_label,
    n = n,
    support_recovery = mean(supp),
    exact_discovery_strict = mean(ex_strict),
    exact_discovery_functional = mean(ex_func),
    var_tpr = mean(tpr),
    var_fpr = mean(fpr),
    exp_err = if (all(!is.finite(exp_e))) NA_real_ else mean(exp_e[is.finite(exp_e)]),
    n_terms = if (all(!is.finite(nterms))) NA_real_ else mean(nterms[is.finite(nterms)]),
    test_rmse = mean(rmse),
    test_r2 = mean(r2),
    stringsAsFactors = FALSE
  )
}

comp_rows <- list()

# Kepler
do_k <- opt_list[["kepler"]]
dp_k <- pre_list[["kepler"]]
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "kepler", "Symbolic-LBBNN (Option A Final)", 100L,
  do_k$support_recovery, do_k$exact_post, do_k$exact_post,
  do_k$var_tpr, do_k$var_fpr, do_k$exp_err_post, do_k$terms, do_k$test_rmse_post, do_k$test_r2_post
)
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "kepler", "Symbolic-LBBNN (Option A Pre-Fix)", 100L,
  dp_k$support_recovery, dp_k$exact_post, dp_k$exact_post,
  dp_k$var_tpr, dp_k$var_fpr, dp_k$exp_err_post, dp_k$terms, dp_k$test_rmse_post, dp_k$test_r2_post
)
for (m in unique(raw_kepler$method)) {
  sub <- raw_kepler[raw_kepler$method == m, , drop = FALSE]
  lbl <- if (m == "Symbolic-LBBNN") "Symbolic-LBBNN (V12)" else m
  comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
    "kepler", lbl, nrow(sub),
    sub$structural_recovery, sub$exact_law, sub$exact_law,
    sub$var_tpr, sub$var_fpr, sub$exp_err, sub$n_terms, sub$test_rmse, sub$test_r2
  )
}

# Kepler Real
dr <- opt_list[["kepler_real"]]
dpr <- pre_list[["kepler_real"]]
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "kepler_real", "Symbolic-LBBNN (Option A Final)", 100L,
  dr$support_recovery, dr$exact_post, dr$exact_post,
  dr$var_tpr, dr$var_fpr, dr$exp_err_post, dr$terms, dr$test_rmse_post, dr$test_r2_post
)
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "kepler_real", "Symbolic-LBBNN (Option A Pre-Fix)", 100L,
  dpr$support_recovery, dpr$exact_post, dpr$exact_post,
  dpr$var_tpr, dpr$var_fpr, dpr$exp_err_post, dpr$terms, dpr$test_rmse_post, dpr$test_r2_post
)
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "kepler_real", "Symbolic-LBBNN (V12 B2)", nrow(raw_real_b2),
  raw_real_b2$structural_recovery,
  as.integer(raw_real_b2$structural_recovery == 1L & is.finite(raw_real_b2$exp_err_snapped) & raw_real_b2$exp_err_snapped < 1e-2),
  as.integer(raw_real_b2$structural_recovery == 1L & is.finite(raw_real_b2$exp_err_snapped) & raw_real_b2$exp_err_snapped < 1e-2),
  raw_real_b2$var_tpr_symbolic, raw_real_b2$var_fpr_symbolic,
  raw_real_b2$exp_err_snapped, raw_real_b2$n_terms_symbolic,
  raw_real_b2$test_rmse_symbolic, raw_real_b2$test_r2_symbolic
)
for (m in unique(raw_real$method)) {
  sub <- raw_real[raw_real$method == m, , drop = FALSE]
  lbl <- if (m == "Symbolic-LBBNN") "Symbolic-LBBNN (V12)" else m
  comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
    "kepler_real", lbl, nrow(sub),
    sub$structural_recovery, sub$exact_law, sub$exact_law,
    sub$var_tpr, sub$var_fpr, sub$exp_err, sub$n_terms, sub$test_rmse, sub$test_r2
  )
}

# Friedman 3-layer
df_fr <- opt_list[["friedman_3layer"]]
dp_fr <- pre_list[["friedman_3layer"]]
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "friedman_3layer", "Symbolic-LBBNN (Option A Final)", 100L,
  df_fr$support_recovery, df_fr$strict_exact_post, df_fr$functional_exact_post,
  df_fr$var_tpr, df_fr$var_fpr, NA_real_, df_fr$terms, df_fr$test_rmse_post, df_fr$test_r2_post
)
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "friedman_3layer", "Symbolic-LBBNN (Option A Pre-Fix)", 100L,
  dp_fr$support_recovery, dp_fr$strict_exact_post, dp_fr$functional_exact_post,
  dp_fr$var_tpr, dp_fr$var_fpr, NA_real_, dp_fr$terms, dp_fr$test_rmse_post, dp_fr$test_r2_post
)
for (m in unique(raw_nl$method)) {
  sub <- raw_nl[raw_nl$method == m, , drop = FALSE]
  lbl <- if (m == "Symbolic-LBBNN") "Symbolic-LBBNN (V12)" else m
  comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
    "friedman_3layer", lbl, nrow(sub),
    sub$exact_var_recovery, sub$strict_exact, sub$functional_exact,
    sub$var_tpr, sub$var_fpr, NA_real_, sub$n_terms, sub$test_rmse, sub$test_r2
  )
}

# SINDy 3D
ds3 <- opt_list[["sindy_3d"]]
dp_s3 <- pre_list[["sindy_3d"]]
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "sindy_3d", "Symbolic-LBBNN (Option A Final)", 100L,
  ds3$support_recovery, ds3$exact_post, ds3$exact_post,
  ds3$var_tpr, ds3$var_fpr, NA_real_, ds3$terms, ds3$test_rmse_post, ds3$test_r2_post
)
comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
  "sindy_3d", "Symbolic-LBBNN (Option A Pre-Fix)", 100L,
  dp_s3$support_recovery, dp_s3$exact_post, dp_s3$exact_post,
  dp_s3$var_tpr, dp_s3$var_fpr, NA_real_, dp_s3$terms, dp_s3$test_rmse_post, dp_s3$test_r2_post
)
for (m in unique(raw_sindy$method)) {
  sub <- raw_sindy[raw_sindy$method == m, , drop = FALSE]
  lbl <- if (m == "Symbolic-LBBNN") "Symbolic-LBBNN (V12)" else m
  comp_rows[[length(comp_rows) + 1L]] <- make_comp_row(
    "sindy_3d", lbl, nrow(sub),
    sub$structural_recovery, sub$exact_recovery, sub$exact_recovery,
    sub$var_tpr, sub$var_fpr, NA_real_, sub$n_terms, sub$test_rmse, sub$test_r2
  )
}

comp_df <- do.call(rbind, comp_rows)
write_csv_atomic(comp_df, file.path(out_dir, "comparison_vs_v12_and_baselines.csv"))

# ------------------------------------------------------------------------------
# 4. Balanced 4-Task x 9-Method Joint GLMM + Per-Task GLMMs (glmmTMB)
# ------------------------------------------------------------------------------
p_sym_binom <- data.frame(prior = "normal(0, 2.5)", class = "fixef", coef = "", stringsAsFactors = FALSE)

is_valid_tmb <- function(fit) {
  if (is.null(fit)) return(FALSE)
  conv_ok <- tryCatch(identical(as.integer(fit$fit$convergence), 0L), error = function(e) FALSE)
  pd_ok   <- tryCatch(isTRUE(fit$sdr$pdHess), error = function(e) FALSE)
  if (!conv_ok || !pd_ok) return(FALSE)
  cf <- tryCatch(summary(fit)$coefficients$cond, error = function(e) NULL)
  if (is.null(cf)) return(FALSE)
  all(is.finite(cf[, "Estimate"])) && all(is.finite(cf[, "Std. Error"]))
}

try_tmb <- function(expr) tryCatch(suppressWarnings(expr), error = function(e) NULL)

extract_fixef_treatment <- function(fit, scope, metric, fam_lbl, link_lbl, ref_method = "Symbolic-LBBNN (Option A Final)") {
  cf <- summary(fit)$coefficients$cond
  rows <- vector("list", nrow(cf))
  for (idx in seq_len(nrow(cf))) {
    rn <- rownames(cf)[idx]
    est <- as.numeric(cf[idx, "Estimate"])
    se  <- as.numeric(cf[idx, "Std. Error"])
    z   <- as.numeric(cf[idx, "z value"])
    p   <- as.numeric(cf[idx, "Pr(>|z|)"])
    ci_lo <- est - 1.96 * se
    ci_hi <- est + 1.96 * se
    is_ref <- (rn == "(Intercept)")
    term_lbl <- if (is_ref) ref_method else sub("^method", "", rn)
    rows[[idx]] <- data.frame(
      scope = scope, metric = metric, family = fam_lbl, link = link_lbl,
      method = term_lbl, is_ref = is_ref,
      estimate = est, std_error = se, ci_lo = ci_lo, ci_hi = ci_hi,
      ratio_or = if (!is_ref && link_lbl %in% c("log", "logit")) exp(est) else NA_real_,
      ratio_lo = if (!is_ref && link_lbl %in% c("log", "logit")) exp(ci_lo) else NA_real_,
      ratio_hi = if (!is_ref && link_lbl %in% c("log", "logit")) exp(ci_hi) else NA_real_,
      z_value = z, p_value = p,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

extract_fixef_cellmeans <- function(fit, scope, metric, fam_lbl, link_lbl, ref_method = "Symbolic-LBBNN (Option A Final)") {
  cf <- summary(fit)$coefficients$cond
  V  <- stats::vcov(fit)$cond
  ref_rn <- paste0("method", ref_method)
  ref_idx <- which(rownames(cf) == ref_rn)
  stopifnot(length(ref_idx) == 1L)
  mu_ref <- as.numeric(cf[ref_idx, "Estimate"])
  se_ref <- as.numeric(cf[ref_idx, "Std. Error"])

  rows <- vector("list", nrow(cf))
  for (idx in seq_len(nrow(cf))) {
    rn <- rownames(cf)[idx]
    term_lbl <- sub("^method", "", rn)
    is_ref <- (idx == ref_idx)
    if (is_ref) {
      est <- mu_ref; se <- se_ref
      z <- as.numeric(cf[idx, "z value"]); p <- as.numeric(cf[idx, "Pr(>|z|)"])
    } else {
      est <- as.numeric(cf[idx, "Estimate"]) - mu_ref
      var_d <- as.numeric(V[idx, idx] + V[ref_idx, ref_idx] - 2.0 * V[idx, ref_idx])
      se <- sqrt(max(var_d, 1e-12))
      if (abs(est) < 1e-10) {
        est <- 0.0; z <- 0.0; p <- 1.0
      } else {
        z <- est / se; p <- 2.0 * stats::pnorm(-abs(z))
      }
    }
    ci_lo <- est - 1.96 * se; ci_hi <- est + 1.96 * se
    rows[[idx]] <- data.frame(
      scope = scope, metric = metric, family = fam_lbl, link = link_lbl,
      method = term_lbl, is_ref = is_ref,
      estimate = est, std_error = se, ci_lo = ci_lo, ci_hi = ci_hi,
      ratio_or = if (!is_ref && link_lbl %in% c("log", "logit")) exp(est) else NA_real_,
      ratio_lo = if (!is_ref && link_lbl %in% c("log", "logit")) exp(ci_lo) else NA_real_,
      ratio_hi = if (!is_ref && link_lbl %in% c("log", "logit")) exp(ci_hi) else NA_real_,
      z_value = z, p_value = p,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

extract_vc <- function(fit, scope, metric, fam_type) {
  vc <- glmmTMB::VarCorr(fit)$cond
  v_ds   <- if ("dataset" %in% names(vc)) as.numeric(attr(vc[["dataset"]], "stddev"))[1]^2 else 0.0
  v_dsm  <- if ("ds_method" %in% names(vc)) as.numeric(attr(vc[["ds_method"]], "stddev"))[1]^2 else 0.0
  v_seed <- if ("ds_seed" %in% names(vc)) as.numeric(attr(vc[["ds_seed"]], "stddev"))[1]^2 else 0.0
  v_obs <- if (fam_type == "binomial") {
    (pi^2) / 3.0
  } else if (fam_type == "beta") {
    1.0
  } else {
    phi_avg <- mean(stats::predict(fit, type = "disp"))
    trigamma(1.0 / max(phi_avg, 1e-6))
  }
  v_tot <- v_ds + v_dsm + v_seed + v_obs
  data.frame(
    scope = scope, metric = metric, family = fam_type,
    sd_dataset = sqrt(v_ds), sd_ds_method = sqrt(v_dsm), sd_ds_seed = sqrt(v_seed),
    icc_dataset = v_ds / v_tot, icc_ds_method = v_dsm / v_tot, icc_ds_seed = v_seed / v_tot,
    icc_total_re = (v_ds + v_dsm + v_seed) / v_tot,
    stringsAsFactors = FALSE
  )
}

real_ref_rmse <- mean(opt_list[["kepler_real"]]$test_rmse_post)
oracle_scales <- c(kepler = 0.005, kepler_real = real_ref_rmse, friedman_3layer = 1.000, sindy_3d = 0.050)
tpr_trials <- c(kepler = 2L, kepler_real = 2L, friedman_3layer = 5L, sindy_3d = 7L)
fpr_trials <- c(kepler = 8L, kepler_real = 6L, friedman_3layer = 5L, sindy_3d = 11L)

build_task_joint <- function(bm) {
  d_opt <- opt_list[[bm]]
  opt_df <- data.frame(
    dataset = bm,
    seed = as.integer(d_opt$seed),
    method = "Symbolic-LBBNN (Option A Final)",
    support_recovery = as.integer(d_opt$support_recovery),
    exact_strict = as.integer(if (bm == "friedman_3layer") d_opt$strict_exact_post else d_opt$exact_post),
    exact_func = as.integer(if (bm == "friedman_3layer") d_opt$functional_exact_post else d_opt$exact_post),
    var_tpr = as.numeric(d_opt$var_tpr),
    var_fpr = as.numeric(d_opt$var_fpr),
    test_rmse = pmax(as.numeric(d_opt$test_rmse_post), 1e-8),
    test_r2 = as.numeric(d_opt$test_r2_post),
    stringsAsFactors = FALSE
  )

  raw_b <- switch(
    bm,
    kepler = raw_kepler[raw_kepler$method != "Symbolic-LBBNN", , drop = FALSE],
    kepler_real = raw_real[raw_real$method != "Symbolic-LBBNN", , drop = FALSE],
    friedman_3layer = raw_nl[raw_nl$method != "Symbolic-LBBNN", , drop = FALSE],
    sindy_3d = raw_sindy[raw_sindy$method != "Symbolic-LBBNN", , drop = FALSE]
  )
  base_df <- data.frame(
    dataset = bm,
    seed = as.integer(raw_b$seed),
    method = as.character(raw_b$method),
    support_recovery = as.integer(if (bm == "friedman_3layer") raw_b$exact_var_recovery else raw_b$structural_recovery),
    exact_strict = as.integer(switch(bm, kepler = raw_b$exact_law, kepler_real = raw_b$exact_law, friedman_3layer = raw_b$strict_exact, sindy_3d = raw_b$exact_recovery)),
    exact_func = as.integer(switch(bm, kepler = raw_b$exact_law, kepler_real = raw_b$exact_law, friedman_3layer = raw_b$functional_exact, sindy_3d = raw_b$exact_recovery)),
    var_tpr = as.numeric(raw_b$var_tpr),
    var_fpr = as.numeric(raw_b$var_fpr),
    test_rmse = pmax(as.numeric(raw_b$test_rmse), 1e-8),
    test_r2 = as.numeric(raw_b$test_r2),
    stringsAsFactors = FALSE
  )
  res <- rbind(opt_df, base_df)
  n_tp <- tpr_trials[[bm]]; n_fp <- fpr_trials[[bm]]
  res$k_tpr <- pmin(n_tp, pmax(0L, as.integer(round(res$var_tpr * n_tp))))
  res$n_tpr <- n_tp
  res$k_fpr <- pmin(n_fp, pmax(0L, as.integer(round(res$var_fpr * n_fp))))
  res$n_fpr <- n_fp
  res$rel_rmse <- pmax(res$test_rmse / oracle_scales[[bm]], 1e-6)
  res$r2_clean <- pmin(pmax(res$test_r2, 1e-6), 1.0 - 1e-6)
  res
}

df_joint <- do.call(rbind, lapply(benchmarks, build_task_joint))
stopifnot(nrow(df_joint) == 3600L)
df_joint$dataset   <- factor(df_joint$dataset, levels = benchmarks)
df_joint$method    <- stats::relevel(factor(df_joint$method), ref = "Symbolic-LBBNN (Option A Final)")
df_joint$ds_method <- interaction(df_joint$dataset, df_joint$method, drop = TRUE)
df_joint$ds_seed   <- interaction(df_joint$dataset, df_joint$seed, drop = TRUE)

fit_joint_suite <- function(dat_j, scope_lbl, re_rhs) {
  f_es <- glmmTMB::glmmTMB(stats::as.formula(paste0("exact_strict ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = dat_j)
  stopifnot(is_valid_tmb(f_es))
  f_ef <- glmmTMB::glmmTMB(stats::as.formula(paste0("exact_func ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = dat_j)
  stopifnot(is_valid_tmb(f_ef))
  f_su <- glmmTMB::glmmTMB(stats::as.formula(paste0("support_recovery ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = dat_j)
  stopifnot(is_valid_tmb(f_su))
  f_fp <- glmmTMB::glmmTMB(stats::as.formula(paste0("cbind(k_fpr, n_fpr - k_fpr) ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = dat_j)
  stopifnot(is_valid_tmb(f_fp))
  f_tp <- glmmTMB::glmmTMB(stats::as.formula(paste0("cbind(k_tpr, n_tpr - k_tpr) ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = dat_j)
  stopifnot(is_valid_tmb(f_tp))

  f_rm <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0("rel_rmse ~ method + ", re_rhs)), dispformula = ~ dataset, family = stats::Gamma("log"), data = dat_j))
  if (!is_valid_tmb(f_rm)) f_rm <- glmmTMB::glmmTMB(stats::as.formula(paste0("rel_rmse ~ method + ", re_rhs)), dispformula = ~ 1, family = stats::Gamma("log"), data = dat_j)
  stopifnot(is_valid_tmb(f_rm))

  f_r2 <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0("r2_clean ~ method + ", re_rhs)), dispformula = ~ method, family = glmmTMB::beta_family("logit"), data = dat_j))
  if (!is_valid_tmb(f_r2)) f_r2 <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0("r2_clean ~ method + ", re_rhs)), dispformula = ~ dataset, family = glmmTMB::beta_family("logit"), data = dat_j))
  if (!is_valid_tmb(f_r2)) f_r2 <- glmmTMB::glmmTMB(stats::as.formula(paste0("r2_clean ~ method + ", re_rhs)), dispformula = ~ 1, family = glmmTMB::beta_family("logit"), data = dat_j)
  stopifnot(is_valid_tmb(f_r2))

  fe <- rbind(
    extract_fixef_cellmeans(f_es, scope_lbl, "exact_discovery_strict", "Binomial", "logit"),
    extract_fixef_cellmeans(f_ef, scope_lbl, "exact_discovery_functional", "Binomial", "logit"),
    extract_fixef_cellmeans(f_su, scope_lbl, "support_recovery", "Binomial", "logit"),
    extract_fixef_cellmeans(f_fp, scope_lbl, "var_fpr", "Binomial", "logit"),
    extract_fixef_cellmeans(f_tp, scope_lbl, "var_tpr", "Binomial", "logit"),
    extract_fixef_treatment(f_rm, scope_lbl, "rel_rmse", "Gamma", "log"),
    extract_fixef_treatment(f_r2, scope_lbl, "test_r2", "Beta", "logit")
  )
  fe$p_adj <- NA_real_
  for (mc in unique(fe$metric)) {
    idx <- which(fe$metric == mc & !fe$is_ref)
    fe$p_adj[idx] <- stats::p.adjust(fe$p_value[idx], method = "bonferroni")
  }
  vc <- rbind(
    extract_vc(f_es, scope_lbl, "exact_discovery_strict", "binomial"),
    extract_vc(f_ef, scope_lbl, "exact_discovery_functional", "binomial"),
    extract_vc(f_su, scope_lbl, "support_recovery", "binomial"),
    extract_vc(f_fp, scope_lbl, "var_fpr", "binomial"),
    extract_vc(f_tp, scope_lbl, "var_tpr", "binomial"),
    extract_vc(f_rm, scope_lbl, "rel_rmse", "gamma"),
    extract_vc(f_r2, scope_lbl, "test_r2", "beta")
  )
  list(fe = fe, vc = vc)
}

res_j_full <- fit_joint_suite(df_joint, "joint_4tasks_hierarchical", "(1 | dataset) + (1 | ds_method) + (1 | ds_seed)")
res_j_sens <- fit_joint_suite(df_joint, "joint_4tasks_seed_re", "(1 | dataset) + (1 | ds_seed)")

task_fe_list <- list()
for (bm in benchmarks) {
  db <- df_joint[df_joint$dataset == bm, , drop = FALSE]
  db$seed_f <- factor(db$seed)
  fit_b <- function(lhs, fam_obj, use_cell = TRUE, disp_f = ~ 1, metric_lbl, fam_lbl, link_lbl) {
    if (use_cell) {
      m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ 0 + method + (1 | seed_f)")), family = fam_obj, priors = p_sym_binom, data = db))
      if (!is_valid_tmb(m)) m <- glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ 0 + method")), family = fam_obj, priors = p_sym_binom, data = db)
      stopifnot(is_valid_tmb(m))
      extract_fixef_cellmeans(m, bm, metric_lbl, fam_lbl, link_lbl)
    } else {
      m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method + (1 | seed_f)")), dispformula = disp_f, family = fam_obj, data = db))
      if (!is_valid_tmb(m)) m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method + (1 | seed_f)")), dispformula = ~ 1, family = fam_obj, data = db))
      if (!is_valid_tmb(m)) m <- glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method")), dispformula = ~ 1, family = fam_obj, data = db)
      stopifnot(is_valid_tmb(m))
      extract_fixef_treatment(m, bm, metric_lbl, fam_lbl, link_lbl)
    }
  }
  fe_b <- rbind(
    fit_b("exact_strict", stats::binomial("logit"), TRUE, ~ 1, "exact_discovery_strict", "Binomial", "logit"),
    fit_b("exact_func", stats::binomial("logit"), TRUE, ~ 1, "exact_discovery_functional", "Binomial", "logit"),
    fit_b("support_recovery", stats::binomial("logit"), TRUE, ~ 1, "support_recovery", "Binomial", "logit"),
    fit_b("cbind(k_fpr, n_fpr - k_fpr)", stats::binomial("logit"), TRUE, ~ 1, "var_fpr", "Binomial", "logit"),
    fit_b("test_rmse", stats::Gamma("log"), FALSE, ~ method, "test_rmse", "Gamma", "log"),
    fit_b("r2_clean", glmmTMB::beta_family("logit"), FALSE, ~ method, "test_r2", "Beta", "logit")
  )
  fe_b$p_adj <- NA_real_
  for (mc in unique(fe_b$metric)) {
    idx <- which(fe_b$metric == mc & !fe_b$is_ref)
    fe_b$p_adj[idx] <- stats::p.adjust(fe_b$p_value[idx], method = "bonferroni")
  }
  task_fe_list[[bm]] <- fe_b
}

all_glmm_fe <- rbind(res_j_full$fe, res_j_sens$fe, do.call(rbind, task_fe_list))
write_csv_atomic(all_glmm_fe, file.path(out_dir, "glmm_final_4tasks_contrasts.csv"))
all_vc <- rbind(res_j_full$vc, res_j_sens$vc)
write_csv_atomic(all_vc, file.path(out_dir, "glmm_final_4tasks_varcomp.csv"))

txt_lines <- c(
  "==============================================================================",
  "Balanced 4-Task x 9-Method Joint GLMM Analysis: Symbolic-LBBNN (Option A Final)",
  sprintf("Immutable Production git_sha: %s", prod_sha),
  "Reference Method: Symbolic-LBBNN (Option A Final) | Tasks: kepler, sindy_3d, kepler_real, friedman_3layer",
  "Total Matched Observations: N = 3,600 (4 tasks x 9 methods x 100 seeds)",
  "All models verified converged (convergence == 0, pdHess == TRUE).",
  "==============================================================================",
  "",
  "--- 1. Hierarchical Joint GLMM: (1 | dataset) + (1 | ds_method) + (1 | ds_seed) ---",
  utils::capture.output(print(res_j_full$fe, digits = 4, row.names = FALSE)),
  "",
  "--- 2. Variance Components & ICCs (Hierarchical Joint GLMM) ---",
  utils::capture.output(print(res_j_full$vc, digits = 4, row.names = FALSE)),
  "",
  "--- 3. Sensitivity Joint GLMM (Seed RE only): (1 | dataset) + (1 | ds_seed) ---",
  utils::capture.output(print(res_j_sens$fe[res_j_sens$fe$metric %in% c("exact_discovery_strict", "exact_discovery_functional", "support_recovery", "var_fpr", "rel_rmse", "test_r2"), ], digits = 4, row.names = FALSE)),
  ""
)
for (bm in benchmarks) {
  txt_lines <- c(
    txt_lines,
    sprintf("--- 4.%d Per-Task GLMM (%s, M=100 seeds) ---", match(bm, benchmarks), bm),
    utils::capture.output(print(task_fe_list[[bm]], digits = 4, row.names = FALSE)),
    ""
  )
}
writeLines(txt_lines, file.path(out_dir, "glmm_final_4tasks.txt"))

# ------------------------------------------------------------------------------
# 5. Automated FINAL_REPORT.md
# ------------------------------------------------------------------------------
gate_sum_path <- file.path(out_dir, "snap_fix_gate_summary.csv")
gate_sum_df <- if (file.exists(gate_sum_path)) {
  utils::read.csv(gate_sum_path, stringsAsFactors = FALSE)
} else {
  NULL
}

fmt_pct_ci <- function(df_bm, mc) {
  r <- df_bm[df_bm$metric == mc, , drop = FALSE]
  if (nrow(r) == 0L) return("---")
  sprintf("%.1f%% [%.1f%%, %.1f%%]", 100 * r$mean, 100 * r$ci_lo, 100 * r$ci_hi)
}
fmt_num_ci <- function(df_bm, mc, d = 3L) {
  r <- df_bm[df_bm$metric == mc, , drop = FALSE]
  if (nrow(r) == 0L) return("---")
  fmt <- paste0("%.", d, "f [%.", d, "f, %.", d, "f]")
  sprintf(fmt, r$mean, r$ci_lo, r$ci_hi)
}
pick_examples <- function(bm) {
  d <- opt_list[[bm]]
  ex_col <- if (bm == "friedman_3layer") d$strict_exact_post else d$exact_post
  ok_idx <- which(ex_col == 1L)
  best_i <- if (length(ok_idx) > 0L) {
    if (bm %in% c("kepler", "kepler_real")) ok_idx[which.min(d$exp_err_post[ok_idx])]
    else ok_idx[which.min(d$test_rmse_post[ok_idx])]
  } else which.min(d$test_rmse_post)
  med_i <- which.min(abs(d$test_rmse_post - stats::median(d$test_rmse_post)))
  fail_idx <- which(ex_col == 0L)
  fail_i <- if (length(fail_idx) > 0L) fail_idx[which.max(d$test_rmse_post[fail_idx])] else NA_integer_
  list(best = d[best_i, ], median = d[med_i, ], fail = if (!is.na(fail_i)) d[fail_i, ] else NULL)
}

rep_lines <- c(
  "# Option A Final Evaluation — 4 × 100-Seed Suite, Matched Ablation & UQ Audit",
  "",
  sprintf("- **Branch & Immutable Commit:** `exp/pure-lrt-single-stage` @ `%s` (isolated from `feature/symbolic-bgnlm-lbbnn`, tag `backup/v12-complete-with-logic`, `results/`, `results_baselines/`, and `paper/`)", prod_sha),
  "- **Universal Single-Prior `C0` Hyperparameters:** `use_concrete = FALSE`, `rho_init = -3.5`, `std = 5.0` (uniform across all layers), `prior_sd_post = 5.0`, `var_mode = \"jeffreys_profile\"`, `epochs = 600`, `lr = 0.02` (`cosine`), `lambda_lr_mult = 2.5`, `burnin_frac = 0.0`, `kl_warmup_frac = 0.30`, `n_restarts = 3`, `elbo_mc_draws = 20`, `debias_epochs = 150`, `select_by = \"stage2_laplace\"`, `post_mode = \"unified_laplace_prune\"`.",
  "",
  "## 1. Phase 1 Root-Cause Confirmation & Verification Gate",
  "",
  "- **Root Causes Confirmed & Fixed in `R/train_symbolic_lbbnn.R`:**",
  "  1. Removed the `l_idx < n_hid` guard in `snap_bottom_up_laplace()`, enabling conditional MAP relaxation of correlated sibling parameters on **every** hidden layer `l_idx = 1..n_hid` via `polish_unlocked_weights(..., lbfgs_steps = 20L)` + exact ridge readout update.",
  "  2. Updated `count_unified_k_eff()` so each locked constant contributes `0.0` continuous df (`k_H0 = k_H1 - 1`), and recorded `snapped_rationals` *before* evaluating the conditional Laplace Bayes factor.",
  "  3. Added neuron-joint candidate evaluation (`kind = \"neuron_weights\"`, `k_H0 = k_H1 - m_r`) alongside single-edge candidates after discovering on Kepler Seed 10 that along the collinear scaling ridge `(w1, w2) = (1-eps)(1/3, 2/3)` compensated by affine readout `(-eps, 1+eps)`, 1-by-1 greedy hits an intermediate deviance valley (`dScore = -0.68`) whereas the joint hypothesis `(1/3, 2/3)` decisively beats `H1` (`dScore = +1.16`, `+4.15` once `b0 = 0`; passes `100/100` synthetic Kepler seeds while still rejecting false snaps on `kepler_real`).",
  "  4. Exported exact conjugate posterior covariance matrices `V_mat` and `sigma2_hat` in `post_train_laplace()$cov_info`."
)
if (!is.null(gate_sum_df)) {
  rep_lines <- c(
    rep_lines,
    "",
    "| Benchmark | $n$ | Support Rec. | Pre-Snap Exact | Post-Snap Exact | Func. Exact | Var TPR | Var FPR | Pre Exp Err → Post Exp Err | Mean RMSE | Mean Edges | `pi95_cov` | `nested_ok` |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  )
  for (i in seq_len(nrow(gate_sum_df))) {
    r <- gate_sum_df[i, ]
    exp_str <- if (is.na(r$mean_exp_err_post)) "---" else sprintf("%.5f → %.2e", r$mean_exp_err_pre, r$mean_exp_err_post)
    rep_lines <- c(rep_lines, sprintf(
      "| `%s` | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %s | %.5f | %.1f | %.3f | %.2f |",
      r$benchmark, r$n, r$support_rec, r$exact_pre, r$exact_post, r$func_exact_post,
      r$mean_var_tpr, r$mean_var_fpr, exp_str, r$mean_rmse_post, r$mean_edges,
      r$mean_pi95_cov, r$nested_rate
    ))
  }
}

rep_lines <- c(
  rep_lines,
  "",
  "## 2. 400/400 Audit Checklist",
  "",
  sprintf("- [x] **400 / 400 completed runs:** `100/100` seeds on `kepler`, `sindy_3d`, `kepler_real`, and `friedman_3layer`, all tagged with immutable `git_sha = %s`.", prod_sha),
  "- [x] **400 / 400 strict MPM nesting verified:** `all(nested_ok == TRUE)` across pre-snap and post-snap states (plus `160/160` in matched ablation).",
  "- [x] **Zero unexpected missing values:** `0` NAs/NaNs in structure, accuracy, or UQ metrics.",
  "- [x] **V12 train/test split parity verified:** `identical()` confirmed against `bench_kepler.R`, `bench_nonlinear.R`, and `bench_sindy_3d.R`.",
  "- [x] **All Joint & Per-Task `glmmTMB` models converged:** `convergence == 0` and `pdHess == TRUE` across all primary, sensitivity, and per-task fits.",
  "",
  "## 3. 100-Seed Option A Final Summary Metrics (Mean & 95% CI)",
  "",
  "| Benchmark | Raw Edges → Pre → Post | Raw Terms → Post | Var TPR | Var FPR | Support Rec. | Strict Exact (Pre → Post) | Functional Exact | Exp Err (Post) | Test RMSE (Post) | Test $R^2$ (Post) | Sec/Seed |",
  "|---|---|---|---|---|---|---|---|---|---|---|---|"
)
for (bm in benchmarks) {
  sb <- sum_final_df[sum_final_df$benchmark == bm, , drop = FALSE]
  ex_pre <- sb$mean[sb$metric == if (bm == "friedman_3layer") "strict_exact_pre" else "exact_pre"]
  ex_post_str <- fmt_pct_ci(sb, if (bm == "friedman_3layer") "strict_exact_post" else "exact_post")
  fn_post_str <- if (bm == "friedman_3layer") fmt_pct_ci(sb, "functional_exact_post") else ex_post_str
  exp_str <- if (bm %in% c("kepler", "kepler_real")) fmt_num_ci(sb, "exp_err_post", 4L) else "---"
  rep_lines <- c(rep_lines, sprintf(
    "| `%s` | %.2f → %.2f → %.2f | %.2f → %.2f | %.3f | %.4f | %s | %.1f%% → %s | %s | %s | %s | %s | %.1f |",
    bm,
    sb$mean[sb$metric == "raw_edges"], sb$mean[sb$metric == "pre_edges"], sb$mean[sb$metric == "edges"],
    sb$mean[sb$metric == "raw_terms"], sb$mean[sb$metric == "terms"],
    sb$mean[sb$metric == "var_tpr"], sb$mean[sb$metric == "var_fpr"],
    fmt_pct_ci(sb, "support_recovery"),
    100 * ex_pre, ex_post_str, fn_post_str, exp_str,
    fmt_num_ci(sb, "test_rmse_post", 4L),
    fmt_num_ci(sb, "test_r2_post", 4L),
    sb$mean[sb$metric == "sec"]
  ))
}

rep_lines <- c(
  rep_lines,
  "",
  "## 4. Side-by-Side Comparison vs. Option A Pre-Fix, V12 & All 8 Continuous Baselines ($M = 100$ Seeds)",
  "",
  "| Benchmark | Method | Support Rec. | Strict Exact | Functional Exact | Var TPR | Var FPR | Exp Err | Terms | Test RMSE | Test $R^2$ |",
  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)
for (i in seq_len(nrow(comp_df))) {
  r <- comp_df[i, ]
  rep_lines <- c(rep_lines, sprintf(
    "| `%s` | %s | %.3f | %.3f | %.3f | %.3f | %.4f | %s | %s | %.4f | %.4f |",
    r$benchmark, r$method,
    r$support_recovery, r$exact_discovery_strict, r$exact_discovery_functional,
    r$var_tpr, r$var_fpr,
    if (is.na(r$exp_err)) "---" else sprintf("%.4f", r$exp_err),
    if (is.na(r$n_terms)) "---" else sprintf("%.2f", r$n_terms),
    r$test_rmse, r$test_r2
  ))
}

rep_lines <- c(
  rep_lines,
  "",
  "## 5. Joint 4-Task × 9-Method Hierarchical GLMM Contrasts (`glmmTMB`, $N = 3,600$)",
  "",
  "Models use `(1 | dataset) + (1 | ds_method) + (1 | ds_seed)` (plus `(1 | dataset) + (1 | ds_seed)` sensitivity and per-task `(1 | seed_f)` fits in `glmm_final_4tasks.txt`), with `Symbolic-LBBNN (Option A Final)` as reference.",
  "",
  "| Metric (Family) | Baseline Method | Contrast $\\hat{\\beta}$ [95% CI] | Ratio / OR | Wald $z$ | Raw $p$ | Bonferroni $p$ |",
  "|---|---|---:|---:|---:|---:|---:|"
)
j_sub <- res_j_full$fe[res_j_full$fe$metric %in% c("exact_discovery_strict", "exact_discovery_functional", "support_recovery", "var_fpr", "rel_rmse", "test_r2") & !res_j_full$fe$is_ref, , drop = FALSE]
for (i in seq_len(nrow(j_sub))) {
  r <- j_sub[i, ]
  rep_lines <- c(rep_lines, sprintf(
    "| %s (%s) | %s | %+.3f [%+.3f, %+.3f] | %.3f | %+.2f | %.2e | %.2e |",
    r$metric, r$family, r$method, r$estimate, r$ci_lo, r$ci_hi, r$ratio_or, r$z_value, r$p_value, r$p_adj
  ))
}

rep_lines <- c(
  rep_lines,
  "",
  "## 6. Matched 10-Seed `C0` Stage-I vs. Stage-II Ablation (Seeds 1:10 × 4 Tasks)",
  "",
  "| Benchmark | Stage | Edges | Terms | Active Exp | Var TPR | Var FPR | Support Rec. | Strict Exact | Func Exact | Exp Err | Test RMSE | Test $R^2$ | `nested_ok` |",
  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)
for (i in seq_len(nrow(abl_sum_df))) {
  r <- abl_sum_df[i, ]
  rep_lines <- c(rep_lines, sprintf(
    "| `%s` | %s | %.2f | %.2f | %.2f | %.3f | %.4f | %.2f | %.2f | %.2f | %s | %.4f | %.4f | %.2f |",
    r$benchmark, r$stage, r$edges, r$terms, r$active_exp, r$var_tpr, r$var_fpr,
    r$support_recovery, r$strict_exact, r$functional_exact,
    if (is.na(r$exp_err)) "---" else sprintf("%.5f", r$exp_err),
    r$test_rmse, r$test_r2, r$nested_ok
  ))
}

rep_lines <- c(
  rep_lines,
  "",
  "## 7. 100-Seed Held-Out UQ Calibration & Sharpness Summary (Full-Covariance Cholesky VI + CAVI q*(sigma^2))",
  "",
  "| Benchmark | True $\\sigma_\\epsilon$ | $\\hat{\\sigma}_{\\text{post}}$ | 95% PI Coverage [95% CI] | 95% PI Width | Test NLL | Mean 95% CI Cov. | Mean 95% CI Width | $\\beta$ 95% CI Cov. ($n$) |",
  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
)
for (i in seq_len(nrow(uq_df))) {
  r <- uq_df[i, ]
  q_note <- if (r$benchmark == "sindy_3d") sprintf(" (q1=%.3f, q2=%.3f, q3=%.3f)", r$pi95_cov_q1, r$pi95_cov_q2, r$pi95_cov_q3) else ""
  rep_lines <- c(rep_lines, sprintf(
    "| `%s` | %s | %.4f | %.3f [%.3f, %.3f]%s | %.4f | %.4f | %s | %s | %s |",
    r$benchmark,
    if (is.na(r$true_sigma_eps)) "---" else sprintf("%.3f", r$true_sigma_eps),
    r$sigma_hat_mean,
    r$pi95_cov, r$pi95_cov_lo, r$pi95_cov_hi, q_note,
    r$pi95_width, r$test_nll,
    if (is.na(r$ci95_mean_cov)) "---" else sprintf("%.3f", r$ci95_mean_cov),
    if (is.na(r$ci95_mean_width)) "---" else sprintf("%.5f", r$ci95_mean_width),
    if (is.na(r$beta_ci95_cov)) "---" else sprintf("%.3f (%d)", r$beta_ci95_cov, r$beta_ci95_n)
  ))
}

rep_lines <- c(rep_lines, "", "## 8. Representative Discovered Formulas", "")
for (bm in benchmarks) {
  ex <- pick_examples(bm)
  rep_lines <- c(
    rep_lines,
    sprintf("### `%s`", bm),
    sprintf("- **Best (Seed %d | RMSE=%.4f | edges=%d):** `%s`", ex$best$seed, ex$best$test_rmse_post, ex$best$edges, ex$best$formula_post),
    sprintf("- **Median (Seed %d | RMSE=%.4f | edges=%d):** `%s`", ex$median$seed, ex$median$test_rmse_post, ex$median$edges, ex$median$formula_post),
    if (!is.null(ex$fail)) {
      sprintf("- **Failure Mode (Seed %d | RMSE=%.4f | edges=%d):** `%s`", ex$fail$seed, ex$fail$test_rmse_post, ex$fail$edges, ex$fail$formula_post)
    } else {
      "- **Failure Mode:** None (100/100 exact recovery)."
    },
    ""
  )
}

writeLines(rep_lines, file.path(out_dir, "FINAL_REPORT.md"))
message("[Phase 4 DONE] Wrote summary_100seeds.csv, uq_coverage_summary.csv, comparison_vs_v12_and_baselines.csv, glmm_final_4tasks.{txt,csv}, and FINAL_REPORT.md")
