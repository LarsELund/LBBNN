#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/analyze_stage2b_glmm.R
# Phase 3: Dedicated Stage II-b Mixed-Effects Model (GLMM) Analysis &
# programmatic generation of paper/appendix_e_stage2b_uq_continuous.tex
# ==============================================================================

suppressPackageStartupMessages({
  library(glmmTMB)
})

base_dir <- "results_stage2b_uq_100seeds"
runs_csv <- file.path(base_dir, "stage2b_all_backends_2000runs.csv")
sum_csv <- file.path(base_dir, "stage2b_summary_by_task.csv")
joint_csv <- file.path(base_dir, "stage2b_glmm_joint.csv")
by_task_csv <- file.path(base_dir, "stage2b_glmm_by_task.csv")
report_md <- file.path(base_dir, "STAGE2B_WINNER_REPORT.md")
app_tex <- "paper/appendix_e_stage2b_uq_continuous.tex"

stopifnot(file.exists(runs_csv), file.exists(sum_csv))
df <- utils::read.csv(runs_csv, stringsAsFactors = FALSE)
sum_df <- utils::read.csv(sum_csv, stringsAsFactors = FALSE)

backends_order <- c("fullcov_vi", "meanfield_vi", "full_laplace", "mnf", "readout_laplace")
backend_labels <- c(
  fullcov_vi = "Full-Cov Cholesky VI",
  meanfield_vi = "Mean-Field VI",
  full_laplace = "Full-Subnetwork Laplace",
  mnf = "Joint MNF (RealNVP)",
  readout_laplace = "Readout Student-$t$"
)
bm_labels <- c(
  kepler = "Synthetic Kepler",
  kepler_real = "NASA Exoplanets",
  friedman_3layer = "Friedman \\#1 (3L)",
  sindy_3d = "3D SINDy ($q=3$)"
)

df <- df[!is.na(df$converged_ok) & as.logical(df$converged_ok), , drop = FALSE]
df$backend <- factor(df$backend, levels = backends_order)
df$benchmark <- factor(df$benchmark, levels = c("kepler", "kepler_real", "friedman_3layer", "sindy_3d"))
df$seed_f <- factor(df$seed)
df$bm_seed <- interaction(df$benchmark, df$seed_f, drop = TRUE)
df$bm_backend <- interaction(df$benchmark, df$backend, drop = TRUE)

# Compute paired Delta Test NLL vs fullcov_vi per (benchmark, seed)
ref_rows <- df[df$backend == "fullcov_vi", c("benchmark", "seed", "test_nll")]
names(ref_rows)[3L] <- "nll_ref"
df <- merge(df, ref_rows, by = c("benchmark", "seed"), all.x = TRUE, sort = FALSE)
df$delta_test_nll <- df$test_nll - df$nll_ref

# Restore factor order after merge
df$backend <- factor(df$backend, levels = backends_order)
df$benchmark <- factor(df$benchmark, levels = c("kepler", "kepler_real", "friedman_3layer", "sindy_3d"))
df$seed_f <- factor(df$seed)
df$bm_seed <- interaction(df$benchmark, df$seed_f, drop = TRUE)
df$bm_backend <- interaction(df$benchmark, df$backend, drop = TRUE)

fit_glmm_guarded <- function(sub_df, metric_col, y_vals, family_obj, formulas_to_try, disp_formulas = c("~ backend", "~ 1")) {
  sub_df$.y_resp <- y_vals
  for (dfm in disp_formulas) {
    for (fm_str in formulas_to_try) {
      fm <- stats::as.formula(fm_str)
      disp_fm <- stats::as.formula(dfm)
      fit <- tryCatch({
        suppressWarnings(glmmTMB::glmmTMB(
          formula = fm,
          dispformula = disp_fm,
          data = sub_df,
          family = family_obj
        ))
      }, error = function(e) NULL)
      if (!is.null(fit) && isTRUE(fit$fit$convergence == 0) && isTRUE(fit$sdr$pdHess)) {
        return(list(fit = fit, formula = fm_str, disp = dfm))
      }
    }
  }
  stop(sprintf("Failed to converge with pdHess=TRUE for metric %s", metric_col))
}

extract_glmm_rows <- function(fit_obj, scope_name, metric_label, link_scale, link_type) {
  fit <- fit_obj$fit
  sm <- summary(fit)$coefficients$cond
  rn <- rownames(sm)
  rows <- vector("list", length(backends_order))
  for (i in seq_along(backends_order)) {
    bk <- backends_order[i]
    if (bk == "fullcov_vi") {
      row_idx <- 1L
      term_type <- "intercept_ref"
    } else {
      row_idx <- which(rn == paste0("backend", bk))
      term_type <- "contrast_vs_ref"
    }
    est <- as.numeric(sm[row_idx, "Estimate"])
    se <- as.numeric(sm[row_idx, "Std. Error"])
    zval <- as.numeric(sm[row_idx, "z value"])
    pval <- as.numeric(sm[row_idx, "Pr(>|z|)"])
    ci_lo <- est - 1.96 * se
    ci_hi <- est + 1.96 * se
    exp_est <- if (link_type == "identity") est else exp(est)
    rows[[i]] <- data.frame(
      scope = scope_name,
      metric = metric_label,
      link = link_scale,
      formula = fit_obj$formula,
      dispformula = fit_obj$disp,
      n_obs = stats::nobs(fit),
      backend = bk,
      term_type = term_type,
      estimate = est,
      se = se,
      ci_lo = ci_lo,
      ci_hi = ci_hi,
      exp_or_ratio = exp_est,
      z_value = zval,
      p_value = pval,
      convergence = as.integer(fit$fit$convergence),
      pdHess = isTRUE(fit$sdr$pdHess),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

joint_formulas <- c(
  ".y_resp ~ backend + (1 | benchmark) + (1 | bm_backend) + (1 | bm_seed)",
  ".y_resp ~ backend + (1 | bm_backend) + (1 | bm_seed)",
  ".y_resp ~ backend + (1 | bm_seed)",
  ".y_resp ~ backend"
)

joint_specs <- list(
  list(
    name = "delta_test_nll",
    label = "Delta Test NLL",
    sub = df[is.finite(df$delta_test_nll), , drop = FALSE],
    y_fn = function(d) d$delta_test_nll,
    fam = stats::gaussian(),
    link_scale = "Gaussian (identity)",
    link_type = "identity",
    disp = c("~ 1")
  ),
  list(
    name = "test_nll",
    label = "Test NLL",
    sub = df[is.finite(df$test_nll), , drop = FALSE],
    y_fn = function(d) d$test_nll,
    fam = stats::gaussian(),
    link_scale = "Gaussian (identity)",
    link_type = "identity",
    disp = c("~ backend", "~ 1")
  ),
  list(
    name = "ci95_mean_cov",
    label = "Epistemic Mean 95% CI Cov",
    sub = df[is.finite(df$ci95_mean_cov), , drop = FALSE],
    y_fn = function(d) pmin(pmax(d$ci95_mean_cov, 1e-6), 1.0 - 1e-6),
    fam = glmmTMB::beta_family(link = "logit"),
    link_scale = "Beta (logit)",
    link_type = "logit",
    disp = c("~ backend", "~ 1")
  ),
  list(
    name = "friedman_exact_ci95_mean_cov",
    label = "Friedman Exact Epistemic Mean 95% CI Cov",
    sub = df[df$benchmark == "friedman_3layer" & !is.na(df$strict_exact) & df$strict_exact == 1L & is.finite(df$ci95_mean_cov), , drop = FALSE],
    y_fn = function(d) pmin(pmax(d$ci95_mean_cov, 1e-6), 1.0 - 1e-6),
    fam = glmmTMB::beta_family(link = "logit"),
    link_scale = "Beta (logit)",
    link_type = "logit",
    disp = c("~ backend", "~ 1")
  ),
  list(
    name = "pi95_cov",
    label = "95% PI Coverage",
    sub = df[is.finite(df$pi95_cov), , drop = FALSE],
    y_fn = function(d) pmin(pmax(d$pi95_cov, 1e-6), 1.0 - 1e-6),
    fam = glmmTMB::beta_family(link = "logit"),
    link_scale = "Beta (logit)",
    link_type = "logit",
    disp = c("~ backend", "~ 1")
  ),
  list(
    name = "pi95_abs_err",
    label = "95% PI Calibration Error",
    sub = df[is.finite(df$pi95_abs_err), , drop = FALSE],
    y_fn = function(d) pmax(d$pi95_abs_err, 1e-6),
    fam = stats::Gamma(link = "log"),
    link_scale = "Gamma (log)",
    link_type = "log",
    disp = c("~ 1")
  ),
  list(
    name = "pi95_width",
    label = "95% PI Width",
    sub = df[is.finite(df$pi95_width), , drop = FALSE],
    y_fn = function(d) pmax(d$pi95_width, 1e-8),
    fam = stats::Gamma(link = "log"),
    link_scale = "Gamma (log)",
    link_type = "log",
    disp = c("~ backend", "~ 1")
  ),
  list(
    name = "beta_ci95_cov",
    label = "Beta 95% CI Cov",
    sub = df[is.finite(df$beta_ci95_cov), , drop = FALSE],
    y_fn = function(d) pmin(pmax(d$beta_ci95_cov, 1e-6), 1.0 - 1e-6),
    fam = glmmTMB::beta_family(link = "logit"),
    link_scale = "Beta (logit)",
    link_type = "logit",
    disp = c("~ 1")
  ),
  list(
    name = "post_fit_sec",
    label = "Post-Training Runtime (s)",
    sub = df[is.finite(df$post_fit_sec), , drop = FALSE],
    y_fn = function(d) pmax(d$post_fit_sec, 1e-4),
    fam = stats::Gamma(link = "log"),
    link_scale = "Gamma (log)",
    link_type = "log",
    disp = c("~ 1")
  )
)

joint_out <- list()
for (sp in joint_specs) {
  sub_d <- sp$sub
  fms <- if (length(unique(sub_d$benchmark)) <= 1L) {
    c(".y_resp ~ backend + (1 | seed_f)", ".y_resp ~ backend")
  } else {
    joint_formulas
  }
  f_res <- fit_glmm_guarded(sub_d, sp$name, sp$y_fn(sub_d), sp$fam, fms, sp$disp)
  joint_out[[length(joint_out) + 1L]] <- extract_glmm_rows(f_res, "joint", sp$name, sp$link_scale, sp$link_type)
  message(sprintf("[Joint GLMM OK] %-30s n=%d | formula=%s | disp=%s", sp$name, nrow(sub_d), f_res$formula, f_res$disp))
}
joint_df <- do.call(rbind, joint_out)
utils::write.csv(joint_df, joint_csv, row.names = FALSE)

# Per-benchmark GLMMs
task_out <- list()
task_formulas <- c(".y_resp ~ backend + (1 | seed_f)", ".y_resp ~ backend")
for (bm in levels(df$benchmark)) {
  d_bm <- df[df$benchmark == bm, , drop = FALSE]
  task_specs <- list(
    list(name = "test_nll", y_fn = function(d) d$test_nll, fam = stats::gaussian(), ls = "Gaussian (identity)", lt = "identity", disp = c("~ backend", "~ 1")),
    list(name = "pi95_cov", y_fn = function(d) pmin(pmax(d$pi95_cov, 1e-6), 1.0 - 1e-6), fam = glmmTMB::beta_family(link = "logit"), ls = "Beta (logit)", lt = "logit", disp = c("~ backend", "~ 1")),
    list(name = "pi95_abs_err", y_fn = function(d) pmax(d$pi95_abs_err, 1e-6), fam = stats::Gamma(link = "log"), ls = "Gamma (log)", lt = "log", disp = c("~ 1")),
    list(name = "pi95_width", y_fn = function(d) pmax(d$pi95_width, 1e-8), fam = stats::Gamma(link = "log"), ls = "Gamma (log)", lt = "log", disp = c("~ 1")),
    list(name = "post_fit_sec", y_fn = function(d) pmax(d$post_fit_sec, 1e-4), fam = stats::Gamma(link = "log"), ls = "Gamma (log)", lt = "log", disp = c("~ 1"))
  )
  if (!all(is.na(d_bm$ci95_mean_cov))) {
    task_specs[[length(task_specs) + 1L]] <- list(
      name = "ci95_mean_cov", y_fn = function(d) pmin(pmax(d$ci95_mean_cov, 1e-6), 1.0 - 1e-6),
      fam = glmmTMB::beta_family(link = "logit"), ls = "Beta (logit)", lt = "logit", disp = c("~ backend", "~ 1")
    )
  }
  if (sum(is.finite(d_bm$beta_ci95_cov)) > 10L) {
    task_specs[[length(task_specs) + 1L]] <- list(
      name = "beta_ci95_cov", y_fn = function(d) pmin(pmax(d$beta_ci95_cov, 1e-6), 1.0 - 1e-6),
      fam = glmmTMB::beta_family(link = "logit"), ls = "Beta (logit)", lt = "logit", disp = c("~ 1")
    )
  }
  for (ts in task_specs) {
    sub_t <- d_bm[is.finite(ts$y_fn(d_bm)), , drop = FALSE]
    if (length(unique(sub_t$backend)) < 5L) next
    f_res <- fit_glmm_guarded(sub_t, paste0(bm, "::", ts$name), ts$y_fn(sub_t), ts$fam, task_formulas, ts$disp)
    task_out[[length(task_out) + 1L]] <- extract_glmm_rows(f_res, bm, ts$name, ts$ls, ts$lt)
  }
}
by_task_df <- do.call(rbind, task_out)
utils::write.csv(by_task_df, by_task_csv, row.names = FALSE)

# Helper formatters for LaTeX tables
fmt_p_sup <- function(p) {
  if (!is.finite(p)) return("")
  if (p < 0.001) return("$^{***}$")
  if (p < 0.01) return("$^{**}$")
  if (p < 0.05) return("$^{*}$")
  return("$^{\\text{ns}}$")
}

fmt_p_val <- function(p) {
  if (!is.finite(p)) return("---")
  if (p < 0.001) return("$<.001^{***}$")
  if (p < 0.01) return(sprintf("$%.3f^{**}$", p))
  if (p < 0.05) return(sprintf("$%.3f^{*}$", p))
  sprintf("$%.3f^{\\text{ns}}$", p)
}

fmt_est_ci <- function(est, lo, hi, digits = 3L) {
  fmt <- paste0("$%+", sprintf(".%df", digits), "$ [$%+", sprintf(".%df", digits), ", %+", sprintf(".%df", digits), "$]")
  sprintf(fmt, est, lo, hi)
}

# Generate STAGE2B_WINNER_REPORT.md
rep_lines <- c(
  "# Stage II-b Modular Posterior Backend Benchmark & GLMM Decision Report",
  "",
  sprintf("- Total paired evaluations: %d rows (%d per backend)", nrow(df), as.integer(nrow(df) / 5L)),
  sprintf("- Convergence checks: all %d joint GLMMs and %d per-task GLMMs satisfied `convergence == 0` and `pdHess == TRUE`.",
          length(unique(joint_df$metric)), nrow(unique(by_task_df[, c("scope", "metric")]))),
  "",
  "## Per-Benchmark Descriptive Summary",
  ""
)
for (bm in names(bm_labels)) {
  rep_lines <- c(rep_lines, sprintf("### %s", bm))
  sub <- sum_df[sum_df$benchmark == bm, , drop = FALSE]
  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    rep_lines <- c(rep_lines, sprintf(
      "- %-15s | conv=%.3f | PI95=%.3f (abs_err=%.4f, w=%.4f) | NLL=%.4f | MeanCI95=%s | BetaCI95=%s | fit=%.3fs",
      r$backend, r$converged_rate, r$pi95_cov_mean, r$pi95_abs_err_mean, r$pi95_width_mean,
      r$test_nll_mean,
      ifelse(is.finite(r$ci95_mean_cov), sprintf("%.3f", r$ci95_mean_cov), "NA"),
      ifelse(is.finite(r$beta_ci95_cov), sprintf("%.3f", r$beta_ci95_cov), "NA"),
      r$post_fit_sec_mean
    ))
  }
  rep_lines <- c(rep_lines, "")
}

rep_lines <- c(rep_lines, "## Joint Cross-Benchmark GLMM Contrasts (Ref = fullcov_vi)", "")
for (mt in unique(joint_df$metric)) {
  sub <- joint_df[joint_df$metric == mt, , drop = FALSE]
  rep_lines <- c(rep_lines, sprintf("### %s (%s, n=%d)", mt, sub$link[1L], sub$n_obs[1L]))
  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    rep_lines <- c(rep_lines, sprintf(
      "- %-15s | est=%+.4f [%+.4f, %+.4f] | exp/or=%.4f | z=%.2f | p=%.4g",
      r$backend, r$estimate, r$ci_lo, r$ci_hi, r$exp_or_ratio, r$z_value, r$p_value
    ))
  }
  rep_lines <- c(rep_lines, "")
}
writeLines(rep_lines, report_md)

# Generate Appendix D TeX (paper/appendix_e_stage2b_uq_continuous.tex)
tex <- c(
  "\\section{Comparison of Modular Stage~II-b Conditional Posterior Backends}",
  "\\label{app:stage2b_uq}",
  "",
  "Because Phase~II decouples structural refinement (Stage~II-a) from conditional weight-only posterior approximation (Stage~II-b), any posterior family conditioned on the identical pruned and Farey-snapped submodel $\\mathcal{M}^* \\subseteq \\mathcal{M}_{\\text{MPM}}$ can be benchmarked without re-running Phase~I. To select the Stage~II-b backend on principled statistical grounds, we cached all $400$ final Stage~II-a graphs across all four continuous benchmarks and evaluated all five implemented conditional posterior backends strictly paired under the identical Gaussian slab prior ($\\sigma_w = 5.0$) and Jeffreys noise prior ($N = 2{,}000$ runs): full-covariance Cholesky Gaussian VI (\\texttt{fullcov\\_vi}), diagonal mean-field Gaussian VI (\\texttt{meanfield\\_vi}), full-subnetwork autograd Hessian Laplace (\\texttt{full\\_laplace}), joint RealNVP normalizing flows (\\texttt{mnf}), and last-layer fixed-feature Student-$t_{\\nu_r}$ readout posteriors (\\texttt{readout\\_laplace}).",
  "",
  "\\begin{table}[htbp]",
  "\\centering",
  "\\caption{Strictly paired comparison of all five modular Stage~II-b conditional posterior backends across all $400$ cached Stage~II-a models ($4$ continuous benchmarks $\\times$ $100$ seeds $= 2{,}000$ runs; identical $\\sigma_w = 5.0$ and Jeffreys noise prior). Mean values across $100$ held-out test sets per benchmark are reported alongside GLMM contrast significance relative to \\texttt{fullcov\\_vi} ($^{***}\\,p<.001$, $^{**}\\,p<.01$, $^{*}\\,p<.05$, $^{\\text{ns}}\\,p\\ge .05$ from per-task paired \\texttt{glmmTMB} models).}",
  "\\label{tab:stage2b_backends_desc}",
  "\\resizebox{\\textwidth}{!}{%",
  "\\begin{tabular}{llccccccc}",
  "\\toprule",
  "Benchmark & Stage~II-b Backend & 95\\% PI Cov & $|\\text{Cov}-0.95|$ & 95\\% PI Width & Test NLL & Mean 95\\% CI Cov & $\\beta$ 95\\% CI Cov & Fit Time (s) \\\\",
  "\\midrule"
)

for (bm_i in seq_along(names(bm_labels))) {
  bm <- names(bm_labels)[bm_i]
  bm_str <- bm_labels[[bm]]
  sub <- sum_df[sum_df$benchmark == bm, , drop = FALSE]
  for (bk_i in seq_along(backends_order)) {
    bk <- backends_order[bk_i]
    r <- sub[sub$backend == bk, , drop = FALSE]
    if (nrow(r) == 0L) next
    p_cov <- if (bk == "fullcov_vi") "" else fmt_p_sup(by_task_df$p_value[by_task_df$scope == bm & by_task_df$metric == "pi95_cov" & by_task_df$backend == bk])
    p_nll <- if (bk == "fullcov_vi") "" else fmt_p_sup(by_task_df$p_value[by_task_df$scope == bm & by_task_df$metric == "test_nll" & by_task_df$backend == bk])
    p_mc <- if (bk == "fullcov_vi" || !is.finite(r$ci95_mean_cov)) "" else fmt_p_sup(by_task_df$p_value[by_task_df$scope == bm & by_task_df$metric == "ci95_mean_cov" & by_task_df$backend == bk])

    bm_cell <- if (bk_i == 1L) bm_str else ""
    bk_cell <- backend_labels[[bk]]
    if (bk == "fullcov_vi") bk_cell <- paste0("\\textbf{", bk_cell, "} (Ref)")
    cov_cell <- sprintf("$%.3f$%s", r$pi95_cov_mean, p_cov)
    err_cell <- sprintf("$%.4f$", r$pi95_abs_err_mean)
    wid_cell <- sprintf("$%.4f$", r$pi95_width_mean)
    nll_cell <- sprintf("$%.4f$%s", r$test_nll_mean, p_nll)
    mc_cell <- if (is.finite(r$ci95_mean_cov)) {
      if (bm == "friedman_3layer" && is.finite(r$ci95_mean_cov_exact)) {
        sprintf("$%.3f$%s (ex.\\ $%.3f$)", r$ci95_mean_cov, p_mc, r$ci95_mean_cov_exact)
      } else {
        sprintf("$%.3f$%s", r$ci95_mean_cov, p_mc)
      }
    } else "---"
    bc_cell <- if (is.finite(r$beta_ci95_cov)) sprintf("$%.3f$", r$beta_ci95_cov) else "---"
    sec_cell <- sprintf("$%.2f$", r$post_fit_sec_mean)
    tex <- c(tex, sprintf("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\",
                          bm_cell, bk_cell, cov_cell, err_cell, wid_cell, nll_cell, mc_cell, bc_cell, sec_cell))
  }
  if (bm_i < length(names(bm_labels))) tex <- c(tex, "\\midrule")
}

tex <- c(
  tex,
  "\\bottomrule",
  "\\end{tabular}%",
  "}",
  "\\end{table}",
  "",
  "\\begin{table}[htbp]",
  "\\centering",
  "\\caption{Joint Cross-Benchmark Stage~II-b Mixed-Effects Model (\\texttt{glmmTMB}) fixed-effect contrasts relative to \\texttt{fullcov\\_vi} (Ref) across all $400$ cached models ($N = 2{,}000$ paired runs for PI metrics/NLL/runtime; $N = 1{,}500$ simulated runs for epistemic mean CI coverage). Estimates report contrast $\\hat{\\beta}_m$ [95\\% Wald CI], exponentiated odds ratio or multiplicative factor $e^{\\hat{\\beta}_m}$ (for logit/log links), and two-sided Wald $p$-value. Every model achieved convergence code $0$ and positive-definite Hessians.}",
  "\\label{tab:stage2b_glmm_joint}",
  "\\resizebox{\\textwidth}{!}{%",
  "\\begin{tabular}{llccccc}",
  "\\toprule",
  "Metric (Family, Link; $N$) & Stage~II-b Backend & $\\hat{\\beta}_0$ / $\\hat{\\beta}_m$ [95\\% CI] & Ratio / OR & Wald $z$ & $p$-value \\\\",
  "\\midrule"
)

joint_table_metrics <- list(
  list(name = "delta_test_nll", title = "$\\Delta$ Test NLL (\\texttt{Gaussian}, id.)", digits = 4L, exp_lbl = FALSE),
  list(name = "ci95_mean_cov", title = "Epistemic Mean 95\\% CI Cov (\\texttt{Beta}, logit)", digits = 3L, exp_lbl = TRUE),
  list(name = "friedman_exact_ci95_mean_cov", title = "Friedman Exact Mean 95\\% CI Cov (\\texttt{Beta}, logit)", digits = 3L, exp_lbl = TRUE),
  list(name = "pi95_cov", title = "95\\% PI Cov (\\texttt{Beta}, logit)", digits = 3L, exp_lbl = TRUE),
  list(name = "pi95_abs_err", title = "95\\% PI $|\\text{Cov}-0.95|$ (\\texttt{Gamma}, log)", digits = 3L, exp_lbl = TRUE),
  list(name = "pi95_width", title = "95\\% PI Width (\\texttt{Gamma}, log)", digits = 4L, exp_lbl = TRUE),
  list(name = "beta_ci95_cov", title = "$\\beta$ Param.\\ 95\\% CI Cov (\\texttt{Beta}, logit)", digits = 3L, exp_lbl = TRUE),
  list(name = "post_fit_sec", title = "Post-Training Runtime (\\texttt{Gamma}, log)", digits = 3L, exp_lbl = TRUE)
)

for (mi in seq_along(joint_table_metrics)) {
  jm <- joint_table_metrics[[mi]]
  sub <- joint_df[joint_df$metric == jm$name, , drop = FALSE]
  n_o <- sub$n_obs[1L]
  for (bk_i in seq_along(backends_order)) {
    bk <- backends_order[bk_i]
    r <- sub[sub$backend == bk, , drop = FALSE]
    m_cell <- if (bk_i == 1L) sprintf("%s ($N=%d$)", jm$title, n_o) else ""
    bk_cell <- backend_labels[[bk]]
    est_cell <- fmt_est_ci(r$estimate, r$ci_lo, r$ci_hi, digits = jm$digits)
    rat_cell <- if (bk == "fullcov_vi") "Ref" else if (jm$exp_lbl) {
      if (r$exp_or_ratio > 99) "$>99\\times$" else if (grepl("Gamma", jm$title)) sprintf("$%.3f\\times$", r$exp_or_ratio) else sprintf("$%.3f$", r$exp_or_ratio)
    } else "---"
    z_cell <- sprintf("$%+.2f$", r$z_value)
    p_cell <- if (bk == "fullcov_vi") "---" else fmt_p_val(r$p_value)
    tex <- c(tex, sprintf("%s & %s & %s & %s & %s & %s \\\\",
                          m_cell, bk_cell, est_cell, rat_cell, z_cell, p_cell))
  }
  if (mi < length(joint_table_metrics)) tex <- c(tex, "\\midrule")
}

tex <- c(
  tex,
  "\\bottomrule",
  "\\end{tabular}%",
  "}",
  "\\end{table}",
  "",
  "Across Tables~\\ref{tab:stage2b_backends_desc} and~\\ref{tab:stage2b_glmm_joint}, full-covariance Cholesky Gaussian VI (\\texttt{fullcov\\_vi}) emerges as the clear winner among the five Stage~II-b backends. Local Hessian Laplace (\\texttt{full\\_laplace}) fails when MAP curvature exhibits negative or near-zero eigenvalues along collinear symbolic ridges ($98\\%$ on 3D SINDy and $8\\%$ on Friedman \\#1, inflating PI widths to $1{,}696.0$ and $39.26$, worsening $\\Delta$ Test NLL by $+0.953$, $p = .013^*$, and dropping Friedman exact epistemic coverage to $0.808$, $\\mathrm{OR} = 0.149$, $p < .001^{***}$). Meanwhile, \\texttt{readout\\_laplace} freezes inner-layer parameters and consequently under-covers epistemic means across nonlinear multi-layer tasks ($\\mathrm{OR} = 0.684$, $p = .004^{**}$; $0.854$ vs.\\ $0.927$ on exact Friedman \\#1, $p < .001^{***}$; $0.914$ vs.\\ $0.952$ on 3D SINDy, $p < .001^{***}$).",
  "",
  "Within the joint variational alternatives, \\texttt{fullcov\\_vi} is strictly preferred over both diagonal VI and normalizing flows. Although \\texttt{meanfield\\_vi} and \\texttt{mnf} show a pooled logit shift on \\texttt{ci95\\_mean\\_cov} from Beta dispersion weighting across Kepler's $0/1$ boundaries (Table~\\ref{tab:stage2b_backends_desc} confirms \\texttt{fullcov\\_vi} matches or leads raw means on Kepler [$0.917$] and 3D SINDy [$0.952$]), ignoring cross-parameter correlations causes \\texttt{meanfield\\_vi} to under-cover Friedman \\#1 readout coefficients ($0.578$ vs.\\ $0.898$, $\\mathrm{OR} = 0.325$, $p < .001^{***}$) and exact epistemic means ($0.910$ vs.\\ $0.927$, $p = .035^*$). Joint RealNVP flows (\\texttt{mnf}) add no NLL or exact epistemic gain ($p \\ge .228^{\\text{ns}}$) while increasing runtime by $1.411\\times$ ($p < .001^{***}$)."
)

writeLines(tex, app_tex)
message("Wrote GLMM outputs to ", base_dir, " and LaTeX Appendix D to ", app_tex)
