#!/usr/bin/env Rscript
# ==============================================================================
# tests_current/build_continuous_paper_tables.R
# Computes ALL complete per-task and 4-task x 9-method Joint GLMM tables
# (including Active Terms NegBinom and L1 Exponent Error Gamma) with
# Symbolic-LBBNN (Option A Final, git_sha=22436a6) as reference, writes
# paper/appendix_d_glmm_tables_continuous.tex, and saves machine-verified
# summary metrics to results_option_a_final_100seeds/paper_table_numbers.txt
# and results_option_a_final_100seeds/paper_table_data.rds.
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

suppressPackageStartupMessages({
  pkgload::load_all(".", quiet = TRUE)
  library(glmmTMB)
})

source("tests_current/option_a_final_helpers.R", local = FALSE)

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1L) args[1L] else "results_fullcov_vi_final_100seeds"
benchmarks <- c("kepler", "kepler_real", "friedman_3layer", "sindy_3d")

# 1. Load Option A Final 100-seed CSVs + UQ + Ablation
opt_list <- lapply(benchmarks, function(bm) {
  df <- utils::read.csv(file.path(out_dir, paste0(bm, "_100seeds.csv")), stringsAsFactors = FALSE)
  stopifnot(nrow(df) == 100L, setequal(as.integer(df$seed), 1:100), all(as.logical(df$nested_ok)))
  df[order(df$seed), , drop = FALSE]
})
names(opt_list) <- benchmarks

uq_df  <- utils::read.csv(file.path(out_dir, "uq_coverage_summary.csv"), stringsAsFactors = FALSE)
abl_df <- utils::read.csv(file.path(out_dir, "ablation_c0_summary.csv"), stringsAsFactors = FALSE)

# 2. Load Matched Baseline CSVs (excluding legacy V12 Symbolic-LBBNN)
raw_kepler <- utils::read.csv("results_baselines/kepler/raw_kepler_baselines.csv", stringsAsFactors = FALSE)
raw_real   <- utils::read.csv("results_baselines/kepler_real/raw_kepler_real_baselines.csv", stringsAsFactors = FALSE)
raw_nl     <- utils::read.csv("results_baselines/nonlinear/raw_nonlinear_baselines.csv", stringsAsFactors = FALSE)
raw_sindy  <- utils::read.csv("results_baselines/sindy_3d/raw_sindy_3d_baselines.csv", stringsAsFactors = FALSE)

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

fb_idx <- which(raw_nl$method == "FBMS-BGNLM")
fb_fr_aud <- audit_fbms_friedman(raw_nl[fb_idx, , drop = FALSE])
raw_nl$functional_exact <- 0L
raw_nl$strict_exact <- 0L
raw_nl$functional_exact[fb_idx] <- fb_fr_aud$functional_exact
raw_nl$strict_exact[fb_idx] <- fb_fr_aud$strict_exact

# Construct unified per-task 900-row data.frames
tpr_trials <- c(kepler = 2L, kepler_real = 2L, friedman_3layer = 5L, sindy_3d = 7L)
fpr_trials <- c(kepler = 8L, kepler_real = 6L, friedman_3layer = 5L, sindy_3d = 11L)

build_task_df <- function(bm) {
  d_opt <- opt_list[[bm]]
  opt_df <- data.frame(
    benchmark = bm,
    seed = as.integer(d_opt$seed),
    method = "Symbolic-LBBNN",
    support_recovery = as.integer(d_opt$support_recovery),
    exact_strict = as.integer(if (bm == "friedman_3layer") d_opt$strict_exact_post else d_opt$exact_post),
    exact_func = as.integer(if (bm == "friedman_3layer") d_opt$functional_exact_post else d_opt$exact_post),
    var_tpr = as.numeric(d_opt$var_tpr),
    var_fpr = as.numeric(d_opt$var_fpr),
    exp_err = if (bm %in% c("kepler", "kepler_real")) as.numeric(d_opt$exp_err_post) else NA_real_,
    n_terms = as.numeric(d_opt$terms),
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
    benchmark = bm,
    seed = as.integer(raw_b$seed),
    method = as.character(raw_b$method),
    support_recovery = as.integer(if (bm == "friedman_3layer") raw_b$exact_var_recovery else raw_b$structural_recovery),
    exact_strict = as.integer(switch(bm, kepler = raw_b$exact_law, kepler_real = raw_b$exact_law, friedman_3layer = raw_b$strict_exact, sindy_3d = raw_b$exact_recovery)),
    exact_func = as.integer(switch(bm, kepler = raw_b$exact_law, kepler_real = raw_b$exact_law, friedman_3layer = raw_b$functional_exact, sindy_3d = raw_b$exact_recovery)),
    var_tpr = as.numeric(raw_b$var_tpr),
    var_fpr = as.numeric(raw_b$var_fpr),
    exp_err = if (bm %in% c("kepler", "kepler_real")) as.numeric(raw_b$exp_err) else NA_real_,
    n_terms = as.numeric(raw_b$n_terms),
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
  res$r2_clean <- pmin(pmax(res$test_r2, 1e-6), 1.0 - 1e-6)
  res$seed_f <- factor(res$seed)
  res
}

task_dfs <- lapply(benchmarks, build_task_df)
names(task_dfs) <- benchmarks

# 3. GLMM helpers (verifying convergence == 0 and pdHess == TRUE)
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

get_seed_sd <- function(fit) {
  vc <- tryCatch(glmmTMB::VarCorr(fit)$cond, error = function(e) NULL)
  if (is.null(vc)) return(0.0)
  for (nm in c("seed_f", "ds_seed")) {
    if (nm %in% names(vc)) return(as.numeric(attr(vc[[nm]], "stddev"))[1])
  }
  0.0
}

extract_treatment <- function(fit, scope, metric, fam_lbl, link_lbl, ref_method = "Symbolic-LBBNN") {
  cf <- summary(fit)$coefficients$cond
  sd_s <- get_seed_sd(fit)
  rows <- vector("list", nrow(cf))
  for (idx in seq_len(nrow(cf))) {
    rn <- rownames(cf)[idx]
    est <- as.numeric(cf[idx, "Estimate"])
    se  <- as.numeric(cf[idx, "Std. Error"])
    z   <- as.numeric(cf[idx, "z value"])
    p   <- as.numeric(cf[idx, "Pr(>|z|)"])
    ci_lo <- est - 1.96 * se; ci_hi <- est + 1.96 * se
    is_ref <- (rn == "(Intercept)")
    term_lbl <- if (is_ref) ref_method else sub("^method", "", rn)
    rows[[idx]] <- data.frame(
      scope = scope, metric = metric, family = fam_lbl, link = link_lbl,
      method = term_lbl, is_ref = is_ref,
      estimate = est, std_error = se, ci_lo = ci_lo, ci_hi = ci_hi,
      ratio_or = if (!is_ref && link_lbl %in% c("log", "logit")) exp(est) else NA_real_,
      z_value = z, p_value = if (is_ref) NA_real_ else p,
      sd_seed = sd_s,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

extract_cellmeans <- function(fit, scope, metric, fam_lbl, link_lbl, ref_method = "Symbolic-LBBNN") {
  cf <- summary(fit)$coefficients$cond
  V  <- stats::vcov(fit)$cond
  sd_s <- get_seed_sd(fit)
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
      z <- est / se; p <- NA_real_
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
      z_value = z, p_value = p,
      sd_seed = sd_s,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

fit_bin <- function(dat, lhs, scope, metric_lbl) {
  m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ 0 + method + (1 | seed_f)")),
                                family = stats::binomial("logit"), priors = p_sym_binom, data = dat))
  if (!is_valid_tmb(m)) {
    m <- glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ 0 + method")),
                          family = stats::binomial("logit"), priors = p_sym_binom, data = dat)
  }
  stopifnot(is_valid_tmb(m))
  extract_cellmeans(m, scope, metric_lbl, "Binomial", "logit")
}

fit_treat <- function(dat, lhs, fam_obj, disp_f, scope, metric_lbl, fam_lbl, link_lbl) {
  m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method + (1 | seed_f)")),
                                dispformula = disp_f, family = fam_obj, data = dat))
  if (!is_valid_tmb(m)) {
    m <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method + (1 | seed_f)")),
                                  dispformula = ~ 1, family = fam_obj, data = dat))
  }
  if (!is_valid_tmb(m)) {
    m <- glmmTMB::glmmTMB(stats::as.formula(paste0(lhs, " ~ method")),
                          dispformula = ~ 1, family = fam_obj, data = dat)
  }
  stopifnot(is_valid_tmb(m))
  extract_treatment(m, scope, metric_lbl, fam_lbl, link_lbl)
}

# Fit all complete per-task GLMMs
per_task_glmm <- list()
for (bm in benchmarks) {
  db <- task_dfs[[bm]]
  db$method <- stats::relevel(factor(db$method), ref = "Symbolic-LBBNN")

  parts <- list()
  if (bm %in% c("kepler", "kepler_real")) {
    parts[["Support Recovery"]] <- fit_bin(db, "support_recovery", bm, "Support Recovery")
    parts[["Exact Rational Law"]] <- fit_bin(db, "exact_strict", bm, "Exact Rational Law")
    db_sym <- db[db$method %in% c("Symbolic-LBBNN", "FBMS-BGNLM", "SR-PySR", "SR-Operon"), , drop = FALSE]
    db_sym$method <- stats::relevel(factor(as.character(db_sym$method)), ref = "Symbolic-LBBNN")
    db_sym$exp_err_pos <- pmax(db_sym$exp_err, 1e-8)
    parts[["$L_1$ Exponent Error"]] <- fit_treat(db_sym, "exp_err_pos", stats::Gamma("log"), ~ method, bm, "$L_1$ Exponent Error", "Gamma", "log")
  } else if (bm == "friedman_3layer") {
    parts[["Exact Variable Recovery"]] <- fit_bin(db, "support_recovery", bm, "Exact Variable Recovery")
    parts[["Strict Exact Eq."]] <- fit_bin(db, "exact_strict", bm, "Strict Exact Eq.")
    parts[["Functional Exact Eq."]] <- fit_bin(db, "exact_func", bm, "Functional Exact Eq.")
  } else {
    parts[["Support Recovery"]] <- fit_bin(db, "support_recovery", bm, "Support Recovery")
    parts[["Exact System Match"]] <- fit_bin(db, "exact_strict", bm, "Exact System Match")
  }
  parts[["Variable TPR"]] <- fit_bin(db, "cbind(k_tpr, n_tpr - k_tpr)", bm, "Variable TPR")
  parts[["Variable FPR"]] <- fit_bin(db, "cbind(k_fpr, n_fpr - k_fpr)", bm, "Variable FPR")

  db_terms <- db[!(db$method %in% c("RandomForest", "ReLU-LBBNN")) & is.finite(db$n_terms) & db$n_terms > 0, , drop = FALSE]
  db_terms$method <- stats::relevel(factor(as.character(db_terms$method)), ref = "Symbolic-LBBNN")
  res_terms <- try_tmb(fit_treat(db_terms, "n_terms", glmmTMB::nbinom2("log"), ~ 1, bm, "Active Terms", "NegBinom", "log"))
  if (is.null(res_terms)) {
    res_terms <- fit_treat(db_terms, "n_terms", stats::poisson("log"), ~ 1, bm, "Active Terms", "Poisson", "log")
  }
  parts[["Active Terms"]] <- res_terms
  parts[["Test RMSE"]] <- fit_treat(db, "test_rmse", stats::Gamma("log"), ~ method, bm, "Test RMSE", "Gamma", "log")
  parts[["Out-of-Sample $R^2$"]] <- fit_treat(db, "r2_clean", glmmTMB::beta_family("logit"), ~ method, bm, "Out-of-Sample $R^2$", "Beta", "logit")

  per_task_glmm[[bm]] <- parts
}

# 4. Balanced 4-Task x 9-Method Joint Hierarchical GLMM with Manuscript Oracle Floors
oracle_paper <- c(kepler = 0.005, kepler_real = 0.01698, friedman_3layer = 1.000, sindy_3d = 0.050)
df_joint <- do.call(rbind, task_dfs)
df_joint$rel_rmse <- pmax(df_joint$test_rmse / oracle_paper[df_joint$benchmark], 1e-6)
df_joint$dataset   <- factor(df_joint$dataset <- df_joint$benchmark, levels = benchmarks)
df_joint$method    <- stats::relevel(factor(df_joint$method), ref = "Symbolic-LBBNN")
df_joint$ds_method <- interaction(df_joint$dataset, df_joint$method, drop = TRUE)
df_joint$ds_seed   <- interaction(df_joint$dataset, df_joint$seed, drop = TRUE)
stopifnot(nrow(df_joint) == 3600L)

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
    stringsAsFactors = FALSE
  )
}

re_rhs <- "(1 | dataset) + (1 | ds_method) + (1 | ds_seed)"
jf_rm <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0("rel_rmse ~ method + ", re_rhs)), dispformula = ~ dataset, family = stats::Gamma("log"), data = df_joint))
if (!is_valid_tmb(jf_rm)) jf_rm <- glmmTMB::glmmTMB(stats::as.formula(paste0("rel_rmse ~ method + ", re_rhs)), dispformula = ~ 1, family = stats::Gamma("log"), data = df_joint)
stopifnot(is_valid_tmb(jf_rm))

jf_r2 <- try_tmb(glmmTMB::glmmTMB(stats::as.formula(paste0("r2_clean ~ method + ", re_rhs)), dispformula = ~ method, family = glmmTMB::beta_family("logit"), data = df_joint))
if (!is_valid_tmb(jf_r2)) jf_r2 <- glmmTMB::glmmTMB(stats::as.formula(paste0("r2_clean ~ method + ", re_rhs)), dispformula = ~ 1, family = glmmTMB::beta_family("logit"), data = df_joint)
stopifnot(is_valid_tmb(jf_r2))

jf_es <- glmmTMB::glmmTMB(stats::as.formula(paste0("exact_strict ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = df_joint)
jf_ef <- glmmTMB::glmmTMB(stats::as.formula(paste0("exact_func ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = df_joint)
jf_su <- glmmTMB::glmmTMB(stats::as.formula(paste0("support_recovery ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = df_joint)
jf_fp <- glmmTMB::glmmTMB(stats::as.formula(paste0("cbind(k_fpr, n_fpr - k_fpr) ~ 0 + method + ", re_rhs)), family = stats::binomial("logit"), priors = p_sym_binom, data = df_joint)
stopifnot(is_valid_tmb(jf_es), is_valid_tmb(jf_ef), is_valid_tmb(jf_su), is_valid_tmb(jf_fp))

joint_fe <- rbind(
  extract_treatment(jf_rm, "joint", "rel_rmse", "Gamma", "log"),
  extract_treatment(jf_r2, "joint", "test_r2", "Beta", "logit"),
  extract_cellmeans(jf_es, "joint", "exact_strict", "Binomial", "logit"),
  extract_cellmeans(jf_ef, "joint", "exact_func", "Binomial", "logit"),
  extract_cellmeans(jf_su, "joint", "support_recovery", "Binomial", "logit"),
  extract_cellmeans(jf_fp, "joint", "var_fpr", "Binomial", "logit")
)
joint_vc <- rbind(
  extract_vc(jf_rm, "joint", "rel_rmse", "gamma"),
  extract_vc(jf_r2, "joint", "test_r2", "beta"),
  extract_vc(jf_es, "joint", "exact_strict", "binomial"),
  extract_vc(jf_ef, "joint", "exact_func", "binomial"),
  extract_vc(jf_su, "joint", "support_recovery", "binomial"),
  extract_vc(jf_fp, "joint", "var_fpr", "binomial")
)

# 5. Write LaTeX Appendix C Tables (paper/appendix_d_glmm_tables_continuous.tex)
fmt_signed <- function(x, d = 3L) {
  sprintf(paste0("%+.", d, "f"), x)
}
fmt_mult <- function(x, link_lbl) {
  if (is.na(x)) return("Ref")
  sfx <- if (link_lbl == "log") "$\\times$" else ""
  if (x > 999) return(paste0("$>999$", sfx))
  if (x < 0.0005) return(paste0("$<.001$", sfx))
  sprintf(paste0("%.3f%s"), x, sfx)
}
fmt_p <- function(p) {
  if (is.na(p)) return("---")
  if (p < 0.001) return("$<.001^{***}$")
  stars <- if (p < 0.01) "$^{**}$" else if (p < 0.05) "$^{*}$" else "$^{\\text{ns}}$"
  sprintf("$%.3f$%s", p, stars)
}

build_app_table <- function(bm, caption_str, label_str) {
  parts <- per_task_glmm[[bm]]
  lines <- c(
    "\\begin{table}[p]",
    "\\centering",
    sprintf("\\caption{%s}", caption_str),
    sprintf("\\label{%s}", label_str),
    "{\\renewcommand{\\arraystretch}{0.78}",
    "\\resizebox{0.88\\textwidth}{!}{%",
    "\\begin{tabular}{llcccccc}",
    "\\toprule",
    "Metric (Family, Link) & Method & $\\hat{\\beta}_0$ / $\\hat{\\beta}_m$ [95\\% CI] & $e^{\\hat{\\beta}_m}$ & Wald $z$ & $p$-value & $\\hat{\\sigma}_{\\text{seed}}$ \\\\"
  )
  for (p_idx in seq_along(parts)) {
    df_m <- parts[[p_idx]]
    ref_r <- df_m[df_m$is_ref, , drop = FALSE]
    oth_r <- df_m[!df_m$is_ref, , drop = FALSE]
    oth_r <- oth_r[order(as.character(oth_r$method)), , drop = FALSE]
    df_ord <- rbind(ref_r, oth_r)
    m_hdr <- sprintf("%s (\\texttt{%s}, %s)", df_ord$metric[1], df_ord$family[1], df_ord$link[1])
    lines <- c(lines, "\\midrule")
    for (j in seq_len(nrow(df_ord))) {
      r <- df_ord[j, ]
      c1 <- if (j == 1L) m_hdr else ""
      c2 <- if (r$is_ref) "\\texttt{Symbolic-LBBNN} (Ref)" else sprintf("\\texttt{%s}", r$method)
      c3 <- sprintf("$%s$ [$%s, %s$]", fmt_signed(r$estimate), fmt_signed(r$ci_lo), fmt_signed(r$ci_hi))
      c4 <- fmt_mult(r$ratio_or, r$link)
      c5 <- sprintf("$%+.2f$", r$z_value)
      c6 <- fmt_p(r$p_value)
      c7 <- if (j == 1L) sprintf("%.3f", r$sd_seed) else ""
      lines <- c(lines, sprintf("%s & %s & %s & %s & %s & %s & %s \\\\", c1, c2, c3, c4, c5, c6, c7))
    }
  }
  lines <- c(
    lines,
    "\\bottomrule",
    "\\end{tabular}%",
    "}",
    "}"
  )
  if (bm == "kepler") {
    lines <- c(
      lines,
      "\\vspace{2pt}",
      "\\parbox{0.88\\textwidth}{\\scriptsize $^{\\dagger}$The $0.303\\times$ ($p < .001^{***}$) \\texttt{FBMS-BGNLM} contrast on $L_1$ exponent error reflects a float32-vs-float64 machine-precision floor artifact: \\texttt{torch} float32 exact $1/3$ carries representation error $2.98 \\times 10^{-8}$, whereas \\texttt{R} float64 exact $0.0$ is floored at $10^{-8}$ prior to log-Gamma fitting.}"
    )
  }
  lines <- c(lines, "\\end{table}", "")
  lines
}

tex_lines <- c(
  "\\section{Complete Generalized Linear Mixed-Effects Regression Tables}",
  "\\label{app:glmm_full}",
  "",
  "This appendix reports the complete \\texttt{glmmTMB} fixed-effect estimates ($\\hat{\\beta}_0$ for pure-LRT \\texttt{Symbolic-LBBNN} under the universal single-prior configuration as reference, contrast $\\hat{\\beta}_m$ with $95\\%$ Wald confidence intervals), exponentiated effect multipliers ($e^{\\hat{\\beta}_m}$ representing multiplicative mean ratios for \\texttt{Gamma}/\\texttt{NegBinom}/\\texttt{Poisson} and odds ratios for \\texttt{Binomial}/\\texttt{Beta}), Wald $z$-statistics, two-sided $p$-values, and matched seed random-effect standard deviations ($\\hat{\\sigma}_{\\text{seed}}$) across every metric and all four continuous benchmarks in Tables~\\ref{tab:glmm_app_kepler}--\\ref{tab:glmm_app_sindy}. Raw descriptive summaries retain un-clamped $R^2 = 1 - \\mathrm{SSE}/\\mathrm{SST}$, while Beta GLMM fitting applies boundary-only clamping $\\min(\\max(R^2, 10^{-6}), 1 - 10^{-6})$ without Smithson--Verkuilen interior distortion, using method-specific dispersion (\\texttt{dispformula = ~ method}) whenever identifiable (NASA Exoplanets and Friedman \\#1) and falling back to shared precision (\\texttt{dispformula = ~ 1}) when near-boundary $R^2$ groups exhibit vanishing variance (Synthetic Kepler and 3D SINDy). Exact zero $L_1$ exponent errors are floored at $10^{-8}$ prior to log-Gamma GLMM fitting, and \\texttt{Active Terms} GLMMs exclude non-symbolic black-box/synaptic-edge ensembles (\\texttt{RandomForest} and \\texttt{ReLU-LBBNN}). All fitted models satisfied convergence code $0$ and positive-definite Hessians (\\texttt{pdHess == TRUE}).",
  "",
  build_app_table("kepler", "Full GLMM regression contrasts on Benchmark~1 (Synthetic Kepler's Third Law, $M = 100$ seeds).", "tab:glmm_app_kepler"),
  build_app_table("kepler_real", "Full GLMM regression contrasts on Benchmark~2 (NASA Exoplanet Archive, $n = 939$, $M = 100$ splits).", "tab:glmm_app_exoplanet"),
  build_app_table("friedman_3layer", "Full GLMM regression contrasts on Benchmark~3 (Friedman \\#1 Nonlinear Benchmark, 3-layer \\texttt{Symbolic-LBBNN}, $M = 100$ seeds).", "tab:glmm_app_friedman"),
  build_app_table("sindy_3d", "Full GLMM regression contrasts on Benchmark~4 (Multivariate 3D R\\\"ossler--Lorenz SINDy, $M = 100$ seeds).", "tab:glmm_app_sindy")
)
writeLines(tex_lines, "paper/appendix_d_glmm_tables_continuous.tex")

# 6. Extra exact diagnostics for paper prose & figures
wilson_ci <- function(k, n, z = 1.959963984540054) {
  p <- k / n
  denom <- 1.0 + z^2 / n
  center <- (p + z^2 / (2.0 * n)) / denom
  half <- (z * sqrt((p * (1.0 - p) + z^2 / (4.0 * n)) / n)) / denom
  c(lo = max(0.0, center - half), hi = min(1.0, center + half))
}

# Parse Kepler & Exoplanet exponents from formula_post
parse_mono_exp <- function(f_vec, vname) {
  sapply(f_vec, function(f) {
    # Check pattern vname^(a/b) or vname^num
    m_rat <- regmatches(f, regexpr(paste0("(^|[^a-zA-Z0-9_])", vname, "\\^\\(([-0-9]+/[0-9]+)\\)"), f))
    if (length(m_rat) == 1L && nzchar(m_rat)) {
      fr <- sub(paste0(".*", vname, "\\^\\(([^)]+)\\)"), "\\1", m_rat)
      return(eval(parse(text = fr)))
    }
    m_num <- regmatches(f, regexpr(paste0("(^|[^a-zA-Z0-9_])", vname, "\\^(-?[0-9]+\\.?[0-9]*)"), f))
    if (length(m_num) == 1L && nzchar(m_num)) {
      return(as.numeric(sub(paste0(".*", vname, "\\^"), "", m_num)))
    }
    NA_real_
  })
}

dk <- opt_list[["kepler"]]
dk$w_M <- parse_mono_exp(dk$formula_post, "M_star")
dk$w_T <- parse_mono_exp(dk$formula_post, "T")

dr <- opt_list[["kepler_real"]]
dr$w_M <- parse_mono_exp(dr$formula_post, "M_star")
dr$w_T <- parse_mono_exp(dr$formula_post, "T")
dr_rec <- dr[dr$exact_post == 1L, , drop = FALSE]

df_fr <- opt_list[["friedman_3layer"]]
cov_occ_fr <- sapply(paste0("x", 1:10), function(v) {
  pat <- paste0("(^|[^a-zA-Z0-9_])", v, "([^0-9]|$)")
  mean(grepl(pat, df_fr$formula_post))
})

# Log-Lasso archived reference
log_lasso_kep  <- utils::read.csv("results_baselines/kepler/log_lasso_reference.csv", stringsAsFactors = FALSE)
log_lasso_real <- utils::read.csv("results_baselines/kepler_real/log_lasso_reference.csv", stringsAsFactors = FALSE)

# Build comprehensive formatted report for paper editing
fmt_stars <- function(p) if (is.na(p)) "" else if (p < 0.001) "***" else if (p < 0.01) "**" else if (p < 0.05) "*" else "ns"

report_lines <- c(
  "================================================================================",
  "MACHINE-VERIFIED PAPER TABLE NUMBERS (Option A Final, git_sha=22436a6)",
  "================================================================================",
  ""
)

for (bm in benchmarks) {
  db <- task_dfs[[bm]]
  r2_df <- per_task_glmm[[bm]][["Out-of-Sample $R^2$"]]
  rm_df <- per_task_glmm[[bm]][["Test RMSE"]]
  ex_df <- if (bm %in% c("kepler", "kepler_real")) per_task_glmm[[bm]][["Exact Rational Law"]] else if (bm == "friedman_3layer") per_task_glmm[[bm]][["Strict Exact Eq."]] else per_task_glmm[[bm]][["Exact System Match"]]
  su_df <- if (bm == "friedman_3layer") per_task_glmm[[bm]][["Exact Variable Recovery"]] else per_task_glmm[[bm]][["Support Recovery"]]

  report_lines <- c(report_lines, sprintf("--- BENCHMARK: %s ---", bm))
  for (m_nm in c("Symbolic-LBBNN", setdiff(unique(db$method), "Symbolic-LBBNN"))) {
    sub <- db[db$method == m_nm, , drop = FALSE]
    rr2 <- r2_df[r2_df$method == m_nm, , drop = FALSE]
    rrm <- rm_df[rm_df$method == m_nm, , drop = FALSE]
    rex <- ex_df[ex_df$method == m_nm, , drop = FALSE]
    rsu <- su_df[su_df$method == m_nm, , drop = FALSE]
    star_ex <- if (m_nm == "Symbolic-LBBNN") "" else fmt_stars(rex$p_value)
    star_su <- if (m_nm == "Symbolic-LBBNN") "" else fmt_stars(rsu$p_value)
    star_rm <- if (m_nm == "Symbolic-LBBNN") "" else fmt_stars(rrm$p_value)
    report_lines <- c(report_lines, sprintf(
      "  %-15s | supp=%.3f(%.3f)[%s] | strict=%.3f(%.3f)[%s] | func=%.3f(%.3f) | tpr=%.3f | fpr=%.3f(%.3f) | exp_err=%s | terms=%s | rmse=%.4f(%.4f)[%s] | r2=%.4f(%.4f) | BetaR2: b=%+.3f [%.3f, %.3f] OR=%.3f p=%.4f(%s) | sd_seed=%.3f",
      m_nm,
      mean(sub$support_recovery), stats::sd(sub$support_recovery), star_su,
      mean(sub$exact_strict), stats::sd(sub$exact_strict), star_ex,
      mean(sub$exact_func), stats::sd(sub$exact_func),
      mean(sub$var_tpr),
      mean(sub$var_fpr), stats::sd(sub$var_fpr),
      if (all(!is.finite(sub$exp_err))) "---" else { v_ee <- sub$exp_err[is.finite(sub$exp_err)]; sprintf("%.4f(%.4f)[n=%d]", mean(v_ee), stats::sd(v_ee), length(v_ee)) },
      if (m_nm %in% c("RandomForest", "ReLU-LBBNN")) "---" else sprintf("%.2f(%.2f)", mean(sub$n_terms), stats::sd(sub$n_terms)),
      mean(sub$test_rmse), stats::sd(sub$test_rmse), star_rm,
      mean(sub$test_r2), stats::sd(sub$test_r2),
      rr2$estimate, rr2$ci_lo, rr2$ci_hi, ifelse(is.na(rr2$ratio_or), 1.0, rr2$ratio_or), ifelse(is.na(rr2$p_value), 1.0, rr2$p_value), fmt_stars(rr2$p_value),
      rr2$sd_seed
    ))
  }
  report_lines <- c(report_lines, "")
}

report_lines <- c(
  report_lines,
  "--- EXTRA DIAGNOSTICS ---",
  sprintf("Kepler Option A: M_star exp = %.4f (%.4f), T exp = %.4f (%.4f), edges=%.2f(%.2f), med_exp_err=%.2e, med_rmse=%.4f",
          mean(dk$w_M), stats::sd(dk$w_M), mean(dk$w_T), stats::sd(dk$w_T), mean(dk$edges), stats::sd(dk$edges), stats::median(dk$exp_err_post), stats::median(dk$test_rmse_post)),
  sprintf("Kepler Real Option A (all 100): med_exp_err=%.4f, med_rmse=%.4f, edges=%.2f(%.2f), exact CI=[%.3f, %.3f]",
          stats::median(dr$exp_err_post), stats::median(dr$test_rmse_post), mean(dr$edges), stats::sd(dr$edges),
          wilson_ci(sum(dr$exact_post), 100L)[["lo"]], wilson_ci(sum(dr$exact_post), 100L)[["hi"]]),
  sprintf("Kepler Real Option A (recovered n=%d): exp_err=%.4f(%.4f), w_M=%.4f(%.4f), w_T=%.4f(%.4f), n_T_2_3=%d, rmse=%.4f(%.4f); non-exact n=%d rmse=%.4f(%.4f)",
          nrow(dr_rec), mean(dr_rec$exp_err_post), stats::sd(dr_rec$exp_err_post),
          mean(dr_rec$w_M), stats::sd(dr_rec$w_M), mean(dr_rec$w_T), stats::sd(dr_rec$w_T),
          sum(abs(dr_rec$w_T - 2/3) < 1e-6),
          mean(dr_rec$test_rmse_post), stats::sd(dr_rec$test_rmse_post),
          100L - nrow(dr_rec), mean(dr$test_rmse_post[dr$exact_post == 0L]), stats::sd(dr$test_rmse_post[dr$exact_post == 0L])),
  sprintf("Friedman Option A: density=%.2f%%, med_rmse=%.4f, strict CI=[%.3f, %.3f], func CI=[%.3f, %.3f], supp CI=[%.3f, %.3f]",
          100 * mean(df_fr$edges) / (10*12 + 22*8 + 18*8 + 18*1), stats::median(df_fr$test_rmse_post),
          wilson_ci(sum(df_fr$strict_exact_post), 100L)[["lo"]], wilson_ci(sum(df_fr$strict_exact_post), 100L)[["hi"]],
          wilson_ci(sum(df_fr$functional_exact_post), 100L)[["lo"]], wilson_ci(sum(df_fr$functional_exact_post), 100L)[["hi"]],
          wilson_ci(sum(df_fr$support_recovery), 100L)[["lo"]], wilson_ci(sum(df_fr$support_recovery), 100L)[["hi"]]),
  paste("Friedman X1..X10 active occurrence:", paste(names(cov_occ_fr), sprintf("%.2f", cov_occ_fr), collapse=", ")),
  sprintf("Log-Lasso Kepler: supp=%.3f exact=%.3f exp_err=%.4f(%.4f) terms=%.2f rmse=%.4f(%.4f)",
          mean(log_lasso_kep$structural_recovery), mean(log_lasso_kep$exact_law), mean(log_lasso_kep$exp_err), stats::sd(log_lasso_kep$exp_err),
          mean(log_lasso_kep$n_terms), mean(log_lasso_kep$test_rmse), stats::sd(log_lasso_kep$test_rmse)),
  sprintf("Log-Lasso Exoplanet: supp=%.3f exact=%.3f exp_err=%.4f(%.4f) terms=%.2f rmse=%.4f(%.4f)",
          mean(log_lasso_real$structural_recovery), mean(log_lasso_real$exact_law), mean(log_lasso_real$exp_err), stats::sd(log_lasso_real$exp_err),
          mean(log_lasso_real$n_terms), mean(log_lasso_real$test_rmse), stats::sd(log_lasso_real$test_rmse)),
  "",
  "--- UQ CALIBRATION SUMMARY (100-Seed Conditional Posterior) ---",
  utils::capture.output(print(uq_df, digits = 4, row.names = FALSE)),
  "",
  "--- MATCHED 10-SEED ABLATION SUMMARY ---",
  utils::capture.output(print(abl_df, digits = 4, row.names = FALSE)),
  "",
  "--- JOINT 4-TASK x 9-METHOD GLMM FIXED EFFECTS (oracle=c(0.005, 0.01698, 1.0, 0.050)) ---",
  utils::capture.output(print(joint_fe, digits = 4, row.names = FALSE)),
  "",
  "--- JOINT GLMM VARIANCE COMPONENTS ---",
  utils::capture.output(print(joint_vc, digits = 4, row.names = FALSE))
)

writeLines(report_lines, file.path(out_dir, "paper_table_numbers.txt"))
saveRDS(list(
  opt_list = opt_list, task_dfs = task_dfs, per_task_glmm = per_task_glmm,
  joint_fe = joint_fe, joint_vc = joint_vc, uq_df = uq_df, abl_df = abl_df,
  dk = dk, dr = dr, df_fr = df_fr, cov_occ_fr = cov_occ_fr
), file.path(out_dir, "paper_table_data.rds"))

message("[Step 2 DONE] Wrote paper/appendix_d_glmm_tables_continuous.tex, paper_table_numbers.txt, paper_table_data.rds")
