#!/usr/bin/env Rscript
# =============================================================================
# tests_current/analyze_uci_glmm.R
# Hierarchical glmmTMB evaluation, JAIR-style LaTeX tables, and Markdown report
# for the 8-dataset x 10-fold x 9-method UCI benchmark suite (results_uci/).
# =============================================================================

suppressPackageStartupMessages({
  library(glmmTMB)
})

source("tests_current/uci_benchmark_helpers.R")

ALL_UCI_METHODS <- c(
  "Symbolic-LBBNN",
  "FBMS-BGNLM",
  "SR-PySR",
  "SR-Operon",
  "MARS",
  "GAM",
  "Lasso",
  "RandomForest",
  "ReLU-LBBNN"
)

clamp_unit <- function(x, eps = 1e-4) {
  x <- as.numeric(x)
  pmin(pmax(x, eps), 1.0 - eps)
}

stars_p <- function(p) {
  if (is.na(p) || !is.finite(p)) {
    return("")
  }
  if (p < 0.001) {
    return("^{***}")
  }
  if (p < 0.01) {
    return("^{**}")
  }
  if (p < 0.05) {
    return("^{*}")
  }
  "^{\\text{ns}}"
}

stars_md <- function(p) {
  if (is.na(p) || !is.finite(p)) {
    return("")
  }
  if (p < 0.001) {
    return("***")
  }
  if (p < 0.01) {
    return("**")
  }
  if (p < 0.05) {
    return("*")
  }
  "ns"
}

fmt_p <- function(p) {
  if (is.na(p) || !is.finite(p)) {
    return("NA")
  }
  if (p < 0.001) {
    return("<0.001")
  }
  sprintf("%.3f", p)
}

fit_glmm_contrast <- function(df, response, family_type = c("gamma", "beta", "nbinom", "gaussian"),
                              formula_rhs, scope_label, metric_label, ref_method = "Symbolic-LBBNN") {
  family_type <- match.arg(family_type)
  d <- df[is.finite(df[[response]]) & !is.na(df$method), , drop = FALSE]
  if (nrow(d) < 10L) {
    return(NULL)
  }
  present <- intersect(ALL_UCI_METHODS, unique(as.character(d$method)))
  if (!(ref_method %in% present) || length(present) < 2L) {
    return(NULL)
  }
  d$method <- factor(as.character(d$method), levels = c(ref_method, setdiff(present, ref_method)))

  y_raw <- as.numeric(d[[response]])
  if (family_type == "gamma") {
    d$y_resp <- pmax(y_raw, 1e-6)
    fam_obj <- stats::Gamma(link = "log")
  } else if (family_type == "beta") {
    d$y_resp <- clamp_unit(y_raw, eps = 1e-4)
    fam_obj <- glmmTMB::beta_family(link = "logit")
  } else if (family_type == "nbinom") {
    d$y_resp <- pmax(0.0, round(y_raw))
    fam_obj <- glmmTMB::nbinom2(link = "log")
  } else {
    d$y_resp <- y_raw
    fam_obj <- stats::gaussian(link = "identity")
  }

  f_mod <- stats::as.formula(paste("y_resp ~", formula_rhs))
  disp_note <- "default"

  try_fit <- function(fam_use, disp_f = ~1) {
    suppressWarnings(tryCatch(
      glmmTMB::glmmTMB(f_mod, data = d, family = fam_use, dispformula = disp_f),
      error = function(e) NULL
    ))
  }

  fit <- if (family_type == "beta") try_fit(fam_obj, ~method) else try_fit(fam_obj, ~1)
  if (family_type == "beta") {
    disp_note <- "disp=~method"
    ok_b <- !is.null(fit) && isTRUE(fit$fit$convergence == 0) && isTRUE(fit$sdr$pdHess)
    if (!ok_b) {
      fit <- try_fit(fam_obj, ~1)
      disp_note <- "disp=~1_fallback"
    }
  }
  if ((is.null(fit) || !isTRUE(fit$fit$convergence == 0) || !isTRUE(fit$sdr$pdHess)) && family_type == "nbinom") {
    fit <- try_fit(stats::poisson(link = "log"), ~1)
    disp_note <- "poisson_fallback"
  }
  if (is.null(fit)) {
    return(NULL)
  }

  co <- tryCatch(summary(fit)$coefficients$cond, error = function(e) NULL)
  if (is.null(co) || nrow(co) < 2L) {
    return(NULL)
  }
  conv <- as.integer(fit$fit$convergence)
  pdh <- isTRUE(fit$sdr$pdHess)

  rows <- list()
  b0 <- as.numeric(co[1L, "Estimate"])
  for (rn in rownames(co)[-1L]) {
    meth_nm <- sub("^method", "", rn)
    est <- as.numeric(co[rn, "Estimate"])
    se <- as.numeric(co[rn, "Std. Error"])
    p_val <- as.numeric(co[rn, "Pr(>|z|)"])
    lo <- est - 1.96 * se
    hi <- est + 1.96 * se
    ratio <- if (family_type %in% c("gamma", "beta", "nbinom")) exp(est) else NA_real_
    rows[[meth_nm]] <- data.frame(
      scope = scope_label,
      metric = metric_label,
      family = family_type,
      disp_mode = disp_note,
      n_obs = nrow(d),
      ref_method = ref_method,
      ref_intercept = b0,
      method = meth_nm,
      delta_eta = est,
      se = se,
      ci_lo = lo,
      ci_hi = hi,
      ratio_or_or = ratio,
      p_value = p_val,
      convergence = conv,
      pdHess = pdh,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

build_summary_table <- function(df) {
  keys <- unique(df[, c("dataset", "task_type", "method")])
  rows <- list()
  for (i in seq_len(nrow(keys))) {
    sub <- df[df$dataset == keys$dataset[i] & df$method == keys$method[i] & df$ok, , drop = FALSE]
    if (nrow(sub) == 0L) next
    mean_sd <- function(col) {
      v <- sub[[col]]
      v <- v[is.finite(v)]
      if (length(v) == 0L) {
        return(c(mean = NA_real_, sd = NA_real_, med = NA_real_))
      }
      c(mean = mean(v), sd = if (length(v) > 1L) stats::sd(v) else 0.0, med = stats::median(v))
    }
    s_rmse <- mean_sd("test_rmse")
    s_rrmse <- mean_sd("test_rel_rmse")
    s_r2 <- mean_sd("test_r2")
    s_mae <- mean_sd("test_mae")
    s_acc <- mean_sd("test_acc")
    s_auc <- mean_sd("test_auroc")
    s_brier <- mean_sd("test_brier")
    s_ll <- mean_sd("test_logloss")
    s_ece <- mean_sd("ece_10bin")
    s_vars <- mean_sd("active_vars")
    s_terms <- mean_sd("active_terms")
    s_edges <- mean_sd("active_edges")
    s_cov <- mean_sd("pi95_cov")
    s_cov_err <- mean_sd("pi95_abs_err")
    s_wid <- mean_sd("pi95_width")
    s_nll <- mean_sd("test_nll")
    s_rt <- mean_sd("runtime_sec")
    s_kf <- mean_sd("k_free")
    rows[[i]] <- data.frame(
      dataset = keys$dataset[i],
      display_name = unname(UCI_DISPLAY_NAMES[keys$dataset[i]]),
      task_type = keys$task_type[i],
      method = keys$method[i],
      n_folds_ok = nrow(sub),
      rmse_mean = s_rmse["mean"], rmse_sd = s_rmse["sd"], rmse_med = s_rmse["med"],
      rel_rmse_mean = s_rrmse["mean"], rel_rmse_sd = s_rrmse["sd"],
      mae_mean = s_mae["mean"], mae_sd = s_mae["sd"],
      r2_mean = s_r2["mean"], r2_sd = s_r2["sd"],
      acc_mean = s_acc["mean"], acc_sd = s_acc["sd"],
      auroc_mean = s_auc["mean"], auroc_sd = s_auc["sd"],
      brier_mean = s_brier["mean"], brier_sd = s_brier["sd"],
      logloss_mean = s_ll["mean"], logloss_sd = s_ll["sd"],
      ece_mean = s_ece["mean"], ece_sd = s_ece["sd"],
      nll_mean = s_nll["mean"], nll_sd = s_nll["sd"],
      pi95_cov_mean = s_cov["mean"], pi95_cov_sd = s_cov["sd"],
      pi95_abs_err_mean = s_cov_err["mean"], pi95_abs_err_sd = s_cov_err["sd"],
      pi95_width_mean = s_wid["mean"], pi95_width_sd = s_wid["sd"],
      vars_mean = s_vars["mean"], vars_sd = s_vars["sd"],
      terms_mean = s_terms["mean"], terms_sd = s_terms["sd"],
      edges_mean = s_edges["mean"], edges_sd = s_edges["sd"],
      k_free_mean = s_kf["mean"],
      runtime_mean = s_rt["mean"],
      stringsAsFactors = FALSE
    )
  }
  out <- do.call(rbind, rows)
  out <- out[order(match(out$dataset, UCI_ALL_DATASETS), match(out$method, ALL_UCI_METHODS)), , drop = FALSE]
  rownames(out) <- NULL
  out
}

latex_escape <- function(s) {
  s <- gsub("\\\\", "\\\\textbackslash{}", s)
  s <- gsub("_", "\\\\_", s)
  s <- gsub("%", "\\\\%", s)
  s <- gsub("&", "\\\\&", s)
  s <- gsub("#", "\\\\#", s)
  s
}

main <- function() {
  out_dir <- "results_uci"
  comb_csv <- file.path(out_dir, "uci_all_720runs.csv")
  if (!file.exists(comb_csv)) stop(sprintf("Missing %s", comb_csv))
  df <- utils::read.csv(comb_csv, stringsAsFactors = FALSE)
  df$dataset <- as.character(df$dataset)
  df$method <- as.character(df$method)
  df$fold <- factor(df$fold)
  df$dataset_f <- factor(df$dataset)
  df$dataset_fold <- interaction(df$dataset_f, df$fold, drop = TRUE)
  df$pi95_abs_err <- ifelse(df$task_type == "regression" & is.finite(df$pi95_cov), abs(df$pi95_cov - 0.95), NA_real_)

  cat(sprintf("Loaded %d rows (%d ok)\n", nrow(df), sum(df$ok, na.rm = TRUE)))
  sym_nest <- df$nested_ok[df$method == "Symbolic-LBBNN" & df$ok]
  cat(sprintf("Symbolic-LBBNN strict MPM nesting: %d/%d TRUE\n", sum(sym_nest %in% TRUE), length(sym_nest)))

  sum_df <- build_summary_table(df)
  utils::write.csv(sum_df, file.path(out_dir, "uci_summary_by_dataset.csv"), row.names = FALSE)

  # --- Per-dataset paired GLMMs ---
  per_list <- list()
  for (ds in intersect(UCI_ALL_DATASETS, unique(df$dataset))) {
    sub <- df[df$dataset == ds & df$ok, , drop = FALSE]
    is_cls <- identical(unique(sub$task_type)[1L], "binary classification")
    if (is_cls) {
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_auroc", "beta", "method + (1 | fold)", ds, "test_auroc")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_acc", "beta", "method + (1 | fold)", ds, "test_acc")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_logloss", "gamma", "method + (1 | fold)", ds, "test_logloss")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "ece_10bin", "beta", "method + (1 | fold)", ds, "ece_10bin")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_brier", "gamma", "method + (1 | fold)", ds, "test_brier")
    } else {
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_rmse", "gamma", "method + (1 | fold)", ds, "test_rmse")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_r2", "beta", "method + (1 | fold)", ds, "test_r2")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "test_nll", "gaussian", "method + (1 | fold)", ds, "test_nll")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "pi95_cov", "beta", "method + (1 | fold)", ds, "pi95_cov")
      per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "pi95_abs_err", "beta", "method + (1 | fold)", ds, "pi95_abs_err")
    }
    per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "active_terms", "nbinom", "method + (1 | fold)", ds, "active_terms")
    per_list[[length(per_list) + 1L]] <- fit_glmm_contrast(sub, "active_vars", "nbinom", "method + (1 | fold)", ds, "active_vars")
  }
  per_glmm <- do.call(rbind, Filter(Negate(is.null), per_list))
  utils::write.csv(per_glmm, file.path(out_dir, "uci_glmm_per_dataset.csv"), row.names = FALSE)

  # --- Pooled cross-dataset hierarchical GLMMs ---
  rhs_pool <- "method + (1 | dataset_f) + (1 | dataset_f:method) + (1 | dataset_fold)"
  df_reg <- df[df$task_type == "regression" & df$ok, , drop = FALSE]
  df_cls <- df[df$task_type == "binary classification" & df$ok, , drop = FALSE]
  df_all <- df[df$ok, , drop = FALSE]

  pool_list <- list(
    fit_glmm_contrast(df_reg, "test_rel_rmse", "gamma", rhs_pool, "pooled_regression", "test_rel_rmse"),
    fit_glmm_contrast(df_reg, "test_r2", "beta", rhs_pool, "pooled_regression", "test_r2"),
    fit_glmm_contrast(df_reg, "test_nll", "gaussian", rhs_pool, "pooled_regression", "test_nll"),
    fit_glmm_contrast(df_reg, "pi95_cov", "beta", rhs_pool, "pooled_regression", "pi95_cov"),
    fit_glmm_contrast(df_reg, "pi95_abs_err", "beta", rhs_pool, "pooled_regression", "pi95_abs_err"),
    fit_glmm_contrast(df_reg, "active_terms", "nbinom", rhs_pool, "pooled_regression", "active_terms"),
    fit_glmm_contrast(df_reg, "active_vars", "nbinom", rhs_pool, "pooled_regression", "active_vars"),
    fit_glmm_contrast(df_cls, "test_auroc", "beta", rhs_pool, "pooled_classification", "test_auroc"),
    fit_glmm_contrast(df_cls, "test_acc", "beta", rhs_pool, "pooled_classification", "test_acc"),
    fit_glmm_contrast(df_cls, "test_logloss", "gamma", rhs_pool, "pooled_classification", "test_logloss"),
    fit_glmm_contrast(df_cls, "ece_10bin", "beta", rhs_pool, "pooled_classification", "ece_10bin"),
    fit_glmm_contrast(df_cls, "test_brier", "gamma", rhs_pool, "pooled_classification", "test_brier"),
    fit_glmm_contrast(df_cls, "active_terms", "nbinom", rhs_pool, "pooled_classification", "active_terms"),
    fit_glmm_contrast(df_cls, "active_vars", "nbinom", rhs_pool, "pooled_classification", "active_vars"),
    fit_glmm_contrast(df_all, "active_terms", "nbinom", rhs_pool, "pooled_all8", "active_terms"),
    fit_glmm_contrast(df_all, "active_vars", "nbinom", rhs_pool, "pooled_all8", "active_vars")
  )
  pool_glmm <- do.call(rbind, Filter(Negate(is.null), pool_list))
  utils::write.csv(pool_glmm, file.path(out_dir, "uci_glmm_pooled.csv"), row.names = FALSE)

  get_p <- function(tbl, sc, met, meth) {
    if (is.null(tbl) || nrow(tbl) == 0L) {
      return(NA_real_)
    }
    hit <- tbl[tbl$scope == sc & tbl$metric == met & tbl$method == meth, , drop = FALSE]
    if (nrow(hit) == 0L) {
      return(NA_real_)
    }
    hit$p_value[1L]
  }

  fmt_ratio <- function(sc, met, mn) {
    h <- pool_glmm[pool_glmm$scope == sc & pool_glmm$metric == met & pool_glmm$method == mn, , drop = FALSE]
    if (nrow(h) == 0L || !is.finite(h$ratio_or_or[1L])) {
      return("---")
    }
    sprintf("$%.2f\\times%s$", h$ratio_or_or[1L], stars_p(h$p_value[1L]))
  }
  fmt_diff <- function(sc, met, mn) {
    h <- pool_glmm[pool_glmm$scope == sc & pool_glmm$metric == met & pool_glmm$method == mn, , drop = FALSE]
    if (nrow(h) == 0L || !is.finite(h$delta_eta[1L])) {
      return("---")
    }
    sprintf("$%+.3f%s$", h$delta_eta[1L], stars_p(h$p_value[1L]))
  }

  # --- Generate JAIR-style LaTeX tables (Tables U1-U4) ---
  tex_lines <- c(
    "% Auto-generated by tests_current/analyze_uci_glmm.R",
    "% Review before inserting into paper/symbolic_lbbnn_paper_continuous.tex",
    "",
    "% ================= TABLE U1: UCI REGRESSION ACCURACY & PARSIMONY =================",
    "\\begin{table}[ht!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{3.0pt}",
    "\\caption{Standard UCI regression benchmarks (10-fold CV, mean (SD) held-out test RMSE and active terms $|\\mathcal{A}|$). Stars denote paired Gamma GLMM RMSE contrasts relative to \\texttt{Symbolic-LBBNN}.}",
    "\\label{tab:uci_regression}",
    "\\begin{tabular}{@{}lcccccccc@{}}",
    "\\toprule",
    " & \\multicolumn{2}{c}{Abalone ($n{=}4177, p{=}9$)} & \\multicolumn{2}{c}{Concrete ($n{=}1030, p{=}8$)} & \\multicolumn{2}{c}{Airfoil ($n{=}1503, p{=}5$)} & \\multicolumn{2}{c}{Energy ($n{=}768, p{=}8$)} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
    "Method & RMSE & $|\\mathcal{A}|$ & RMSE & $|\\mathcal{A}|$ & RMSE & $|\\mathcal{A}|$ & RMSE & $|\\mathcal{A}|$ \\\\",
    "\\midrule"
  )
  for (mn in ALL_UCI_METHODS) {
    cells <- character(0)
    for (ds in UCI_REGRESSION_DATASETS) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        cells <- c(cells, "---", "---")
      } else {
        st_s <- if (mn == "Symbolic-LBBNN") "" else stars_p(get_p(per_glmm, ds, "test_rmse", mn))
        rmse_cell <- sprintf("$%.3f\\,(%.3f)%s$", r$rmse_mean, r$rmse_sd, st_s)
        term_cell <- if (is.finite(r$terms_mean)) sprintf("%.1f (%.1f)", r$terms_mean, r$terms_sd) else "---"
        cells <- c(cells, rmse_cell, term_cell)
      }
    }
    lbl <- if (mn == "Symbolic-LBBNN") "\\texttt{Symbolic-LBBNN} (Ref)" else sprintf("\\texttt{%s}", mn)
    tex_lines <- c(tex_lines, paste0(paste(c(lbl, cells), collapse = " & "), " \\\\"))
  }
  tex_lines <- c(
    tex_lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\vspace{2pt}",
    "\\parbox{\\textwidth}{\\scriptsize Note: Wald significance relative to \\texttt{Symbolic-LBBNN}: $^{***}\\,p<.001$, $^{**}\\,p<.01$, $^{*}\\,p<.05$, $^{\\text{ns}}\\,p\\ge.05$. $|\\mathcal{A}|$ is omitted for \\texttt{RandomForest} and \\texttt{ReLU-LBBNN}.}",
    "\\end{table}",
    "",
    "% ================= TABLE U2: UCI REGRESSION NLL & 95% PI CALIBRATION =================",
    "\\begin{table}[ht!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{2.6pt}",
    "\\caption{Standard UCI regression predictive uncertainty across all 10 folds: held-out Test NLL (lower is better) and 95\\% PI coverage [mean width]. Stars denote paired Gaussian LMM NLL contrasts relative to \\texttt{Symbolic-LBBNN}.}",
    "\\label{tab:uci_regression_uq}",
    "\\begin{tabular}{@{}lcccccccc@{}}",
    "\\toprule",
    " & \\multicolumn{2}{c}{Abalone} & \\multicolumn{2}{c}{Concrete} & \\multicolumn{2}{c}{Airfoil} & \\multicolumn{2}{c}{Energy} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
    "Method & NLL & 95\\% PI [W] & NLL & 95\\% PI [W] & NLL & 95\\% PI [W] & NLL & 95\\% PI [W] \\\\",
    "\\midrule"
  )
  for (mn in ALL_UCI_METHODS) {
    cells <- character(0)
    for (ds in UCI_REGRESSION_DATASETS) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L || !is.finite(r$nll_mean)) {
        cells <- c(cells, "---", "---")
      } else {
        st_s <- if (mn == "Symbolic-LBBNN") "" else stars_p(get_p(per_glmm, ds, "test_nll", mn))
        nll_cell <- sprintf("$%.3f\\,(%.3f)%s$", r$nll_mean, r$nll_sd, st_s)
        pi_cell <- sprintf("%.3f [%.2f]", r$pi95_cov_mean, r$pi95_width_mean)
        cells <- c(cells, nll_cell, pi_cell)
      }
    }
    lbl <- if (mn == "Symbolic-LBBNN") "\\texttt{Symbolic-LBBNN} (Ref)" else sprintf("\\texttt{%s}", mn)
    tex_lines <- c(tex_lines, paste0(paste(c(lbl, cells), collapse = " & "), " \\\\"))
  }
  tex_lines <- c(
    tex_lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\vspace{2pt}",
    "\\parbox{\\textwidth}{\\scriptsize Note: \\texttt{Symbolic-LBBNN} and \\texttt{ReLU-LBBNN} report full-covariance Cholesky VI predictive mixture NLL and 95\\% PIs. \\texttt{GAM} uses Bayesian spline SEs; \\texttt{FBMS-BGNLM} combines BMA quantile variance with residual variance; \\texttt{RandomForest} uses OOB MSE; \\texttt{SR-PySR}, \\texttt{SR-Operon}, \\texttt{MARS}, and \\texttt{Lasso} use training-fold Student-$t_{\\nu}$ plug-in intervals.}",
    "\\end{table}",
    "",
    "% ================= TABLE U3a: UCI BINARY CLASSIFICATION AUROC & PARSIMONY =================",
    "\\begin{table}[ht!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{3.0pt}",
    "\\caption{Standard UCI binary classification benchmarks (stratified 10-fold CV, mean (SD) held-out AUROC and active terms $|\\mathcal{A}|$). Stars denote paired Beta GLMM AUROC contrasts relative to \\texttt{Symbolic-LBBNN}.}",
    "\\label{tab:uci_classification}",
    "\\begin{tabular}{@{}lcccccccc@{}}",
    "\\toprule",
    " & \\multicolumn{2}{c}{Breast Cancer ($569{\\times}30$)} & \\multicolumn{2}{c}{Raisin ($900{\\times}7$)} & \\multicolumn{2}{c}{Gallstone ($319{\\times}40$)} & \\multicolumn{2}{c}{Pima ($768{\\times}8$)} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
    "Method & AUROC & $|\\mathcal{A}|$ & AUROC & $|\\mathcal{A}|$ & AUROC & $|\\mathcal{A}|$ & AUROC & $|\\mathcal{A}|$ \\\\",
    "\\midrule"
  )
  for (mn in ALL_UCI_METHODS) {
    cells <- character(0)
    for (ds in UCI_CLASSIFICATION_DATASETS) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        cells <- c(cells, "---", "---")
      } else {
        st_s <- if (mn == "Symbolic-LBBNN") "" else stars_p(get_p(per_glmm, ds, "test_auroc", mn))
        auc_cell <- sprintf("$%.3f\\,(%.3f)%s$", r$auroc_mean, r$auroc_sd, st_s)
        term_cell <- if (is.finite(r$terms_mean)) sprintf("%.1f (%.1f)", r$terms_mean, r$terms_sd) else "---"
        cells <- c(cells, auc_cell, term_cell)
      }
    }
    lbl <- if (mn == "Symbolic-LBBNN") "\\texttt{Symbolic-LBBNN} (Ref)" else sprintf("\\texttt{%s}", mn)
    tex_lines <- c(tex_lines, paste0(paste(c(lbl, cells), collapse = " & "), " \\\\"))
  }
  tex_lines <- c(
    tex_lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\vspace{2pt}",
    "\\parbox{\\textwidth}{\\scriptsize Note: \\texttt{SR-PySR} uses \\texttt{LogitDistLoss()} with logistic link; \\texttt{SR-Operon} applies training-fold 1D Platt logistic calibration; \\texttt{FBMS-BGNLM} maps BMA logit predictions through $\\sigma(\\cdot)$.}",
    "\\end{table}",
    "",
    "% ================= TABLE U3b: UCI BINARY CLASSIFICATION NLL & CALIBRATION =================",
    "\\begin{table}[ht!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{2.8pt}",
    "\\caption{Standard UCI binary classification probabilistic quality across all 10 folds: held-out Bernoulli NLL (Log-Loss) and 10-bin Expected Calibration Error (ECE). Stars denote paired Gamma GLMM Log-Loss contrasts relative to \\texttt{Symbolic-LBBNN}.}",
    "\\label{tab:uci_classification_uq}",
    "\\begin{tabular}{@{}lcccccccc@{}}",
    "\\toprule",
    " & \\multicolumn{2}{c}{Breast Cancer} & \\multicolumn{2}{c}{Raisin} & \\multicolumn{2}{c}{Gallstone} & \\multicolumn{2}{c}{Pima} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
    "Method & NLL & ECE & NLL & ECE & NLL & ECE & NLL & ECE \\\\",
    "\\midrule"
  )
  for (mn in ALL_UCI_METHODS) {
    cells <- character(0)
    for (ds in UCI_CLASSIFICATION_DATASETS) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        cells <- c(cells, "---", "---")
      } else {
        st_s <- if (mn == "Symbolic-LBBNN") "" else stars_p(get_p(per_glmm, ds, "test_logloss", mn))
        ll_cell <- sprintf("$%.3f\\,(%.3f)%s$", r$logloss_mean, r$logloss_sd, st_s)
        ece_cell <- sprintf("%.3f (%.3f)", r$ece_mean, r$ece_sd)
        cells <- c(cells, ll_cell, ece_cell)
      }
    }
    lbl <- if (mn == "Symbolic-LBBNN") "\\texttt{Symbolic-LBBNN} (Ref)" else sprintf("\\texttt{%s}", mn)
    tex_lines <- c(tex_lines, paste0(paste(c(lbl, cells), collapse = " & "), " \\\\"))
  }
  tex_lines <- c(
    tex_lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\vspace{2pt}",
    "\\parbox{\\textwidth}{\\scriptsize Note: Lower NLL and ECE indicate better probabilistic accuracy and calibration. Brier scores and accuracy are reported in \\texttt{results\\_uci/uci\\_summary\\_by\\_dataset.csv}.}",
    "\\end{table}",
    "",
    "% ================= TABLE U4: POOLED CROSS-DATASET GLMM =================",
    "\\begin{table}[ht!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{3.0pt}",
    "\\caption{Pooled hierarchical GLMM contrasts across the 4 UCI regression tasks ($N=360$) and 4 binary classification tasks ($N=360$) with \\texttt{Symbolic-LBBNN} as reference.}",
    "\\label{tab:uci_glmm_pooled}",
    "\\begin{tabular}{@{}lcccccccc@{}}",
    "\\toprule",
    " & \\multicolumn{4}{c}{Regression ($N=360$)} & \\multicolumn{4}{c}{Binary Classification ($N=360$)} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
    "Method & Rel.\\ RMSE & $\\Delta$NLL & $|\\text{Cov}-.95|$ & Terms & AUROC OR & NLL Ratio & ECE OR & Terms \\\\",
    "\\midrule"
  )
  for (mn in setdiff(ALL_UCI_METHODS, "Symbolic-LBBNN")) {
    tex_lines <- c(tex_lines, sprintf(
      "\\texttt{%s} & %s & %s & %s & %s & %s & %s & %s & %s \\\\",
      mn,
      fmt_ratio("pooled_regression", "test_rel_rmse", mn),
      fmt_diff("pooled_regression", "test_nll", mn),
      fmt_ratio("pooled_regression", "pi95_abs_err", mn),
      fmt_ratio("pooled_regression", "active_terms", mn),
      fmt_ratio("pooled_classification", "test_auroc", mn),
      fmt_ratio("pooled_classification", "test_logloss", mn),
      fmt_ratio("pooled_classification", "ece_10bin", mn),
      fmt_ratio("pooled_classification", "active_terms", mn)
    ))
  }
  tex_lines <- c(
    tex_lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\vspace{2pt}",
    "\\parbox{\\textwidth}{\\scriptsize Note: Lower Rel.\\ RMSE, $\\Delta$NLL, NLL Ratio, $|\\text{Cov}-.95|$ OR, ECE OR, and Terms Ratio favor the comparator; higher AUROC OR favors the comparator.}",
    "\\end{table}",
    ""
  )
  writeLines(tex_lines, file.path(out_dir, "uci_tables_jair.tex"))

  # --- Generate Markdown report ---
  md <- c(
    "# Standard UCI Benchmark Report (Regression & Binary Classification — All 10 Folds)",
    "",
    sprintf("- **Rows completed:** %d / 720 (`ok = %d`)", nrow(df), sum(df$ok, na.rm = TRUE)),
    sprintf("- **Symbolic-LBBNN strict MPM nesting:** %d / %d `TRUE`", sum(sym_nest %in% TRUE), length(sym_nest)),
    sprintf(
      "- **GLMM convergence with pdHess:** per-dataset %d/%d, pooled %d/%d",
      sum(per_glmm$convergence == 0 & per_glmm$pdHess, na.rm = TRUE), nrow(per_glmm),
      sum(pool_glmm$convergence == 0 & pool_glmm$pdHess, na.rm = TRUE), nrow(pool_glmm)
    ),
    "",
    "## 1. Regression Accuracy & Parsimony (Mean RMSE (SD) | R² | Active Terms)",
    "",
    "| Method | Abalone | Concrete | Airfoil | Energy |",
    "| :--- | :---: | :---: | :---: | :---: |"
  )
  for (mn in ALL_UCI_METHODS) {
    cs <- vapply(UCI_REGRESSION_DATASETS, function(ds) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        return("---")
      }
      st_s <- if (mn == "Symbolic-LBBNN") "" else paste0(" ", stars_md(get_p(per_glmm, ds, "test_rmse", mn)))
      tm <- if (is.finite(r$terms_mean)) sprintf("%.1f", r$terms_mean) else "—"
      sprintf("%.3f (%.3f)%s \\| %.3f \\| %s", r$rmse_mean, r$rmse_sd, st_s, r$r2_mean, tm)
    }, character(1))
    md <- c(md, sprintf("| %s | %s | %s | %s | %s |", mn, cs[1], cs[2], cs[3], cs[4]))
  }
  md <- c(
    md, "",
    "## 2. Regression Held-Out NLL & 95% PI Calibration (Mean NLL (SD) | Cov [Width])",
    "",
    "| Method | Abalone | Concrete | Airfoil | Energy |",
    "| :--- | :---: | :---: | :---: | :---: |"
  )
  for (mn in ALL_UCI_METHODS) {
    cs <- vapply(UCI_REGRESSION_DATASETS, function(ds) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L || !is.finite(r$nll_mean)) {
        return("---")
      }
      st_s <- if (mn == "Symbolic-LBBNN") "" else paste0(" ", stars_md(get_p(per_glmm, ds, "test_nll", mn)))
      sprintf("%.3f (%.3f)%s \\| %.3f [%.2f]", r$nll_mean, r$nll_sd, st_s, r$pi95_cov_mean, r$pi95_width_mean)
    }, character(1))
    md <- c(md, sprintf("| %s | %s | %s | %s | %s |", mn, cs[1], cs[2], cs[3], cs[4]))
  }
  md <- c(
    md, "",
    "## 3. Binary Classification Discrimination & Parsimony (Mean AUROC | Acc | Terms)",
    "",
    "| Method | Breast Cancer | Raisin | Gallstone | Pima |",
    "| :--- | :---: | :---: | :---: | :---: |"
  )
  for (mn in ALL_UCI_METHODS) {
    cs <- vapply(UCI_CLASSIFICATION_DATASETS, function(ds) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        return("---")
      }
      st_s <- if (mn == "Symbolic-LBBNN") "" else paste0(" ", stars_md(get_p(per_glmm, ds, "test_auroc", mn)))
      tm <- if (is.finite(r$terms_mean)) sprintf("%.1f", r$terms_mean) else "—"
      sprintf("%.3f%s \\| %.3f \\| %s", r$auroc_mean, st_s, r$acc_mean, tm)
    }, character(1))
    md <- c(md, sprintf("| %s | %s | %s | %s | %s |", mn, cs[1], cs[2], cs[3], cs[4]))
  }
  md <- c(
    md, "",
    "## 4. Binary Classification NLL & Calibration (Mean Log-Loss (SD) | ECE | Brier)",
    "",
    "| Method | Breast Cancer | Raisin | Gallstone | Pima |",
    "| :--- | :---: | :---: | :---: | :---: |"
  )
  for (mn in ALL_UCI_METHODS) {
    cs <- vapply(UCI_CLASSIFICATION_DATASETS, function(ds) {
      r <- sum_df[sum_df$dataset == ds & sum_df$method == mn, , drop = FALSE]
      if (nrow(r) == 0L) {
        return("---")
      }
      st_s <- if (mn == "Symbolic-LBBNN") "" else paste0(" ", stars_md(get_p(per_glmm, ds, "test_logloss", mn)))
      sprintf("%.3f (%.3f)%s \\| %.3f \\| %.3f", r$logloss_mean, r$logloss_sd, st_s, r$ece_mean, r$brier_mean)
    }, character(1))
    md <- c(md, sprintf("| %s | %s | %s | %s | %s |", mn, cs[1], cs[2], cs[3], cs[4]))
  }
  md <- c(
    md, "", "## 5. Pooled Cross-Dataset GLMM Contrasts (Ref: Symbolic-LBBNN)", "",
    "| Scope | Metric | Method | Effect (Ratio/OR or ΔNLL) | 95% CI (link) | p-value | pdHess |",
    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |"
  )
  for (i in seq_len(nrow(pool_glmm))) {
    rr <- pool_glmm[i, ]
    eff_s <- if (rr$family == "gaussian") sprintf("%+.3f", rr$delta_eta) else sprintf("%.3fx", rr$ratio_or_or)
    md <- c(md, sprintf(
      "| %s | %s | %s | %s | [%.3f, %.3f] | %s | %s |",
      rr$scope, rr$metric, rr$method, eff_s, rr$ci_lo, rr$ci_hi,
      fmt_p(rr$p_value), ifelse(rr$pdHess, "TRUE", "FALSE")
    ))
  }
  md <- c(md, "", "## 6. Representative Symbolic-LBBNN Fold-1 Formulas", "")
  for (ds in UCI_ALL_DATASETS) {
    sub_f1 <- df[df$dataset == ds & df$method == "Symbolic-LBBNN" & as.integer(as.character(df$fold)) == 1L & df$ok, , drop = FALSE]
    if (nrow(sub_f1) > 0L) {
      md <- c(md, sprintf("- **%s:** `%s`", unname(UCI_DISPLAY_NAMES[ds]), sub_f1$formula_str[1L]))
    }
  }
  writeLines(md, file.path(out_dir, "UCI_BENCHMARK_REPORT.md"))
  cat(sprintf(
    "Wrote %s, %s, %s, %s, and %s\n",
    file.path(out_dir, "uci_summary_by_dataset.csv"),
    file.path(out_dir, "uci_glmm_per_dataset.csv"),
    file.path(out_dir, "uci_glmm_pooled.csv"),
    file.path(out_dir, "uci_tables_jair.tex"),
    file.path(out_dir, "UCI_BENCHMARK_REPORT.md")
  ))
}

if (sys.nframe() == 0L) {
  main()
}
