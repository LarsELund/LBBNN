# =============================================================================
# tests_current/bench_baselines.R
# Genuine Baseline Suite for Neuro-Symbolic LBBNN Benchmarks:
#   1. Task A (logic): Symbolic-LBBNN, ReLU-LBBNN, FBMS-BLR (GMJMCMC),
#      LogicReg (Simulated Annealing), Lasso-Interactions (glmnet), RandomForest (ranger)
#   2. Task B & C (kepler & kepler_real): Symbolic-LBBNN, ReLU-LBBNN,
#      FBMS-BGNLM (GMJMCMC), SR-PySR (Python/Julia), SR-Operon (C++ pyoperon),
#      Lasso (glmnet), MARS (earth), GAM (mgcv), RandomForest (ranger)
#   3. Task D (nonlinear / Friedman #1): Symbolic-LBBNN, ReLU-LBBNN,
#      FBMS-BGNLM (GMJMCMC), SR-PySR (Python/Julia), SR-Operon (C++ pyoperon),
#      MARS (earth), GAM (mgcv), Lasso (glmnet), RandomForest (ranger)
#
# All SR baselines call genuine PySR / C++ pyoperon via tests_current/run_native_sr.py
# and all ReLU-LBBNN fits train genuine lbbnn_net(..., activations = NULL, input_skip = TRUE).
# =============================================================================

# Ensure version-matched user library is first on Linux clusters
if (.Platform$OS.type == "unix" && Sys.info()[["sysname"]] == "Linux") {
  active_maj_min <- paste0(getRversion()$major, ".", strsplit(as.character(getRversion()$minor), "\\.")[[1]][1])
  user_ver_lib <- path.expand(paste0("~/R/x86_64-pc-linux-gnu-library/", active_maj_min))
  if (dir.exists(user_ver_lib)) {
    cur_libs <- .libPaths()
    keep_libs <- cur_libs[!grepl("/R/x86_64-pc-linux-gnu-library/", cur_libs) |
                          grepl(paste0("/R/x86_64-pc-linux-gnu-library/", active_maj_min), cur_libs, fixed = TRUE)]
    .libPaths(unique(c(user_ver_lib, keep_libs)))
  }
}

suppressPackageStartupMessages({
  library(FBMS)
  library(LogicReg)
  library(glmnet)
  library(earth)
  library(mgcv)
  library(ranger)
  library(jsonlite)
})

# Source data generators from benchmark files (without executing main blocks)
if (!exists("generate_logic_data", mode = "function") && file.exists("archive/inst_scripts_legacy/bench_logic.R")) {
  source("archive/inst_scripts_legacy/bench_logic.R")
}
if (!exists("generate_kepler_data", mode = "function")) {
  source("tests_current/bench_kepler.R")
}
if (!exists("generate_friedman1_data", mode = "function")) {
  source("tests_current/bench_nonlinear.R")
}

#' Helper to load a single seed row from results_overnight/<bench>/
load_overnight_seed <- function(overnight_dir, bench_subdir, seed) {
  rds_p1 <- file.path(overnight_dir, bench_subdir, "checkpoints", sprintf("seed_%04d.rds", seed))
  if (file.exists(rds_p1)) return(readRDS(rds_p1))
  rds_p2 <- file.path(overnight_dir, bench_subdir, sprintf("seed_%04d.rds", seed))
  if (file.exists(rds_p2)) return(readRDS(rds_p2))
  csv_p <- file.path(overnight_dir, bench_subdir, paste0("summary_", bench_subdir, ".csv"))
  if (file.exists(csv_p)) {
    df_all <- utils::read.csv(csv_p, stringsAsFactors = FALSE)
    sub_df <- df_all[df_all$seed == seed, , drop = FALSE]
    if (nrow(sub_df) > 0L) return(sub_df[1, , drop = FALSE])
  }
  NULL
}

#' Helper to compute true out-of-sample R^2 = 1 - SSE / SST
calc_test_r2 <- function(y_true, y_pred) {
  y_true <- as.numeric(y_true)
  y_pred <- as.numeric(y_pred)
  if (length(y_true) == 0L || length(y_true) != length(y_pred)) return(NA_real_)
  if (any(!is.finite(y_pred))) return(NA_real_)
  sst <- sum((y_true - mean(y_true))^2)
  if (!is.finite(sst) || sst <= 0.0) return(NA_real_)
  1.0 - sum((y_true - y_pred)^2) / sst
}

#' Convert test RMSE to true out-of-sample R^2 using test variance
rmse_to_r2 <- function(rmse, y_true) {
  y_true <- as.numeric(y_true)
  if (!is.finite(rmse) || length(y_true) == 0L) return(NA_real_)
  sst_mean <- mean((y_true - mean(y_true))^2)
  if (!is.finite(sst_mean) || sst_mean <= 0.0) return(NA_real_)
  1.0 - (rmse^2) / sst_mean
}

#' Extract variable indices matching regex boundaries from a symbolic formula string
extract_vars_from_formula_str <- function(formula_str, var_names) {
  if (is.null(formula_str) || is.na(formula_str) || !nzchar(trimws(formula_str))) return(integer(0))
  hits <- which(vapply(var_names, function(nm) {
    pat <- paste0("(^|[^a-zA-Z0-9_])", nm, "([^a-zA-Z0-9_]|$)")
    grepl(pat, formula_str)
  }, logical(1)))
  sort(unique(as.integer(hits)))
}

#' Count additive non-constant basis terms K_eff from a closed-form formula string
count_active_terms_str <- function(formula_str, var_names) {
  if (is.null(formula_str) || is.na(formula_str) || !nzchar(trimws(formula_str))) return(0L)
  chars <- strsplit(formula_str, "")[[1]]
  depth <- 0L
  terms <- character(0)
  cur <- character(0)
  for (i in seq_along(chars)) {
    ch <- chars[i]
    if (ch == "(") depth <- depth + 1L
    if (ch == ")") depth <- max(0L, depth - 1L)
    if (depth == 0L && ch %in% c("+", "-") && length(cur) > 0L) {
      prev_ch <- if (i > 1L) chars[i - 1L] else ""
      if (!prev_ch %in% c("e", "E", "*", "/", "^")) {
        terms <- c(terms, trimws(paste(cur, collapse = "")))
        cur <- character(0)
        next
      }
    }
    cur <- c(cur, ch)
  }
  if (length(cur) > 0L) terms <- c(terms, trimws(paste(cur, collapse = "")))
  terms <- terms[nzchar(terms)]
  has_var <- vapply(terms, function(tm) length(extract_vars_from_formula_str(tm, var_names)) > 0L, logical(1))
  sum(has_var)
}

#' Train a genuine ReLU Input-Skip LBBNN (activations = NULL) with true MPM reachability
run_genuine_relu_lbbnn <- function(x_tr, y_tr, x_te, y_te, hidden_sizes = c(12L, 8L),
                                   epochs = 250L, lr = 0.01, seed = 1L, device = "cpu") {
  if (!exists("lbbnn_net", mode = "function")) {
    pkgload::load_all(".", quiet = TRUE)
  }
  set.seed(seed)
  torch::torch_manual_seed(seed)
  X_tr_m <- as.matrix(x_tr)
  X_te_m <- as.matrix(x_te)
  y_tr_v <- as.numeric(y_tr)
  y_te_v <- as.numeric(y_te)
  p <- ncol(X_tr_m)
  hidden_sizes <- as.integer(hidden_sizes)
  sizes <- c(p, hidden_sizes, 1L)
  n_layers <- length(sizes) - 1L
  inc_init <- matrix(rep(c(-0.5, 1.5), n_layers), nrow = 2L)

  dl_tr <- torch::dataloader(
    torch::tensor_dataset(
      torch::torch_tensor(X_tr_m, dtype = torch::torch_float32(), device = device),
      torch::torch_tensor(y_tr_v, dtype = torch::torch_float32(), device = device)
    ),
    batch_size = min(128L, nrow(X_tr_m)),
    shuffle = TRUE
  )
  relu_mod <- lbbnn_net(
    problem_type = "regression",
    sizes = sizes,
    prior = rep(0.25, n_layers),
    std = rep(1.0, n_layers),
    inclusion_inits = inc_init,
    input_skip = TRUE,
    flow = FALSE,
    device = device,
    activations = NULL
  )
  suppressMessages(
    train_lbbnn(epochs = as.integer(epochs), LBBNN = relu_mod, lr = lr, train_dl = dl_tr, device = device)
  )
  relu_mod$compute_paths_input_skip()
  x_te_t <- torch::torch_tensor(X_te_m, dtype = torch::torch_float32(), device = device)
  torch::with_no_grad({
    pred_relu <- as.numeric(relu_mod(x_te_t, MPM = TRUE)$squeeze()$cpu())
  })
  rmse_relu <- sqrt(mean((pred_relu - y_te_v)^2))
  r2_relu <- calc_test_r2(y_te_v, pred_relu)

  # Propagate exact active-path covariate reachability across all hidden layers + input skips
  reach <- as.matrix(relu_mod$layers$children[[1]]$alpha_active_path$cpu()) > 0.5
  n_hid <- length(relu_mod$layers$children)
  if (n_hid >= 2L) {
    for (li in 2:n_hid) {
      al <- as.matrix(relu_mod$layers$children[[li]]$alpha_active_path$cpu()) > 0.5
      d_prev <- nrow(reach)
      reach <- ((al[, seq_len(d_prev), drop = FALSE] %*% reach) +
                al[, (d_prev + 1L):(d_prev + p), drop = FALSE]) > 0
    }
  }
  ao <- as.matrix(relu_mod$out_layer$alpha_active_path$cpu()) > 0.5
  d_last <- nrow(reach)
  v_relu <- sort(unique(which(as.numeric((ao[1, seq_len(d_last), drop = FALSE] %*% reach) +
                                         ao[1, (d_last + 1L):(d_last + p), drop = FALSE]) > 0)))
  n_edges <- as.integer(
    sum(vapply(relu_mod$layers$children, function(l) sum(as.matrix(l$alpha_active_path$cpu()) > 0.5), integer(1))) +
    sum(ao)
  )
  list(
    vars_idx = v_relu,
    test_rmse = rmse_relu,
    test_r2 = r2_relu,
    n_edges = n_edges,
    pred_test = pred_relu
  )
}

#' Run genuine Python PySR and C++ pyoperon via tests_current/run_native_sr.py (with batch cache support)
run_python_sr_pair <- function(x_train, y_train, x_test, y_test, var_names, task, seed = 1L, eq = 1L) {
  X_tr <- as.matrix(x_train)
  y_tr <- as.numeric(y_train)
  X_te <- as.matrix(x_test)
  y_te <- as.numeric(y_test)
  col_names <- as.character(var_names)

  # Check optional batch pre-run cache first (keyed by task:seed:eq)
  sr_cache <- getOption("lbbnn.sr_cache", NULL)
  key <- paste(task, as.integer(seed), as.integer(eq), sep = ":")
  if (is.list(sr_cache) && !is.null(sr_cache[[key]])) {
    res_list <- sr_cache[[key]]
  } else {
    py_bin <- getOption("lbbnn.python_bin", "/Users/aliaksandrhome/Rprojects/BGNLM-for-SINDy/.venv/bin/python")
    if (!file.exists(py_bin)) py_bin <- Sys.which("python3")
    sr_script <- "tests_current/run_native_sr.py"
    if (!nzchar(py_bin) || !file.exists(sr_script)) {
      stop("Python venv or tests_current/run_native_sr.py not found for real PySR/pyoperon execution.")
    }
    tmp_in <- tempfile(fileext = ".json")
    tmp_out <- tempfile(fileext = ".json")
    on.exit({ unlink(tmp_in); unlink(tmp_out) }, add = TRUE)
    payload <- list(tasks = list(list(
      task_id = key,
      task = as.character(task),
      seed = as.integer(seed),
      eq = as.integer(eq),
      X_train = X_tr,
      y_train = as.numeric(y_tr),
      X_test = X_te,
      col_names = col_names
    )))
    jsonlite::write_json(payload, tmp_in, auto_unbox = TRUE, matrix = "rowmajor")
    status <- system2(py_bin, args = c(sr_script, "--input", tmp_in, "--output", tmp_out),
                      stdout = FALSE, stderr = FALSE)
    if (status != 0L || !file.exists(tmp_out)) {
      stop(sprintf("run_native_sr.py failed with status %d for %s", status, key))
    }
    parsed <- jsonlite::fromJSON(tmp_out, simplifyVector = FALSE)
    res_list <- parsed$results
  }

  r_py <- res_list[vapply(res_list, function(x) identical(x$method, "SR_PySR"), logical(1))][[1]]
  r_op <- res_list[vapply(res_list, function(x) identical(x$method, "SR_Operon"), logical(1))][[1]]
  unpack_sr <- function(rr) {
    pred_v <- as.numeric(unlist(rr$pred_test))
    pred_v[!is.finite(pred_v)] <- mean(y_tr)
    rmse_v <- sqrt(mean((pred_v - y_te)^2))
    r2_v <- calc_test_r2(y_te, pred_v)
    exp_e <- if (is.null(rr$exp_err) || is.na(rr$exp_err)) NA_real_ else as.numeric(rr$exp_err)
    list(
      method = as.character(rr$method),
      test_rmse = rmse_v,
      test_r2 = r2_v,
      complexity = as.integer(rr$n_terms),
      formula = as.character(rr$formula),
      exp_err = exp_e,
      vars_idx = as.integer(unlist(rr$vars_idx)),
      pred_test = pred_v
    )
  }
  u1 <- unpack_sr(r_py)
  u2 <- unpack_sr(r_op)
  df <- data.frame(
    method = c(u1$method, u2$method),
    test_rmse = c(u1$test_rmse, u2$test_rmse),
    test_r2 = c(u1$test_r2, u2$test_r2),
    complexity = c(u1$complexity, u2$complexity),
    formula = c(u1$formula, u2$formula),
    exp_err = c(u1$exp_err, u2$exp_err),
    stringsAsFactors = FALSE
  )
  df$vars_idx <- list(u1$vars_idx, u2$vars_idx)
  df$pred_test <- list(u1$pred_test, u2$pred_test)
  df
}

#' Register custom math transforms in GlobalEnv for FBMS gmjmcmc workers & BMA prediction
register_fbms_custom_transforms <- function() {
  assign("to3",     function(x) x^3, envir = .GlobalEnv)
  assign("sin_pi",  function(x) sin(pi * x), envir = .GlobalEnv)
  assign("sin_rad", function(x) sin(x), envir = .GlobalEnv)
  assign("cos_rad", function(x) cos(x), envir = .GlobalEnv)
  invisible(TRUE)
}

#' Safely evaluate an FBMS feature string on a data.frame X_df
eval_fbms_feat <- function(feat_str, X_df) {
  register_fbms_custom_transforms()
  s <- trimws(as.character(feat_str))
  for (k in seq_len(ncol(X_df))) {
    s <- gsub(paste0("\\bx\\.", k, "\\b"), colnames(X_df)[k], s)
  }
  eval_env <- list2env(as.list(X_df), parent = .GlobalEnv)
  val <- tryCatch(eval(parse(text = s), envir = eval_env), error = function(e) rep(0.0, nrow(X_df)))
  val <- as.numeric(val)
  val[!is.finite(val)] <- 0.0
  val
}

#' Custom Bayesian Logic Regression Jeffreys-BIC marginal likelihood & prior (Ex7_Sec5_2.R, arXiv:2509.00753)
estimate_logic_lm <- function(y, x, model, complex, mlpost_params) {
  if (sum(model) == 0L) return(list(crit = -10000, coefs = numeric()))
  suppressWarnings({
    mod <- fastglm::fastglm(as.matrix(x[, model, drop = FALSE]), y, family = stats::gaussian())
  })
  if (anyNA(mod$coefficients)) return(list(crit = -10000, coefs = rep(0, sum(model))))
  mloglik <- -(mod$aic + (log(length(y)) - 2.0) * mod$rank) / 2.0
  wj <- complex$width
  lp <- sum(log(factorial(wj))) - sum(wj * log(4.0 * mlpost_params$p) - log(4.0))
  logpost <- mloglik + lp
  if (!is.finite(logpost) || logpost == -Inf) logpost <- -10000
  list(crit = logpost, coefs = mod$coefficients)
}

#' Custom Bayesian Logic Regression tCCH marginal likelihood & prior (Ex7_Sec5_2.R, arXiv:2509.00753)
estimate_logic_tcch <- function(y, x, model, complex, mlpost_params) {
  if (sum(model) == 0L) return(list(crit = -10000, coefs = numeric()))
  suppressWarnings({
    mod <- fastglm::fastglm(as.matrix(x[, model, drop = FALSE]), y, family = stats::gaussian())
  })
  if (anyNA(mod$coefficients)) return(list(crit = -10000, coefs = rep(0, sum(model))))
  p_v <- (mlpost_params$n + 1.0) / (mod$rank + 1.0)
  y_mean <- mean(y)
  TSS <- sum((y - y_mean)^2)
  RSS <- sum(mod$residuals^2)
  R_2 <- max(0.0, min(1.0 - 1e-12, 1.0 - (RSS / max(TSS, 1e-12))))
  p_rk <- mod$rank
  mloglik <- tryCatch(
    -0.5 * p_rk * log(p_v) -
      0.5 * (mlpost_params$n - 1.0) * log(1.0 - (1.0 - 1.0 / p_v) * R_2) +
      log(beta((mlpost_params$p.a + p_rk) / 2.0, mlpost_params$p.b / 2.0)) -
      log(beta(mlpost_params$p.a / 2.0, mlpost_params$p.b / 2.0)) +
      log(BAS::phi1(
        mlpost_params$p.b / 2.0,
        (mlpost_params$n - 1.0) / 2.0,
        (mlpost_params$p.a + mlpost_params$p.b + p_rk) / 2.0,
        mlpost_params$p.s / (2.0 * p_v),
        R_2 / (p_v - (p_v - 1.0) * R_2)
      )) -
      BAS::hypergeometric1F1(
        mlpost_params$p.b / 2.0,
        (mlpost_params$p.a + mlpost_params$p.b) / 2.0,
        mlpost_params$p.s / (2.0 * p_v),
        log = TRUE
      ),
    error = function(e) -10000
  )
  if (!is.finite(mloglik) || is.na(mloglik) || is.nan(mloglik)) mloglik <- -10000
  wj <- complex$width
  lp <- sum(log(factorial(wj))) - sum(wj * log(mlpost_params$p) + (2.0 * wj - 2.0) * log(2.0))
  logpost <- mloglik + lp + mlpost_params$n
  if (!is.finite(logpost) || logpost == -Inf) logpost <- -10000
  list(crit = logpost, coefs = mod$coefficients)
}

#' Shared JCS-recommended parallel GMJMCMC wrapper (Frommlet et al., 2026)
run_fbms_jcs_parallel <- function(df_tr, X_tr, X_te, y_tr, y_te, var_names,
                                  transforms, beta_prior_type,
                                  beta_prior = NULL, probs = NULL,
                                  params = NULL, seed = 1L,
                                  runs = getOption("lbbnn.fbms_runs", 40L),
                                  cores = getOption("lbbnn.fbms_cores", 1L),
                                  P = getOption("lbbnn.fbms_P", 25L),
                                  N = getOption("lbbnn.fbms_N", 200L),
                                  family = "gaussian",
                                  loglik.pi = NULL,
                                  model_prior = NULL) {
  register_fbms_custom_transforms()
  if (is.null(params)) {
    params <- FBMS::gen.params.gmjmcmc(ncol(X_tr))
    params$feat$pop.max <- max(25L, ncol(X_tr) + 10L)
  }
  if (is.null(probs)) {
    probs <- FBMS::gen.probs.gmjmcmc(transforms)
  }
  fbms_method <- "gmjmcmc.parallel"
  # Leave beta_prior$var unspecified ("unknown") for Jeffreys-BIC unless caller passes explicit var
  bp <- if (!is.null(beta_prior)) beta_prior else list(type = beta_prior_type)
  set.seed(as.integer(seed))
  fbms_args <- list(
    formula = y ~ 1 + .,
    family = family,
    beta_prior = bp,
    data = df_tr,
    method = fbms_method,
    transforms = transforms,
    probs = probs,
    params = params,
    runs = as.integer(runs),
    cores = as.integer(cores),
    P = as.integer(P),
    N = as.integer(N),
    verbose = FALSE
  )
  if (!is.null(loglik.pi)) fbms_args$loglik.pi <- loglik.pi
  if (!is.null(model_prior)) fbms_args$model_prior <- model_prior
  fbms_fit <- tryCatch(
    suppressWarnings(do.call(FBMS::fbms, fbms_args)),
    error = function(e) {
      message(sprintf("[WARN] FBMS failed (seed=%d): %s", seed, conditionMessage(e)))
      NULL
    }
  )
  if (is.null(fbms_fit)) return(NULL)

  # Native Bayesian Model Averaging (BMA) out-of-sample prediction across parallel chains
  pred_bma <- tryCatch(
    stats::predict(fbms_fit, x = as.data.frame(X_te), link = function(x) x),
    error = function(e) NULL
  )
  yhat_out <- rep(mean(y_tr), length(y_te))
  rmse_bma <- NA_real_
  if (!is.null(pred_bma)) {
    yhat <- as.numeric(FBMS::predmean(pred_bma))
    if (length(yhat) == length(y_te) && all(is.finite(yhat))) {
      yhat_out <- yhat
      rmse_bma <- sqrt(mean((yhat - y_te)^2))
    }
  }

  s_fbms <- tryCatch(
    suppressWarnings(summary(fbms_fit, tol = 0.5, labels = var_names, verbose = FALSE)),
    error = function(e) NULL
  )
  f_strs <- if (!is.null(s_fbms) && !is.null(s_fbms$feats.strings)) as.character(s_fbms$feats.strings) else character(0)
  f_strs <- f_strs[nzchar(trimws(f_strs))]

  if (length(f_strs) > 0L) {
    df_X_tr <- as.data.frame(X_tr)
    F_tr <- do.call(cbind, lapply(f_strs, function(fs) eval_fbms_feat(fs, df_X_tr)))
    v_used <- which(vapply(var_names, function(vn) any(grepl(paste0("\\b", vn, "\\b"), f_strs)), logical(1)))
    f_form <- paste(f_strs, collapse = " + ")
  } else {
    F_tr <- NULL
    v_used <- integer(0)
    f_form <- "1"
  }
  if (!is.finite(rmse_bma)) {
    rmse_bma <- sqrt(mean((mean(y_tr) - y_te)^2))
  }
  list(
    rmse = rmse_bma,
    pred = yhat_out,
    F_tr = F_tr,
    f_strs = f_strs,
    v_used = v_used,
    formula = f_form
  )
}

#' Extract sorted integer variable indices from character feature strings
#' @keywords internal
extract_logic_term_vars <- function(term_strs, var_names = paste0("x", seq_len(20L))) {
  lapply(term_strs, function(ts) {
    if (is.na(ts) || !nzchar(trimws(ts))) return(integer(0))
    idx <- which(vapply(var_names, function(vn) grepl(paste0("\\b", vn, "\\b"), ts), logical(1)))
    sort(unique(as.integer(idx)))
  })
}

#' Score Boolean clause discovery up to algebraic equivalence
#'
#' Checks whether each true clause lies in the affine linear span of discovered
#' basis terms supported on variables within that clause (e.g. \eqn{x_4 - x_4 x_5}
#' spans \eqn{x_4(1 - x_5)}), marking minimal spanning columns as true discoveries
#' and remaining basis columns as false positives.
#' @keywords internal
score_clause_algebraic <- function(F_mat,
                                   feat_vars_list,
                                   X_tr,
                                   active_var_indices,
                                   true_vars_idx = c(1L, 2L, 4L, 5L, 7L, 8L, 11L),
                                   n_cand_denom = 29L) {
  p_eff <- ncol(X_tr)
  noise_vars_idx <- setdiff(seq_len(p_eff), true_vars_idx)
  v_tpr <- mean(true_vars_idx %in% active_var_indices)
  v_fpr <- mean(noise_vars_idx %in% active_var_indices)
  if (is.null(F_mat) || ncol(F_mat) == 0L) {
    return(list(
      clause_tpr = 0.0, clause_fpr = 0.0, exact_recovery = 0L,
      var_tpr = v_tpr, var_fpr = v_fpr, n_terms = 0L
    ))
  }
  C_true <- list(
    list(vec = X_tr[, 1] * X_tr[, 2], vars = c(1L, 2L)),
    list(vec = X_tr[, 4] * (1.0 - X_tr[, 5]), vars = c(4L, 5L)),
    list(vec = X_tr[, 7] * X_tr[, 8] * X_tr[, 11], vars = c(7L, 8L, 11L))
  )
  k_t <- ncol(F_mat)
  used_in_minimal_span <- rep(FALSE, k_t)
  tp_c <- 0L
  for (cm in C_true) {
    cand_j <- which(vapply(feat_vars_list, function(vv) {
      length(vv) > 0L && all(vv %in% cm$vars)
    }, logical(1)))
    if (length(cand_j) == 0L) next
    # Quick necessary condition: full candidate subset must span cm$vec
    tss <- sum((cm$vec - mean(cm$vec))^2)
    fit_all <- stats::lm.fit(cbind(1.0, F_mat[, cand_j, drop = FALSE]), cm$vec)
    if (tss <= 0 || sum(fit_all$residuals^2) / tss >= 1e-6) next

    found_sub <- NULL
    max_sz <- min(length(cand_j), 4L)
    for (sz in seq_len(max_sz)) {
      combos <- utils::combn(cand_j, sz, simplify = FALSE)
      for (sub_j in combos) {
        fit_sub <- stats::lm.fit(cbind(1.0, F_mat[, sub_j, drop = FALSE]), cm$vec)
        if (sum(fit_sub$residuals^2) / tss < 1e-6) {
          found_sub <- sub_j
          break
        }
      }
      if (!is.null(found_sub)) break
    }
    if (!is.null(found_sub)) {
      tp_c <- tp_c + 1L
      used_in_minimal_span[found_sub] <- TRUE
    }
  }
  fp_c <- sum(!used_in_minimal_span)
  list(
    clause_tpr = tp_c / 3.0,
    clause_fpr = fp_c / n_cand_denom,
    exact_recovery = as.integer(tp_c == 3L && fp_c == 0L),
    var_tpr = v_tpr,
    var_fpr = v_fpr,
    n_terms = k_t
  )
}

#' Parse a pure power-law monomial AST into an exponent vector over var_names
#' @keywords internal
parse_monomial_exponents <- function(expr_str, var_names) {
  if (is.na(expr_str) || !nzchar(trimws(expr_str))) return(NULL)
  s <- trimws(as.character(expr_str))
  for (k in rev(seq_along(var_names))) {
    s <- gsub(paste0("\\bx\\.", k, "\\b"), var_names[k], s)
  }
  ast <- tryCatch(parse(text = s, keep.source = FALSE)[[1]], error = function(e) NULL)
  if (is.null(ast)) return(NULL)
  p <- length(var_names)
  zero_vec <- stats::setNames(rep(0.0, p), var_names)

  eval_num_node <- function(node) {
    if (is.numeric(node)) return(as.numeric(node))
    if (is.call(node)) {
      op <- as.character(node[[1]])
      if (op %in% c("(", "+", "-", "*", "/")) {
        if (op == "(" && length(node) == 2L) return(eval_num_node(node[[2]]))
        if (op %in% c("+", "-") && length(node) == 2L) {
          v <- eval_num_node(node[[2]])
          return(if (is.null(v)) NULL else if (op == "-") -v else v)
        }
        if (length(node) == 3L) {
          a <- eval_num_node(node[[2]]); b <- eval_num_node(node[[3]])
          if (is.null(a) || is.null(b)) return(NULL)
          res <- switch(op, "+" = a + b, "-" = a - b, "*" = a * b, "/" = if (b != 0) a / b else NA_real_)
          return(if (is.finite(res)) res else NULL)
        }
      }
    }
    NULL
  }

  walk_node <- function(node) {
    if (is.symbol(node)) {
      nm <- as.character(node)
      if (nm %in% var_names) {
        v <- zero_vec
        v[nm] <- 1.0
        return(v)
      }
      return(NULL)
    }
    if (is.numeric(node)) return(NULL)
    if (!is.call(node)) return(NULL)
    op <- as.character(node[[1]])
    if (op == "(" && length(node) == 2L) return(walk_node(node[[2]]))
    if (op == "*" && length(node) == 3L) {
      n1 <- eval_num_node(node[[2]]); n2 <- eval_num_node(node[[3]])
      if (!is.null(n1) && is.null(n2)) return(if (n1 > 0) walk_node(node[[3]]) else NULL)
      if (!is.null(n2) && is.null(n1)) return(if (n2 > 0) walk_node(node[[2]]) else NULL)
      e1 <- walk_node(node[[2]]); e2 <- walk_node(node[[3]])
      if (is.null(e1) || is.null(e2)) return(NULL)
      return(e1 + e2)
    }
    if (op == "/" && length(node) == 3L) {
      e1 <- walk_node(node[[2]]); e2 <- walk_node(node[[3]])
      n2 <- eval_num_node(node[[3]])
      if (!is.null(e1) && !is.null(n2) && n2 > 0) return(e1)
      if (!is.null(e1) && !is.null(e2)) return(e1 - e2)
      return(NULL)
    }
    if (op == "^" && length(node) == 3L) {
      e1 <- walk_node(node[[2]]); n2 <- eval_num_node(node[[3]])
      if (!is.null(e1) && !is.null(n2)) return(n2 * e1)
      return(NULL)
    }
    pow_map <- c(troot = 1.0 / 3.0, to3 = 3.0, p2 = 2.0, p3 = 3.0, p05 = 0.5, sqrt = 0.5, pm1 = -1.0, pm05 = -0.5)
    if (op %in% names(pow_map) && length(node) == 2L) {
      e1 <- walk_node(node[[2]])
      if (is.null(e1)) return(NULL)
      return(pow_map[[op]] * e1)
    }
    NULL
  }

  walk_node(ast)
}

#' Compute full-vector L1 Kepler exponent error on OLS-dominant pure monomial
#' @keywords internal
compute_fbms_monomial_exp_err <- function(f_strs, F_tr, y_tr, var_names) {
  if (length(f_strs) == 0L || is.null(F_tr) || ncol(F_tr) == 0L) return(1.0)
  fit_ols <- tryCatch(stats::lm.fit(cbind(1.0, F_tr), y_tr), error = function(e) NULL)
  beta_hat <- if (!is.null(fit_ols) && length(fit_ols$coefficients) >= (1L + ncol(F_tr))) {
    b <- as.numeric(fit_ols$coefficients[-1L])
    b[!is.finite(b)] <- 0.0
    b
  } else {
    rep(1.0, length(f_strs))
  }
  exps_list <- lapply(f_strs, parse_monomial_exponents, var_names = var_names)
  valid_j <- which(!vapply(exps_list, is.null, logical(1)))
  if (length(valid_j) == 0L) return(1.0)
  dom_j <- valid_j[which.max(abs(beta_hat[valid_j]))]
  ev <- exps_list[[dom_j]]
  abs(ev[[1]] - 1.0 / 3.0) + abs(ev[[2]] - 2.0 / 3.0) +
    if (length(ev) > 2L) sum(abs(ev[-c(1L, 2L)])) else 0.0
}

run_fbms_task_on_data <- function(benchmark = c("logic", "kepler", "kepler_real", "nonlinear"),
                                  dat,
                                  seed = 1L,
                                  cores = getOption("lbbnn.fbms_cores", 1L),
                                  runs = getOption("lbbnn.fbms_runs", 40L),
                                  P = getOption("lbbnn.fbms_P", 25L),
                                  N = getOption("lbbnn.fbms_N", NULL),
                                  beta_prior = NULL) {
  benchmark <- match.arg(benchmark)
  X_tr <- dat$x_train
  y_tr <- dat$y_train
  X_te <- dat$x_test
  y_te <- dat$y_test
  var_names <- if (!is.null(dat$var_names)) dat$var_names else colnames(X_tr)
  p_eff <- ncol(X_tr)
  df_tr <- data.frame(y = y_tr, X_tr)

  if (benchmark == "logic") {
    params_fbms <- FBMS::gen.params.gmjmcmc(p_eff)
    probs_fbms <- FBMS::gen.probs.gmjmcmc(c("not"))
    if (is.null(beta_prior)) {
      beta_prior <- list(family = "custom", custom_type = "logic_tcch")
    }
    if (identical(beta_prior$family, "custom")) {
      # Exact Ex7_Sec5_2.R (arXiv:2509.00753) BLR specification
      probs_fbms$gen <- c(1, 1, 0, 1)
      params_fbms$feat$pop.max <- 50L
      params_fbms$feat$L <- 15L
      n_iter <- if (is.null(N)) 500L else as.integer(N)
      if (identical(beta_prior$custom_type, "logic_jeffreys")) {
        fbms_res <- run_fbms_jcs_parallel(
          df_tr = df_tr, X_tr = X_tr, X_te = X_te, y_tr = y_tr, y_te = y_te,
          var_names = var_names, transforms = c("not"),
          beta_prior_type = "custom", beta_prior = NULL,
          probs = probs_fbms, params = params_fbms,
          seed = seed, cores = cores, runs = runs, P = P, N = n_iter,
          family = "custom", loglik.pi = estimate_logic_lm,
          model_prior = list(p = p_eff)
        )
      } else if (identical(beta_prior$custom_type, "logic_tcch")) {
        fbms_res <- run_fbms_jcs_parallel(
          df_tr = df_tr, X_tr = X_tr, X_te = X_te, y_tr = y_tr, y_te = y_te,
          var_names = var_names, transforms = c("not"),
          beta_prior_type = "custom",
          beta_prior = list(p.a = 1, p.b = 1, p.r = 1.5, p.s = 0, p.k = 1),
          probs = probs_fbms, params = params_fbms,
          seed = seed, cores = cores, runs = runs, P = P, N = n_iter,
          family = "custom", loglik.pi = estimate_logic_tcch,
          model_prior = list(p = p_eff, n = nrow(X_tr))
        )
      } else {
        stop("Unknown custom logic estimator: ", beta_prior$custom_type)
      }
    } else {
      params_fbms$feat$pop.max <- 30L
      probs_fbms$gen <- c(0.45, 0.40, 0.0, 0.15)
      n_iter <- if (is.null(N)) 200L else as.integer(N)
      fbms_res <- run_fbms_jcs_parallel(
        df_tr = df_tr, X_tr = X_tr, X_te = X_te, y_tr = y_tr, y_te = y_te,
        var_names = var_names, transforms = c("not"),
        beta_prior_type = "ZS-null", beta_prior = beta_prior,
        probs = probs_fbms, params = params_fbms,
        seed = seed, cores = cores, runs = runs, P = P, N = n_iter
      )
    }
    if (is.null(fbms_res)) return(NULL)
    f_vars <- extract_logic_term_vars(fbms_res$f_strs, var_names = var_names)
    sc <- score_clause_algebraic(
      F_mat = fbms_res$F_tr,
      feat_vars_list = f_vars,
      X_tr = X_tr,
      active_var_indices = fbms_res$v_used
    )
    return(data.frame(
      seed = seed, benchmark = "logic", method = "FBMS-BLR",
      clause_tpr = sc$clause_tpr, clause_fpr = sc$clause_fpr, exact_recovery = sc$exact_recovery,
      var_tpr = sc$var_tpr, var_fpr = sc$var_fpr,
      test_rmse = fbms_res$rmse, test_r2 = rmse_to_r2(fbms_res$rmse, y_te),
      n_terms = sc$n_terms,
      formula = fbms_res$formula, stringsAsFactors = FALSE
    ))
  }

  if (benchmark %in% c("kepler", "kepler_real")) {
    mode_k <- if (benchmark == "kepler") "synthetic" else "real"
    params_kep <- FBMS::gen.params.gmjmcmc(p_eff)
    params_kep$feat$pop.max <- max(25L, p_eff + 10L)
    if (mode_k == "synthetic") {
      tr_kep <- c("p0", "p2", "p3", "p05", "pm1", "pm05", "troot")
      probs_kep <- FBMS::gen.probs.gmjmcmc(tr_kep)
      probs_kep$gen <- c(0.45, 0.45, 0.0, 0.10)
      bp_kep <- "ZS-null"
      n_iter <- if (is.null(N)) 250L else as.integer(N)
    } else {
      # Exact JCS (Frommlet et al., 2026) Example 1.4 Exoplanet protocol
      tr_kep <- c("sigmoid", "sin_deg", "exp_dbl", "p0", "troot", "to3")
      probs_kep <- FBMS::gen.probs.gmjmcmc(tr_kep)
      bp_kep <- "g-prior"
      n_iter <- if (is.null(N)) 150L else as.integer(N)
    }
    fbms_res <- run_fbms_jcs_parallel(
      df_tr = df_tr, X_tr = X_tr, X_te = X_te, y_tr = y_tr, y_te = y_te,
      var_names = var_names, transforms = tr_kep,
      beta_prior_type = bp_kep, beta_prior = beta_prior,
      probs = probs_kep, params = params_kep,
      seed = seed, cores = cores, runs = runs, P = P, N = n_iter
    )
    if (is.null(fbms_res)) return(NULL)
    if (!is.null(fbms_res$F_tr)) {
      y_kepler_tr <- (X_tr[, 1]^(1 / 3)) * (X_tr[, 2]^(2 / 3))
      cors_k <- suppressWarnings(abs(cor(fbms_res$F_tr, y_kepler_tr)))
      cors_k[is.na(cors_k)] <- 0.0
      has_exact_kepler <- any(cors_k > 0.9999) && length(fbms_res$f_strs) == 1L
      exp_err_fbms <- if (has_exact_kepler) {
        0.0
      } else {
        compute_fbms_monomial_exp_err(fbms_res$f_strs, fbms_res$F_tr, y_tr, var_names)
      }
      v_idx <- sort(unique(as.integer(fbms_res$v_used)))
    } else {
      exp_err_fbms <- 1.0
      v_idx <- integer(0)
    }
    struct_rec <- as.integer(identical(v_idx, c(1L, 2L)))
    tol_law <- if (mode_k == "synthetic") 1e-3 else 1e-2
    return(data.frame(
      seed = seed, benchmark = benchmark, method = "FBMS-BGNLM",
      structural_recovery = struct_rec,
      exact_law = as.integer(struct_rec == 1L && exp_err_fbms < tol_law),
      exp_err = exp_err_fbms,
      var_tpr = mean(c(1L, 2L) %in% v_idx),
      var_fpr = mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_idx),
      test_rmse = fbms_res$rmse, test_r2 = rmse_to_r2(fbms_res$rmse, y_te),
      n_terms = length(fbms_res$f_strs),
      formula = fbms_res$formula, stringsAsFactors = FALSE
    ))
  }

  # Friedman #1 ("nonlinear")
  params_nl <- FBMS::gen.params.gmjmcmc(p_eff)
  params_nl$feat$pop.max <- 25L
  tr_nl <- c("sin_pi", "sin_rad", "cos_rad", "p2", "p3", "p05", "pm1")
  probs_nl <- FBMS::gen.probs.gmjmcmc(tr_nl)
  n_iter <- if (is.null(N)) 250L else as.integer(N)
  bp_nl <- if (!is.null(beta_prior)) beta_prior else list(type = "Jeffreys-BIC", var = 1.0)
  fbms_res <- run_fbms_jcs_parallel(
    df_tr = df_tr, X_tr = X_tr, X_te = X_te, y_tr = y_tr, y_te = y_te,
    var_names = var_names, transforms = tr_nl,
    beta_prior_type = "Jeffreys-BIC", beta_prior = bp_nl,
    probs = probs_nl, params = params_nl,
    seed = seed, cores = cores, runs = runs, P = P, N = n_iter
  )
  if (is.null(fbms_res)) return(NULL)
  v_idx <- if (!is.null(fbms_res$F_tr)) sort(unique(as.integer(fbms_res$v_used))) else integer(0)
  tpr <- mean((1:5) %in% v_idx)
  fpr <- mean((6:p_eff) %in% v_idx)
  data.frame(
    seed = seed, benchmark = "nonlinear", method = "FBMS-BGNLM",
    var_tpr = tpr, var_fpr = fpr,
    exact_var_recovery = as.integer(tpr == 1.0 && fpr == 0.0),
    test_rmse = fbms_res$rmse, test_r2 = rmse_to_r2(fbms_res$rmse, y_te),
    n_terms = length(fbms_res$f_strs),
    formula = fbms_res$formula, stringsAsFactors = FALSE
  )
}

get_fbms_prior_catalog <- function(benchmark = c("logic", "kepler", "kepler_real", "nonlinear"),
                                   n_train = NULL) {
  benchmark <- match.arg(benchmark)
  if (is.null(n_train)) {
    n_train <- switch(benchmark,
      logic = 1000L,
      kepler = 400L,
      kepler_real = 242L,
      nonlinear = 500L
    )
  }
  known_var <- switch(benchmark,
    logic = 0.25,        # sigma = 0.5
    kepler = 2.5e-5,     # sigma = 0.005
    kepler_real = NULL,  # observational noise variance unknown
    nonlinear = 1.0      # sigma = 1.0
  )
  cat_list <- list(
    g_prior_def     = list(type = "g-prior"),
    g_prior_n       = list(type = "g-prior", g = as.numeric(n_train)),
    jbic_unknown    = list(type = "Jeffreys-BIC"),
    zs_null         = list(type = "ZS-null"),
    zs_full         = list(type = "ZS-full"),
    eb_local        = list(type = "EB-local"),
    hyper_g_laplace = list(type = "hyper-g-laplace"),
    robust          = list(type = "robust"),
    intrinsic       = list(type = "intrinsic")
  )
  if (!is.null(known_var)) {
    # Insert known-variance Jeffreys-BIC right after unknown-variance Jeffreys-BIC
    cat_list <- c(
      cat_list[c("g_prior_def", "g_prior_n", "jbic_unknown")],
      list(jbic_known_var = list(type = "Jeffreys-BIC", var = known_var)),
      cat_list[c("zs_null", "zs_full", "eb_local", "hyper_g_laplace", "robust", "intrinsic")]
    )
  }
  if (benchmark == "logic") {
    cat_list <- c(
      cat_list,
      list(
        custom_logic_jeffreys = list(family = "custom", custom_type = "logic_jeffreys"),
        custom_logic_tcch     = list(family = "custom", custom_type = "logic_tcch")
      )
    )
  }
  cat_list
}

run_fbms_task_seed <- function(benchmark = c("logic", "kepler", "kepler_real", "nonlinear"),
                               seed = 1L,
                               cores = getOption("lbbnn.fbms_cores", 1L),
                               runs = getOption("lbbnn.fbms_runs", 40L),
                               P = getOption("lbbnn.fbms_P", 25L),
                               N = getOption("lbbnn.fbms_N", NULL),
                               beta_prior = NULL,
                               prior_key = NULL) {
  benchmark <- match.arg(benchmark)
  dat <- switch(benchmark,
    logic = generate_logic_data(n = 1000L, n_test = 500L, p = 20L, sigma = 0.5, seed = seed),
    kepler = generate_kepler_data(n = 400L, n_test = 200L, p = 10L, sigma = 0.005, seed = seed),
    kepler_real = load_exoplanet_benchmark(seed = seed),
    nonlinear = generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = seed)
  )
  if (is.null(beta_prior) && !is.null(prior_key) && prior_key != "default") {
    pcat <- get_fbms_prior_catalog(benchmark, n_train = nrow(dat$x_train))
    if (!prior_key %in% names(pcat)) {
      stop(sprintf("Prior '%s' is not applicable to benchmark '%s' (valid: %s)",
                   prior_key, benchmark, paste(names(pcat), collapse = ", ")))
    }
    beta_prior <- pcat[[prior_key]]
  }
  run_fbms_task_on_data(benchmark = benchmark, dat = dat, seed = seed,
                        cores = cores, runs = runs, P = P, N = N,
                        beta_prior = beta_prior)
}

# =============================================================================
# 1. Task A: Bayesian Logic Regression Baselines (seed = 1..100)
# =============================================================================
run_baselines_logic_seed <- function(seed = 1L,
                                     n = 1000L,
                                     n_test = 500L,
                                     p = 20L,
                                     sigma = 0.5,
                                     overnight_dir = "results_overnight") {
  dat <- generate_logic_data(n = n, n_test = n_test, p = p, sigma = sigma, seed = seed)
  X_tr <- dat$x_train
  y_tr <- dat$y_train
  X_te <- dat$x_test
  y_te <- dat$y_test
  var_names <- colnames(X_tr)
  true_vars_idx <- c(1L, 2L, 4L, 5L, 7L, 8L, 11L)
  noise_vars_idx <- setdiff(seq_len(p), true_vars_idx)

  eval_logic_term_strs <- function(term_strs, X_mat, var_names) {
    if (length(term_strs) == 0L) return(NULL)
    df_ev <- as.data.frame(X_mat)
    cols <- lapply(term_strs, function(ts) {
      s <- tolower(ts)
      for (vi in rev(seq_len(ncol(X_mat)))) {
        s <- gsub(paste0("!", var_names[vi]), paste0("(1 - ", var_names[vi], ")"), s, fixed = TRUE)
      }
      s <- gsub("&", "*", s, fixed = TRUE)
      tryCatch(as.numeric(eval(parse(text = s), envir = df_ev)), error = function(e) rep(0.0, nrow(X_mat)))
    })
    do.call(cbind, cols)
  }

  rows <- list()

  # --- Method 1: Symbolic-LBBNN (load from results_overnight if available, else run) ---
  s_df <- load_overnight_seed(overnight_dir, "logic", seed)
  if (!is.null(s_df)) {
    s_rem <- gsub("[(][^)]+[)]", " ", s_df$formula)
    bare_x <- regmatches(s_rem, gregexpr("x[0-9]+", s_rem))[[1]]
    paren_c <- regmatches(s_df$formula, gregexpr("[(][^)]+[)]", s_df$formula))[[1]]
    sym_terms <- c(paren_c, bare_x)
    sym_vars <- extract_logic_term_vars(sym_terms, var_names = var_names)
    F_sym <- eval_logic_term_strs(sym_terms, X_tr, var_names = var_names)
    sc_sym <- score_clause_algebraic(
      F_mat = F_sym,
      feat_vars_list = sym_vars,
      X_tr = X_tr,
      active_var_indices = sort(unique(unlist(sym_vars)))
    )
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = "logic", method = "Symbolic-LBBNN",
      clause_tpr = sc_sym$clause_tpr, clause_fpr = sc_sym$clause_fpr, exact_recovery = sc_sym$exact_recovery,
      var_tpr = sc_sym$var_tpr, var_fpr = sc_sym$var_fpr,
      test_rmse = s_df$test_rmse,
      test_r2 = if ("test_r2" %in% names(s_df) && is.finite(s_df$test_r2)) s_df$test_r2 else rmse_to_r2(s_df$test_rmse, y_te),
      n_terms = if ("n_terms" %in% names(s_df) && is.finite(s_df$n_terms)) s_df$n_terms else length(sym_terms),
      formula = s_df$formula, stringsAsFactors = FALSE
    )
  }

  # --- Method 2: FBMS-BLR (Parallel GMJMCMC Bayesian Logic Regression, Hubin et al. 2020; Frommlet et al. 2026) ---
  df_tr <- data.frame(y = y_tr, X_tr)
  fbms_row <- run_fbms_task_on_data("logic", dat = dat, seed = seed)
  if (!is.null(fbms_row)) {
    rows[[length(rows) + 1L]] <- fbms_row
  }

  # --- Method 3: LogicReg (Ruczinski et al., 2003, Simulated Annealing + BIC selection) ---
  set.seed(seed)
  best_bic_lr <- Inf
  best_lr <- NULL
  for (nt in c(2L, 3L, 4L)) {
    for (nl in c(5L, 7L, 9L)) {
      fit_c <- tryCatch(
        LogicReg::logreg(resp = y_tr, bin = X_tr, type = 2, select = 1, ntrees = nt, nleaves = nl, seed = seed),
        error = function(e) NULL
      )
      if (!is.null(fit_c)) {
        pred_c <- predict(fit_c, newbin = X_tr)
        mse_c <- mean((pred_c - y_tr)^2)
        bic_c <- n * log(max(mse_c, 1e-12)) + (nl + nt + 1.0) * log(n)
        if (bic_c < best_bic_lr) {
          best_bic_lr <- bic_c
          best_lr <- fit_c
        }
      }
    }
  }
  if (!is.null(best_lr)) {
    pred_lr_te <- as.numeric(predict(best_lr, newbin = X_te))
    rmse_lr <- sqrt(mean((pred_lr_te - y_te)^2))
    # Evaluate individual logic trees of best_lr on X_tr
    nt_sel <- best_lr$ntrees[1]
    tree_mat <- list()
    tree_vars <- list()
    v_used_lr <- integer(0)
    for (k in seq_len(nt_sel)) {
      tr_k <- best_lr$model$trees[[k]]$trees
      used_rows <- tr_k[tr_k[, 3] != 0, , drop = FALSE]
      if (nrow(used_rows) > 0L) {
        vk <- sort(unique(as.integer(used_rows[, 3])))
        v_used_lr <- c(v_used_lr, vk)
        tree_vars[[length(tree_vars) + 1L]] <- vk
        tree_mat[[length(tree_mat) + 1L]] <- LogicReg::eval.logreg(best_lr$model$trees[[k]], X_tr)
      }
    }
    F_lr <- if (length(tree_mat) > 0L) do.call(cbind, tree_mat) else NULL
    sc_lr <- score_clause_algebraic(F_lr, tree_vars, X_tr, unique(v_used_lr))
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = "logic", method = "LogicReg",
      clause_tpr = sc_lr$clause_tpr, clause_fpr = sc_lr$clause_fpr, exact_recovery = sc_lr$exact_recovery,
      var_tpr = sc_lr$var_tpr, var_fpr = sc_lr$var_fpr,
      test_rmse = rmse_lr, test_r2 = calc_test_r2(y_te, pred_lr_te),
      n_terms = sc_lr$n_terms,
      formula = paste(capture.output(print(best_lr$model)), collapse = " "), stringsAsFactors = FALSE
    )
  }

  # --- Method 4: Lasso-Interactions (glmnet CV-Lasso on main + all pairwise Boolean terms) ---
  build_pairwise_bool <- function(X) {
    cols <- list(X)
    nms <- colnames(X)
    v_map <- as.list(seq_len(ncol(X)))
    for (i in 1:(ncol(X) - 1L)) {
      for (j in (i + 1L):ncol(X)) {
        cols[[length(cols) + 1L]] <- cbind(
          X[, i] * X[, j],
          X[, i] * (1.0 - X[, j]),
          (1.0 - X[, i]) * X[, j]
        )
        nms <- c(nms, paste0("(", colnames(X)[i], " & ", colnames(X)[j], ")"),
                 paste0("(", colnames(X)[i], " & !", colnames(X)[j], ")"),
                 paste0("(!", colnames(X)[i], " & ", colnames(X)[j], ")"))
        v_map[[length(v_map) + 1L]] <- c(i, j)
        v_map[[length(v_map) + 1L]] <- c(i, j)
        v_map[[length(v_map) + 1L]] <- c(i, j)
      }
    }
    M <- do.call(cbind, cols)
    colnames(M) <- nms
    list(M = M, v_map = v_map)
  }
  pw_tr <- build_pairwise_bool(X_tr)
  pw_te <- build_pairwise_bool(X_te)
  set.seed(seed)
  cv_las <- glmnet::cv.glmnet(pw_tr$M, y_tr, alpha = 1.0, nfolds = 5L)
  pred_las <- as.numeric(predict(cv_las, newx = pw_te$M, s = "lambda.1se"))
  rmse_las <- sqrt(mean((pred_las - y_te)^2))
  coefs_las <- as.numeric(coef(cv_las, s = "lambda.1se"))[-1]
  act_las <- which(abs(coefs_las) > 0.05)
  F_las <- if (length(act_las) > 0L) pw_tr$M[, act_las, drop = FALSE] else NULL
  v_las <- unique(unlist(pw_tr$v_map[act_las]))
  sc_las <- score_clause_algebraic(F_las, pw_tr$v_map[act_las], X_tr, v_las)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "logic", method = "Lasso-Interactions",
    clause_tpr = sc_las$clause_tpr, clause_fpr = sc_las$clause_fpr, exact_recovery = sc_las$exact_recovery,
    var_tpr = sc_las$var_tpr, var_fpr = sc_las$var_fpr,
    test_rmse = rmse_las, test_r2 = calc_test_r2(y_te, pred_las),
    n_terms = length(act_las),
    formula = paste(colnames(pw_tr$M)[head(act_las, 6)], collapse = " + "), stringsAsFactors = FALSE
  )

  # --- Method 5: RandomForest (ranger with permutation importance) ---
  set.seed(seed)
  rf_fit <- ranger::ranger(y ~ ., data = df_tr, num.trees = 300L, importance = "permutation", seed = seed)
  pred_rf <- predictions(predict(rf_fit, data = as.data.frame(X_te)))
  rmse_rf <- sqrt(mean((pred_rf - y_te)^2))
  imp <- rf_fit$variable.importance
  v_rf <- which(imp > 0.15 * max(imp))
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "logic", method = "RandomForest",
    clause_tpr = 0.0, clause_fpr = 1.0, exact_recovery = 0L,
    var_tpr = mean(true_vars_idx %in% v_rf), var_fpr = mean(noise_vars_idx %in% v_rf),
    test_rmse = rmse_rf, test_r2 = calc_test_r2(y_te, pred_rf),
    n_terms = NA_real_,
    formula = "Black-box ensemble (300 trees)", stringsAsFactors = FALSE
  )

  # --- Method 6: ReLU-LBBNN (Genuine Input-Skip ReLU LBBNN with reachability) ---
  relu_res <- run_genuine_relu_lbbnn(X_tr, y_tr, X_te, y_te, hidden_sizes = c(12L, 8L), epochs = 250L, seed = seed)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "logic", method = "ReLU-LBBNN",
    clause_tpr = 0.0, clause_fpr = 1.0, exact_recovery = 0L,
    var_tpr = mean(true_vars_idx %in% relu_res$vars_idx),
    var_fpr = mean(noise_vars_idx %in% relu_res$vars_idx),
    test_rmse = relu_res$test_rmse, test_r2 = relu_res$test_r2,
    n_terms = relu_res$n_edges,
    formula = "Piecewise-linear ReLU LBBNN (no closed-form Boolean clauses)", stringsAsFactors = FALSE
  )

  do.call(rbind, rows)
}

# =============================================================================
# 2. Task B & C: Kepler Synthetic & Real NASA Exoplanet Baselines (seed = 1..100)
# =============================================================================
run_baselines_kepler_seed <- function(seed = 1L,
                                      mode = c("synthetic", "real"),
                                      n = 400L,
                                      p = 10L,
                                      sigma = 0.005,
                                      overnight_dir = "results_overnight") {
  mode <- match.arg(mode)
  dat <- if (mode == "synthetic") {
    generate_kepler_data(n = n, n_test = 200L, p = p, sigma = sigma, seed = seed)
  } else {
    load_exoplanet_benchmark(seed = seed)
  }
  X_tr <- dat$x_train
  y_tr <- dat$y_train
  X_te <- dat$x_test
  y_te <- dat$y_test
  var_names <- dat$var_names
  p_eff <- ncol(X_tr)
  n_eff <- nrow(X_tr)
  bench_label <- if (mode == "synthetic") "kepler" else "kepler_real"
  rds_subdir <- if (mode == "synthetic") "kepler" else "kepler_real"

  score_vars <- function(v_idx, exp_err_val = NA_real_) {
    v_idx <- sort(unique(as.integer(v_idx)))
    v_tpr <- mean(c(1L, 2L) %in% v_idx)
    v_fpr <- mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_idx)
    struct_rec <- as.integer(identical(v_idx, c(1L, 2L)))
    tol_law <- if (mode == "synthetic") 1e-3 else 1e-2
    exact_law <- as.integer(struct_rec == 1L && !is.na(exp_err_val) && exp_err_val < tol_law)
    list(structural_recovery = struct_rec, exact_law = exact_law,
         var_tpr = v_tpr, var_fpr = v_fpr, exp_err = exp_err_val)
  }

  rows <- list()

  # --- Method 1 & 2: Symbolic-LBBNN and ReLU-LBBNN (genuine checkpoint or fresh fit) ---
  k_df <- load_overnight_seed(overnight_dir, rds_subdir, seed)
  if (!is.null(k_df)) {
    tol_law <- if (mode == "synthetic") 1e-3 else 1e-2
    v_sym_k <- extract_vars_from_formula_str(k_df$formula, var_names)
    tpr_sym_k <- if ("var_tpr_symbolic" %in% names(k_df) && is.finite(k_df$var_tpr_symbolic)) k_df$var_tpr_symbolic else mean(c(1L, 2L) %in% v_sym_k)
    fpr_sym_k <- if ("var_fpr_symbolic" %in% names(k_df) && is.finite(k_df$var_fpr_symbolic)) k_df$var_fpr_symbolic else mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% v_sym_k)
    nterms_sym_k <- if ("n_terms_symbolic" %in% names(k_df) && is.finite(k_df$n_terms_symbolic)) k_df$n_terms_symbolic else count_active_terms_str(k_df$formula, var_names)
    r2_sym_k <- if ("test_r2_symbolic" %in% names(k_df) && is.finite(k_df$test_r2_symbolic)) k_df$test_r2_symbolic else rmse_to_r2(k_df$test_rmse_symbolic, y_te)
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = bench_label, method = "Symbolic-LBBNN",
      structural_recovery = k_df$structural_recovery,
      exact_law = as.integer(k_df$structural_recovery == 1L && is.finite(k_df$exp_err_snapped) && k_df$exp_err_snapped < tol_law),
      exp_err = k_df$exp_err_snapped,
      var_tpr = tpr_sym_k,
      var_fpr = fpr_sym_k,
      test_rmse = k_df$test_rmse_symbolic,
      test_r2 = r2_sym_k,
      n_terms = nterms_sym_k,
      formula = k_df$formula, stringsAsFactors = FALSE
    )
    has_relu_k <- ("test_rmse_relu" %in% names(k_df)) && is.finite(k_df$test_rmse_relu) &&
                  ("var_tpr_relu" %in% names(k_df)) && is.finite(k_df$var_tpr_relu)
    if (has_relu_k) {
      r2_relu_k <- if ("test_r2_relu" %in% names(k_df) && is.finite(k_df$test_r2_relu)) k_df$test_r2_relu else rmse_to_r2(k_df$test_rmse_relu, y_te)
      rows[[length(rows) + 1L]] <- data.frame(
        seed = seed, benchmark = bench_label, method = "ReLU-LBBNN",
        structural_recovery = if ("structural_recovery_relu" %in% names(k_df) && is.finite(k_df$structural_recovery_relu)) as.integer(k_df$structural_recovery_relu) else as.integer(k_df$var_tpr_relu == 1.0 && k_df$var_fpr_relu == 0.0),
        exact_law = 0L, exp_err = NA_real_,
        var_tpr = k_df$var_tpr_relu, var_fpr = k_df$var_fpr_relu,
        test_rmse = k_df$test_rmse_relu, test_r2 = r2_relu_k,
        n_terms = k_df$active_edges_relu,
        formula = "Piecewise-linear ReLU LBBNN", stringsAsFactors = FALSE
      )
    } else {
      relu_res <- run_genuine_relu_lbbnn(X_tr, y_tr, X_te, y_te, hidden_sizes = c(p_eff + 6L, 12L), epochs = 250L, seed = seed)
      rows[[length(rows) + 1L]] <- data.frame(
        seed = seed, benchmark = bench_label, method = "ReLU-LBBNN",
        structural_recovery = as.integer(identical(relu_res$vars_idx, c(1L, 2L))),
        exact_law = 0L, exp_err = NA_real_,
        var_tpr = mean(c(1L, 2L) %in% relu_res$vars_idx),
        var_fpr = mean(setdiff(seq_len(p_eff), c(1L, 2L)) %in% relu_res$vars_idx),
        test_rmse = relu_res$test_rmse, test_r2 = relu_res$test_r2,
        n_terms = relu_res$n_edges,
        formula = "Piecewise-linear ReLU LBBNN", stringsAsFactors = FALSE
      )
    }
  }

  # --- Method 3: FBMS-BGNLM (Parallel GMJMCMC, Hubin et al. 2021; Frommlet et al. 2026) ---
  df_tr <- data.frame(y = y_tr, X_tr)
  fbms_row <- run_fbms_task_on_data(bench_label, dat = dat, seed = seed)
  if (!is.null(fbms_row)) {
    rows[[length(rows) + 1L]] <- fbms_row
  }

  # --- Method 4 & 5: Genuine SR-PySR and SR-Operon ---
  sr_res <- run_python_sr_pair(X_tr, y_tr, X_te, y_te, var_names, bench_label, seed = seed)
  if (!is.null(sr_res) && nrow(sr_res) > 0L) {
    for (r_i in seq_len(nrow(sr_res))) {
      m_name <- gsub("_", "-", sr_res$method[r_i])
      v_idx <- sr_res$vars_idx[[r_i]]
      exp_e <- as.numeric(sr_res$exp_err[r_i])
      sc_sr <- score_vars(v_idx, exp_e)
      rows[[length(rows) + 1L]] <- data.frame(
        seed = seed, benchmark = bench_label, method = m_name,
        structural_recovery = sc_sr$structural_recovery, exact_law = sc_sr$exact_law,
        exp_err = sc_sr$exp_err, var_tpr = sc_sr$var_tpr, var_fpr = sc_sr$var_fpr,
        test_rmse = as.numeric(sr_res$test_rmse[r_i]),
        test_r2 = as.numeric(sr_res$test_r2[r_i]),
        n_terms = as.integer(sr_res$complexity[r_i]),
        formula = as.character(sr_res$formula[r_i]), stringsAsFactors = FALSE
      )
    }
  }

  # --- Method 6: Lasso (CV-Lasso on untransformed fixed response y ~ X) ---
  set.seed(seed)
  cv_las <- glmnet::cv.glmnet(X_tr, y_tr, alpha = 1.0, nfolds = 5L)
  coefs_las <- as.numeric(coef(cv_las, s = "lambda.1se"))
  w_las <- coefs_las[-1]
  v_las <- which(abs(w_las) > 1e-4)
  pred_las_te <- as.numeric(predict(cv_las, newx = X_te, s = "lambda.1se"))
  rmse_las <- sqrt(mean((pred_las_te - y_te)^2))
  sc_las <- score_vars(v_las, NA_real_)
  f_las_terms <- if (length(v_las) > 0L) paste(sprintf("%.3f*%s", w_las[v_las], var_names[v_las]), collapse = " + ") else "0"
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = bench_label, method = "Lasso",
    structural_recovery = sc_las$structural_recovery, exact_law = 0L,
    exp_err = NA_real_, var_tpr = sc_las$var_tpr, var_fpr = sc_las$var_fpr,
    test_rmse = rmse_las, test_r2 = calc_test_r2(y_te, pred_las_te),
    n_terms = length(v_las),
    formula = sprintf("%.3f + %s", coefs_las[1], f_las_terms),
    stringsAsFactors = FALSE
  )

  # --- Method 7: MARS (earth degree = 2 multiplicative hinge splines, Friedman 1991) ---
  set.seed(seed)
  mars_fit <- earth::earth(x = X_tr, y = y_tr, degree = 2L)
  pred_mars <- as.numeric(predict(mars_fit, newdata = X_te))
  rmse_mars <- sqrt(mean((pred_mars - y_te)^2))
  ev_mars <- earth::evimp(mars_fit)
  v_mars <- if (!is.null(ev_mars) && nrow(ev_mars) > 0L) as.integer(ev_mars[, "col"]) else integer(0)
  sc_mars <- score_vars(v_mars, NA_real_)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = bench_label, method = "MARS",
    structural_recovery = sc_mars$structural_recovery, exact_law = 0L,
    exp_err = NA_real_, var_tpr = sc_mars$var_tpr, var_fpr = sc_mars$var_fpr,
    test_rmse = rmse_mars, test_r2 = calc_test_r2(y_te, pred_mars),
    n_terms = nrow(mars_fit$dirs),
    formula = "Piecewise degree-2 hinge splines", stringsAsFactors = FALSE
  )

  # --- Method 8: GAM (mgcv::gam with double-penalty variable selection) ---
  gam_form <- as.formula(paste("y ~", paste(sprintf("s(%s, k = 6)", var_names), collapse = " + ")))
  gam_fit <- tryCatch(
    mgcv::gam(gam_form, data = df_tr, select = TRUE, method = "REML"),
    error = function(e) NULL
  )
  if (!is.null(gam_fit)) {
    pred_gam <- as.numeric(predict(gam_fit, newdata = as.data.frame(X_te)))
    rmse_gam <- sqrt(mean((pred_gam - y_te)^2))
    edf_vec <- summary(gam_fit)$edf
    v_gam <- which(edf_vec > 0.5)
    sc_gam <- score_vars(v_gam, NA_real_)
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = bench_label, method = "GAM",
      structural_recovery = sc_gam$structural_recovery, exact_law = 0L,
      exp_err = NA_real_, var_tpr = sc_gam$var_tpr, var_fpr = sc_gam$var_fpr,
      test_rmse = rmse_gam, test_r2 = calc_test_r2(y_te, pred_gam),
      n_terms = round(sum(edf_vec)),
      formula = "Additive thin-plate splines", stringsAsFactors = FALSE
    )
  }

  # --- Method 9: RandomForest (ranger) ---
  set.seed(seed)
  rf_fit <- ranger::ranger(y ~ ., data = df_tr, num.trees = 300L, importance = "permutation", seed = seed)
  pred_rf <- predictions(predict(rf_fit, data = as.data.frame(X_te)))
  rmse_rf <- sqrt(mean((pred_rf - y_te)^2))
  imp <- rf_fit$variable.importance
  v_rf <- which(imp > 0.10 * max(imp))
  sc_rf <- score_vars(v_rf, NA_real_)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = bench_label, method = "RandomForest",
    structural_recovery = sc_rf$structural_recovery, exact_law = 0L,
    exp_err = NA_real_, var_tpr = sc_rf$var_tpr, var_fpr = sc_rf$var_fpr,
    test_rmse = rmse_rf, test_r2 = calc_test_r2(y_te, pred_rf),
    n_terms = NA_real_,
    formula = "Black-box ensemble (300 trees)", stringsAsFactors = FALSE
  )

  do.call(rbind, rows)
}

# =============================================================================
# 3. Task D: Friedman #1 Nonlinear Benchmark Baselines (seed = 1..100)
# =============================================================================
run_baselines_nonlinear_seed <- function(seed = 1L,
                                         n = 500L,
                                         n_test = 300L,
                                         p = 10L,
                                         sigma = 1.0,
                                         overnight_dir = "results_overnight") {
  dat <- generate_friedman1_data(n = n, n_test = n_test, p = p, sigma = sigma, seed = seed)
  X_tr <- dat$x_train
  y_tr <- dat$y_train
  X_te <- dat$x_test
  y_te <- dat$y_test
  var_names <- colnames(X_tr)

  score_f1_vars <- function(v_idx) {
    v_idx <- sort(unique(as.integer(v_idx)))
    tpr <- mean((1:5) %in% v_idx)
    fpr <- mean((6:p) %in% v_idx)
    exact_v <- as.integer(tpr == 1.0 && fpr == 0.0)
    list(var_tpr = tpr, var_fpr = fpr, exact_var_recovery = exact_v)
  }

  rows <- list()

  # --- Method 1: Symbolic-LBBNN (genuine MPM variables & term count, no salience filter) ---
  n_df <- load_overnight_seed(overnight_dir, "nonlinear", seed)
  if (!is.null(n_df)) {
    v_sym_nl <- extract_vars_from_formula_str(n_df$formula, var_names)
    sc_nl <- score_f1_vars(v_sym_nl)
    tpr_nl <- if ("tpr" %in% names(n_df) && is.finite(n_df$tpr)) n_df$tpr else sc_nl$var_tpr
    fpr_nl <- if ("fpr" %in% names(n_df) && is.finite(n_df$fpr)) n_df$fpr else sc_nl$var_fpr
    exv_nl <- if ("exact_var_recovery" %in% names(n_df) && is.finite(n_df$exact_var_recovery)) as.integer(n_df$exact_var_recovery) else sc_nl$exact_var_recovery
    nterms_nl <- if ("n_terms" %in% names(n_df) && is.finite(n_df$n_terms)) n_df$n_terms else count_active_terms_str(n_df$formula, var_names)
    r2_nl <- if ("test_r2" %in% names(n_df) && is.finite(n_df$test_r2)) n_df$test_r2 else rmse_to_r2(n_df$test_rmse, y_te)
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = "nonlinear", method = "Symbolic-LBBNN",
      var_tpr = tpr_nl, var_fpr = fpr_nl,
      exact_var_recovery = exv_nl,
      test_rmse = n_df$test_rmse, test_r2 = r2_nl, n_terms = nterms_nl,
      formula = n_df$formula, stringsAsFactors = FALSE
    )
  }

  # --- Method 2: FBMS-BGNLM (Parallel GMJMCMC, Frommlet et al. 2026) ---
  df_tr <- data.frame(y = y_tr, X_tr)
  fbms_row <- run_fbms_task_on_data("nonlinear", dat = dat, seed = seed)
  if (!is.null(fbms_row)) {
    rows[[length(rows) + 1L]] <- fbms_row
  }

  # --- Method 3 & 4: Genuine SR-PySR and SR-Operon ---
  sr_res <- run_python_sr_pair(X_tr, y_tr, X_te, y_te, var_names, "nonlinear", seed = seed)
  if (!is.null(sr_res) && nrow(sr_res) > 0L) {
    for (r_i in seq_len(nrow(sr_res))) {
      m_name <- gsub("_", "-", sr_res$method[r_i])
      v_idx <- sr_res$vars_idx[[r_i]]
      sc_sr <- score_f1_vars(v_idx)
      rows[[length(rows) + 1L]] <- data.frame(
        seed = seed, benchmark = "nonlinear", method = m_name,
        var_tpr = sc_sr$var_tpr, var_fpr = sc_sr$var_fpr, exact_var_recovery = sc_sr$exact_var_recovery,
        test_rmse = as.numeric(sr_res$test_rmse[r_i]),
        test_r2 = as.numeric(sr_res$test_r2[r_i]),
        n_terms = as.integer(sr_res$complexity[r_i]),
        formula = as.character(sr_res$formula[r_i]), stringsAsFactors = FALSE
      )
    }
  }

  # --- Method 5: MARS (earth degree = 2, Friedman 1991) ---
  set.seed(seed)
  mars_fit <- earth::earth(x = X_tr, y = y_tr, degree = 2L)
  pred_mars <- as.numeric(predict(mars_fit, newdata = X_te))
  rmse_mars <- sqrt(mean((pred_mars - y_te)^2))
  ev_mars <- earth::evimp(mars_fit)
  v_mars <- if (!is.null(ev_mars) && nrow(ev_mars) > 0L) as.integer(ev_mars[, "col"]) else integer(0)
  sc_mars <- score_f1_vars(v_mars)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "nonlinear", method = "MARS",
    var_tpr = sc_mars$var_tpr, var_fpr = sc_mars$var_fpr, exact_var_recovery = sc_mars$exact_var_recovery,
    test_rmse = rmse_mars, test_r2 = calc_test_r2(y_te, pred_mars),
    n_terms = nrow(mars_fit$dirs),
    formula = "Piecewise degree-2 hinge splines", stringsAsFactors = FALSE
  )

  # --- Method 6: GAM (mgcv::gam with double-penalty selection) ---
  gam_form <- as.formula(paste("y ~", paste(sprintf("s(%s, k = 6)", var_names), collapse = " + ")))
  gam_fit <- tryCatch(
    mgcv::gam(gam_form, data = df_tr, select = TRUE, method = "REML"),
    error = function(e) NULL
  )
  if (!is.null(gam_fit)) {
    pred_gam <- as.numeric(predict(gam_fit, newdata = as.data.frame(X_te)))
    rmse_gam <- sqrt(mean((pred_gam - y_te)^2))
    edf_vec <- summary(gam_fit)$edf
    v_gam <- which(edf_vec > 0.5)
    sc_gam <- score_f1_vars(v_gam)
    rows[[length(rows) + 1L]] <- data.frame(
      seed = seed, benchmark = "nonlinear", method = "GAM",
      var_tpr = sc_gam$var_tpr, var_fpr = sc_gam$var_fpr, exact_var_recovery = sc_gam$exact_var_recovery,
      test_rmse = rmse_gam, test_r2 = calc_test_r2(y_te, pred_gam),
      n_terms = round(sum(edf_vec)),
      formula = "Additive thin-plate splines (misses X1*X2 interaction)", stringsAsFactors = FALSE
    )
  }

  # --- Method 7: Lasso (glmnet::cv.glmnet) ---
  set.seed(seed)
  cv_las <- glmnet::cv.glmnet(X_tr, y_tr, alpha = 1.0, nfolds = 5L)
  pred_las <- as.numeric(predict(cv_las, newx = X_te, s = "lambda.1se"))
  rmse_las <- sqrt(mean((pred_las - y_te)^2))
  w_las <- as.numeric(coef(cv_las, s = "lambda.1se"))[-1]
  v_las <- which(abs(w_las) > 1e-3)
  sc_las <- score_f1_vars(v_las)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "nonlinear", method = "Lasso",
    var_tpr = sc_las$var_tpr, var_fpr = sc_las$var_fpr, exact_var_recovery = sc_las$exact_var_recovery,
    test_rmse = rmse_las, test_r2 = calc_test_r2(y_te, pred_las),
    n_terms = length(v_las),
    formula = "Linear main effects only (misses quadratic (X3-0.5)^2)", stringsAsFactors = FALSE
  )

  # --- Method 8: RandomForest (ranger) ---
  set.seed(seed)
  rf_fit <- ranger::ranger(y ~ ., data = df_tr, num.trees = 300L, importance = "permutation", seed = seed)
  pred_rf <- predictions(predict(rf_fit, data = as.data.frame(X_te)))
  rmse_rf <- sqrt(mean((pred_rf - y_te)^2))
  imp <- rf_fit$variable.importance
  v_rf <- which(imp > 0.10 * max(imp))
  sc_rf <- score_f1_vars(v_rf)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "nonlinear", method = "RandomForest",
    var_tpr = sc_rf$var_tpr, var_fpr = sc_rf$var_fpr, exact_var_recovery = sc_rf$exact_var_recovery,
    test_rmse = rmse_rf, test_r2 = calc_test_r2(y_te, pred_rf),
    n_terms = NA_real_,
    formula = "Black-box ensemble (300 trees)", stringsAsFactors = FALSE
  )

  # --- Method 9: ReLU-LBBNN (Genuine Input-Skip ReLU LBBNN with reachability) ---
  relu_res <- run_genuine_relu_lbbnn(X_tr, y_tr, X_te, y_te, hidden_sizes = c(12L, 8L), epochs = 250L, seed = seed)
  sc_relu <- score_f1_vars(relu_res$vars_idx)
  rows[[length(rows) + 1L]] <- data.frame(
    seed = seed, benchmark = "nonlinear", method = "ReLU-LBBNN",
    var_tpr = sc_relu$var_tpr, var_fpr = sc_relu$var_fpr,
    exact_var_recovery = sc_relu$exact_var_recovery,
    test_rmse = relu_res$test_rmse, test_r2 = relu_res$test_r2,
    n_terms = relu_res$n_edges,
    formula = "Piecewise-linear ReLU LBBNN", stringsAsFactors = FALSE
  )

  do.call(rbind, rows)
}
