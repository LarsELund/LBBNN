# =============================================================================
# tests_current/uci_benchmark_helpers.R
# Dataset loaders, disk cache (results_uci/data_cache/), deterministic 10-fold
# CV partitioning (seed = 20260406L), and zero-leakage positive affine scaling
# for the 8 standard UCI benchmarks (4 regression + 4 binary classification).
# =============================================================================

UCI_PYTHON_BIN <- getOption(
  "lbbnn.python_bin",
  "/Users/aliaksandrhome/Rprojects/BGNLM-for-SINDy/.venv/bin/python"
)

UCI_CACHE_DIR <- "results_uci/data_cache"
UCI_FOLD_SEED <- 20260406L
UCI_N_FOLDS <- 10L

UCI_REGRESSION_DATASETS <- c("abalone", "concrete", "airfoil", "energy")
UCI_CLASSIFICATION_DATASETS <- c("breast_cancer", "raisin", "gallstone", "pima_diabetes")
UCI_ALL_DATASETS <- c(UCI_REGRESSION_DATASETS, UCI_CLASSIFICATION_DATASETS)

UCI_DISPLAY_NAMES <- c(
  abalone = "Abalone",
  concrete = "Concrete",
  airfoil = "Airfoil",
  energy = "Energy (Heating)",
  breast_cancer = "Breast Cancer",
  raisin = "Raisin",
  gallstone = "Gallstone",
  pima_diabetes = "Pima Diabetes"
)

get_uci_task_type <- function(dataset) {
  if (dataset %in% UCI_REGRESSION_DATASETS) return("regression")
  if (dataset %in% UCI_CLASSIFICATION_DATASETS) return("binary classification")
  stop(sprintf("Unknown UCI dataset: %s", dataset))
}

make_cv_folds <- function(y, task_type, n_folds = UCI_N_FOLDS, seed = UCI_FOLD_SEED) {
  set.seed(as.integer(seed))
  n <- length(y)
  fold_id <- integer(n)
  if (identical(task_type, "binary classification")) {
    y_int <- as.integer(y)
    for (cls in sort(unique(y_int))) {
      idx <- which(y_int == cls)
      perm <- sample(idx, length(idx))
      fold_id[perm] <- rep(seq_len(n_folds), length.out = length(perm))
    }
  } else {
    perm <- sample.int(n)
    fold_id[perm] <- rep(seq_len(n_folds), length.out = n)
  }
  fold_id
}

fetch_python_dataset_json <- function(mode = c("breast_cancer", "pima_diabetes", "concrete")) {
  mode <- match.arg(mode)
  if (!file.exists(UCI_PYTHON_BIN)) {
    stop(sprintf("Python binary not found: %s", UCI_PYTHON_BIN))
  }
  tmp_json <- tempfile(fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)
  py_code <- switch(mode,
    breast_cancer = sprintf(
      "import json, numpy as np; from sklearn.datasets import load_breast_cancer; d = load_breast_cancer(); json.dump({'X': d.data.tolist(), 'y': d.target.astype(int).tolist(), 'feature_names': list(d.feature_names)}, open(%s, 'w'))",
      shQuote(tmp_json)
    ),
    pima_diabetes = sprintf(
      "import json, numpy as np; from sklearn.datasets import fetch_openml; d = fetch_openml(data_id=37, as_frame=True, parser='auto'); X = d.data.apply(lambda c: c.astype(float)); y = (d.target.astype(str).str.lower().isin(['tested_positive', '1', 'true'])).astype(int); json.dump({'X': X.values.tolist(), 'y': y.values.tolist(), 'feature_names': list(X.columns)}, open(%s, 'w'))",
      shQuote(tmp_json)
    ),
    concrete = sprintf(
      "import json, numpy as np; from sklearn.datasets import fetch_openml; d = fetch_openml(data_id=4353, as_frame=True, parser='auto'); X = d.data.apply(lambda c: c.astype(float)); y = d.target.astype(float); json.dump({'X': X.values.tolist(), 'y': y.values.tolist(), 'feature_names': list(X.columns)}, open(%s, 'w'))",
      shQuote(tmp_json)
    )
  )
  st <- system2(UCI_PYTHON_BIN, args = c("-c", shQuote(py_code)))
  if (st != 0L || !file.exists(tmp_json)) {
    stop(sprintf("Python dataset fetch failed for '%s' (status %d)", mode, st))
  }
  parsed <- jsonlite::fromJSON(tmp_json, simplifyMatrix = TRUE)
  X <- as.matrix(parsed$X)
  storage.mode(X) <- "double"
  y <- as.numeric(parsed$y)
  orig_names <- as.character(parsed$feature_names)
  list(X = X, y = y, orig_names = orig_names)
}

download_uci_zip_file <- function(url, pattern) {
  tmp_zip <- tempfile(fileext = ".zip")
  tmp_dir <- tempfile("uci_unzip_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  utils::download.file(url, destfile = tmp_zip, mode = "wb", quiet = TRUE)
  files <- utils::unzip(tmp_zip, exdir = tmp_dir)
  hits <- files[grepl(pattern, basename(files), ignore.case = TRUE)]
  if (length(hits) == 0L) {
    stop(sprintf("Pattern '%s' not found inside %s", pattern, url))
  }
  list(path = hits[1L], tmp_zip = tmp_zip, tmp_dir = tmp_dir)
}

load_raw_uci_dataset <- function(dataset) {
  load_bundled_rda <- function(rda_file, obj_name, target_col, task_type, is_bin_override = NULL) {
    rda_path <- file.path("data", rda_file)
    if (!file.exists(rda_path)) return(NULL)
    env <- new.env(parent = emptyenv())
    load(rda_path, envir = env)
    if (!exists(obj_name, envir = env, inherits = FALSE)) return(NULL)
    df <- as.data.frame(get(obj_name, envir = env, inherits = FALSE), stringsAsFactors = FALSE)
    df <- df[stats::complete.cases(df), , drop = FALSE]
    y_col <- if (target_col %in% names(df)) target_col else names(df)[ncol(df)]
    x_cols <- setdiff(names(df), y_col)
    X <- as.matrix(df[, x_cols, drop = FALSE])
    storage.mode(X) <- "double"
    y_raw <- df[[y_col]]
    y <- if (identical(task_type, "binary classification")) {
      if (is.numeric(y_raw) || is.integer(y_raw)) as.numeric(y_raw > 0) else as.numeric(as.factor(y_raw)) - 1.0
    } else {
      as.numeric(y_raw)
    }
    is_bin <- if (!is.null(is_bin_override)) {
      as.logical(is_bin_override)
    } else {
      apply(X, 2L, function(col) {
        u <- sort(unique(col[is.finite(col)]))
        length(u) == 2L && all(u %in% c(0, 1))
      })
    }
    list(dataset = dataset, task_type = task_type, X = X, y = y, orig_names = x_cols, is_binary = as.logical(is_bin))
  }

  if (identical(dataset, "abalone")) {
    bundled <- load_bundled_rda("abalone_dataset.rda", "abalone_dataset", "Rings", "regression",
                                is_bin_override = c(TRUE, TRUE, rep(FALSE, 7L)))
    if (!is.null(bundled)) return(bundled)
    env <- new.env(parent = emptyenv())
    utils::data("abalone", package = "FBMS", envir = env)
    df <- as.data.frame(env$abalone, stringsAsFactors = FALSE)
    y <- as.numeric(df$Rings)
    sex <- as.character(df$Sex)
    X <- cbind(
      Sex_I = as.numeric(sex == "I"),
      Sex_M = as.numeric(sex == "M"),
      Length = as.numeric(df$Length),
      Diameter = as.numeric(df$Diameter),
      Height = as.numeric(df$Height),
      Weight_W = as.numeric(df$Weight_W),
      Weight_S = as.numeric(df$Weight_S),
      Weight_V = as.numeric(df$Weight_V),
      Weight_Sh = as.numeric(df$Weight_Sh)
    )
    orig_names <- colnames(X)
    return(list(dataset = dataset, task_type = "regression", X = X, y = y, orig_names = orig_names, is_binary = c(TRUE, TRUE, rep(FALSE, 7L))))
  }

  if (identical(dataset, "concrete")) {
    bundled <- load_bundled_rda("concrete_dataset.rda", "concrete_dataset", "strength", "regression",
                                is_bin_override = rep(FALSE, 8L))
    if (!is.null(bundled)) return(bundled)
    res <- tryCatch({
      dl <- download_uci_zip_file(
        "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
        "\\.xls"
      )
      on.exit({ unlink(dl$tmp_zip); unlink(dl$tmp_dir, recursive = TRUE) }, add = TRUE)
      df <- as.data.frame(readxl::read_excel(dl$path), stringsAsFactors = FALSE)
      df <- df[stats::complete.cases(df), , drop = FALSE]
      X <- as.matrix(df[, 1:8, drop = FALSE])
      storage.mode(X) <- "double"
      y <- as.numeric(df[[9]])
      list(X = X, y = y)
    }, error = function(e) {
      message(sprintf("Concrete UCI zip failed (%s); falling back to OpenML 4353", e$message))
      py <- fetch_python_dataset_json("concrete")
      list(X = py$X, y = py$y)
    })
    orig_names <- c("cement", "slag", "fly_ash", "water", "superplast", "coarse_agg", "fine_agg", "age")
    return(list(dataset = dataset, task_type = "regression", X = res$X, y = res$y, orig_names = orig_names, is_binary = rep(FALSE, ncol(res$X))))
  }

  if (identical(dataset, "airfoil")) {
    bundled <- load_bundled_rda("airfoil_dataset.rda", "airfoil_dataset", "sound_pressure_db", "regression",
                                is_bin_override = rep(FALSE, 5L))
    if (!is.null(bundled)) return(bundled)
    dl <- download_uci_zip_file(
      "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip",
      "airfoil_self_noise\\.dat$"
    )
    on.exit({ unlink(dl$tmp_zip); unlink(dl$tmp_dir, recursive = TRUE) }, add = TRUE)
    df <- utils::read.table(dl$path, header = FALSE, sep = "")
    df <- df[stats::complete.cases(df), , drop = FALSE]
    X <- as.matrix(df[, 1:5, drop = FALSE])
    storage.mode(X) <- "double"
    y <- as.numeric(df[[6]])
    orig_names <- c("freq_hz", "angle_deg", "chord_m", "vel_ms", "displacement_m")
    return(list(dataset = dataset, task_type = "regression", X = X, y = y, orig_names = orig_names, is_binary = rep(FALSE, 5L)))
  }

  if (identical(dataset, "energy")) {
    bundled <- load_bundled_rda("energy_dataset.rda", "energy_dataset", "heating_load", "regression",
                                is_bin_override = rep(FALSE, 8L))
    if (!is.null(bundled)) return(bundled)
    dl <- download_uci_zip_file(
      "https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip",
      "ENB2012_data\\.xlsx$"
    )
    on.exit({ unlink(dl$tmp_zip); unlink(dl$tmp_dir, recursive = TRUE) }, add = TRUE)
    df <- as.data.frame(readxl::read_excel(dl$path), stringsAsFactors = FALSE)
    df <- df[, 1:10, drop = FALSE]
    df <- df[stats::complete.cases(df), , drop = FALSE]
    X <- as.matrix(df[, 1:8, drop = FALSE])
    storage.mode(X) <- "double"
    y <- as.numeric(df[[9]]) # Y1 Heating Load
    orig_names <- c("rel_compact", "surf_area", "wall_area", "roof_area", "height", "orient", "glaz_area", "glaz_dist")
    return(list(dataset = dataset, task_type = "regression", X = X, y = y, orig_names = orig_names, is_binary = rep(FALSE, 8L)))
  }

  if (identical(dataset, "breast_cancer")) {
    bundled <- load_bundled_rda("breast_cancer_dataset.rda", "breast_cancer_dataset", "diagnosis", "binary classification",
                                is_bin_override = rep(FALSE, 30L))
    if (!is.null(bundled)) return(bundled)
    py <- fetch_python_dataset_json("breast_cancer")
    return(list(
      dataset = dataset, task_type = "binary classification",
      X = py$X, y = as.numeric(py$y), orig_names = py$orig_names,
      is_binary = rep(FALSE, ncol(py$X))
    ))
  }

  if (identical(dataset, "raisin")) {
    bundled <- load_bundled_rda("Raisin_Dataset.rda", "raisin_dataset", "Class", "binary classification",
                                is_bin_override = rep(FALSE, 7L))
    if (!is.null(bundled)) return(bundled)
  }

  if (identical(dataset, "gallstone")) {
    bundled <- load_bundled_rda("Gallstone_Dataset.rda", "gallstone_dataset", "outcome", "binary classification")
    if (!is.null(bundled)) return(bundled)
  }

  if (identical(dataset, "pima_diabetes")) {
    bundled <- load_bundled_rda("pima_diabetes_dataset.rda", "pima_diabetes_dataset", "diabetes", "binary classification",
                                is_bin_override = rep(FALSE, 8L))
    if (!is.null(bundled)) return(bundled)
    py <- fetch_python_dataset_json("pima_diabetes")
    return(list(
      dataset = dataset, task_type = "binary classification",
      X = py$X, y = as.numeric(py$y), orig_names = py$orig_names,
      is_binary = rep(FALSE, ncol(py$X))
    ))
  }

  stop(sprintf("Unsupported dataset: %s", dataset))
}

cache_all_uci_datasets <- function(datasets = UCI_ALL_DATASETS,
                                   cache_dir = UCI_CACHE_DIR,
                                   force = FALSE,
                                   n_folds = UCI_N_FOLDS,
                                   seed = UCI_FOLD_SEED) {
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  summary_rows <- list()
  for (ds in datasets) {
    rds_path <- file.path(cache_dir, paste0(ds, ".rds"))
    if (file.exists(rds_path) && !isTRUE(force)) {
      obj <- readRDS(rds_path)
    } else {
      raw <- load_raw_uci_dataset(ds)
      stopifnot(nrow(raw$X) == length(raw$y), all(is.finite(raw$X)), all(is.finite(raw$y)))
      p <- ncol(raw$X)
      colnames(raw$X) <- paste0("x", seq_len(p))
      fold_id <- make_cv_folds(raw$y, raw$task_type, n_folds = n_folds, seed = seed)
      obj <- list(
        dataset = ds,
        display_name = unname(UCI_DISPLAY_NAMES[ds]),
        task_type = raw$task_type,
        X = raw$X,
        y = as.numeric(raw$y),
        n = nrow(raw$X),
        p = p,
        var_names = paste0("x", seq_len(p)),
        orig_names = raw$orig_names,
        is_binary = as.logical(raw$is_binary),
        fold_id = as.integer(fold_id),
        n_folds = as.integer(n_folds),
        fold_seed = as.integer(seed)
      )
      saveRDS(obj, rds_path)
    }
    pos_rate <- if (obj$task_type == "binary classification") mean(obj$y) else NA_real_
    y_sd <- if (obj$task_type == "regression") stats::sd(obj$y) else NA_real_
    summary_rows[[ds]] <- data.frame(
      dataset = obj$dataset,
      display_name = obj$display_name,
      task_type = obj$task_type,
      n = obj$n,
      p = obj$p,
      n_folds = obj$n_folds,
      n_binary_cols = sum(obj$is_binary),
      pos_rate = pos_rate,
      y_mean = mean(obj$y),
      y_sd = y_sd,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, summary_rows)
}

load_uci_dataset <- function(dataset, cache_dir = UCI_CACHE_DIR) {
  rds_path <- file.path(cache_dir, paste0(dataset, ".rds"))
  if (!file.exists(rds_path)) {
    cache_all_uci_datasets(datasets = dataset, cache_dir = cache_dir, force = FALSE)
  }
  readRDS(rds_path)
}

#' Zero-leakage fold-isolated positive affine feature scaling & regression y standardization
prepare_uci_fold_data <- function(ds_obj, fold_k) {
  fold_k <- as.integer(fold_k)
  tr_idx <- which(ds_obj$fold_id != fold_k)
  te_idx <- which(ds_obj$fold_id == fold_k)

  X_tr_raw <- ds_obj$X[tr_idx, , drop = FALSE]
  X_te_raw <- ds_obj$X[te_idx, , drop = FALSE]
  y_tr_raw <- ds_obj$y[tr_idx]
  y_te_raw <- ds_obj$y[te_idx]
  p <- ncol(X_tr_raw)

  X_tr <- matrix(0.0, nrow = nrow(X_tr_raw), ncol = p)
  X_te <- matrix(0.0, nrow = nrow(X_te_raw), ncol = p)
  shift_vec <- numeric(p)
  scale_vec <- numeric(p)
  is_bin_tr <- logical(p)

  for (j in seq_len(p)) {
    xj_tr <- X_tr_raw[, j]
    xj_te <- X_te_raw[, j]
    u_tr <- sort(unique(xj_tr))
    if (length(u_tr) == 2L && all(u_tr %in% c(0, 1))) {
      is_bin_tr[j] <- TRUE
      shift_vec[j] <- 0.0
      scale_vec[j] <- 1.0
      X_tr[, j] <- xj_tr + 0.1
      X_te[, j] <- pmax(0.01, xj_te + 0.1)
    } else {
      m_j <- min(xj_tr)
      s_j <- stats::sd(xj_tr)
      if (!is.finite(s_j) || s_j < 1e-8) s_j <- 1.0
      shift_vec[j] <- m_j
      scale_vec[j] <- s_j
      X_tr[, j] <- (xj_tr - m_j) / s_j + 0.1
      X_te[, j] <- pmax(0.01, (xj_te - m_j) / s_j + 0.1)
    }
  }
  colnames(X_tr) <- ds_obj$var_names
  colnames(X_te) <- ds_obj$var_names

  if (identical(ds_obj$task_type, "regression")) {
    y_mu <- mean(y_tr_raw)
    y_sd <- stats::sd(y_tr_raw)
    if (!is.finite(y_sd) || y_sd < 1e-8) y_sd <- 1.0
    y_tr <- (y_tr_raw - y_mu) / y_sd
    y_te_std <- (y_te_raw - y_mu) / y_sd
  } else {
    y_mu <- 0.0
    y_sd <- 1.0
    y_tr <- as.numeric(y_tr_raw)
    y_te_std <- as.numeric(y_te_raw)
  }

  list(
    dataset = ds_obj$dataset,
    display_name = ds_obj$display_name,
    task_type = ds_obj$task_type,
    fold = fold_k,
    n_train = nrow(X_tr),
    n_test = nrow(X_te),
    p = p,
    var_names = ds_obj$var_names,
    orig_names = ds_obj$orig_names,
    is_binary = is_bin_tr,
    X_tr = X_tr,
    X_te = X_te,
    y_tr = y_tr,
    y_tr_raw = y_tr_raw,
    y_te_std = y_te_std,
    y_te_raw = y_te_raw,
    y_mu = y_mu,
    y_sd = y_sd,
    shift_vec = shift_vec,
    scale_vec = scale_vec
  )
}

compute_ece_10bin <- function(y_true, p_pred, n_bins = 10L) {
  y_true <- as.numeric(y_true)
  p_pred <- pmin(pmax(as.numeric(p_pred), 1e-6), 1.0 - 1e-6)
  brks <- seq(0.0, 1.0, length.out = n_bins + 1L)
  bins <- cut(p_pred, breaks = brks, include.lowest = TRUE, labels = FALSE)
  n <- length(y_true)
  ece <- 0.0
  for (b in seq_len(n_bins)) {
    idx <- which(bins == b)
    if (length(idx) == 0L) next
    ece <- ece + (length(idx) / n) * abs(mean(y_true[idx]) - mean(p_pred[idx]))
  }
  ece
}

calc_regression_metrics <- function(y_true_raw, y_pred_raw, y_sd_tr = NA_real_,
                                    pi_lo_raw = NULL, pi_hi_raw = NULL,
                                    test_nll = NA_real_) {
  y_true_raw <- as.numeric(y_true_raw)
  y_pred_raw <- as.numeric(y_pred_raw)
  ok <- is.finite(y_pred_raw)
  if (!all(ok)) {
    y_pred_raw[!ok] <- mean(y_true_raw)
  }
  rmse <- sqrt(mean((y_true_raw - y_pred_raw)^2))
  mae <- mean(abs(y_true_raw - y_pred_raw))
  sst <- sum((y_true_raw - mean(y_true_raw))^2)
  r2 <- if (is.finite(sst) && sst > 0.0) 1.0 - sum((y_true_raw - y_pred_raw)^2) / sst else NA_real_
  rel_rmse <- if (is.finite(y_sd_tr) && y_sd_tr > 0.0) rmse / y_sd_tr else NA_real_
  pi95_cov <- NA_real_
  pi95_width <- NA_real_
  if (!is.null(pi_lo_raw) && !is.null(pi_hi_raw) && all(is.finite(pi_lo_raw)) && all(is.finite(pi_hi_raw))) {
    pi95_cov <- mean(y_true_raw >= pi_lo_raw & y_true_raw <= pi_hi_raw)
    pi95_width <- mean(pi_hi_raw - pi_lo_raw)
  }
  list(
    test_rmse = rmse,
    test_rel_rmse = rel_rmse,
    test_mae = mae,
    test_r2 = r2,
    pi95_cov = pi95_cov,
    pi95_width = pi95_width,
    test_nll = test_nll
  )
}

calc_classification_metrics <- function(y_true, p_pred) {
  y_true <- as.integer(y_true)
  p_pred <- as.numeric(p_pred)
  p_pred[!is.finite(p_pred)] <- 0.5
  p_pred <- pmin(pmax(p_pred, 1e-6), 1.0 - 1e-6)
  logloss <- -mean(y_true * log(p_pred) + (1.0 - y_true) * log(1.0 - p_pred))
  brier <- mean((p_pred - y_true)^2)
  acc <- mean((p_pred >= 0.5) == (y_true == 1L))
  auroc <- tryCatch(
    as.numeric(pROC::auc(pROC::roc(y_true, p_pred, quiet = TRUE, levels = c(0L, 1L), direction = "<"))),
    error = function(e) NA_real_
  )
  ece <- compute_ece_10bin(y_true, p_pred, n_bins = 10L)
  list(
    test_acc = acc,
    test_auroc = auroc,
    test_brier = brier,
    test_logloss = logloss,
    test_nll = logloss,
    ece_10bin = ece
  )
}

#' Map generic column tokens x1..xp back to original human-readable UCI names
map_formula_var_names <- function(formula_str, var_names, orig_names) {
  if (is.na(formula_str) || !nzchar(formula_str)) return(formula_str)
  out <- as.character(formula_str)
  for (i in rev(seq_along(var_names))) {
    pat <- paste0("\\b", var_names[i], "\\b")
    out <- gsub(pat, orig_names[i], out)
  }
  out
}
