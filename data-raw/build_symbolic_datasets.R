# =============================================================================
# data-raw/build_symbolic_datasets.R
# Build and save bundled LBBNN package datasets (compress = "xz") in data/:
#   - 3 canonical seed-1 primary synthetic benchmarks:
#       kepler_synthetic, friedman1_synthetic, sindy3d_synthetic
#   - 6 remaining UCI benchmark datasets from results_uci/data_cache/:
#       abalone_dataset, concrete_dataset, airfoil_dataset,
#       energy_dataset, breast_cancer_dataset, pima_diabetes_dataset
# (Alongside existing exoplanet, raisin_dataset, and gallstone_dataset.)
# =============================================================================

source("tests_current/bench_kepler.R")
source("tests_current/bench_nonlinear.R")
source("tests_current/option_a_final_helpers.R")

dir.create("data", recursive = TRUE, showWarnings = FALSE)

save_xz <- function(obj, obj_name, file_name) {
  env <- new.env(parent = emptyenv())
  assign(obj_name, obj, envir = env)
  save(list = obj_name, file = file.path("data", file_name), envir = env, compress = "xz")
  cat(sprintf("Saved data/%s (%s: %d x %d)\n", file_name, obj_name, nrow(obj), ncol(obj)))
}

# 1. Synthetic Kepler's Third Law (canonical seed = 1L)
dk <- generate_kepler_data(n = 400L, n_test = 200L, p = 10L, sigma = 0.005, seed = 1L)
x_k <- rbind(dk$x_train, dk$x_test)
colnames(x_k) <- c("M_star", "T_period", paste0("x", 3:10))
a_clean_k <- (x_k[, 1]^(1 / 3)) * (x_k[, 2]^(2 / 3))
kepler_synthetic <- data.frame(
  x_k,
  a = c(as.numeric(dk$y_train), as.numeric(dk$y_test)),
  a_clean = as.numeric(a_clean_k),
  split = c(rep("train", nrow(dk$x_train)), rep("test", nrow(dk$x_test))),
  stringsAsFactors = FALSE
)
save_xz(kepler_synthetic, "kepler_synthetic", "kepler_synthetic.rda")

# 2. Friedman #1 Nonlinear Regression (canonical seed = 1L)
df <- generate_friedman1_data(n = 500L, n_test = 300L, p = 10L, sigma = 1.0, seed = 1L)
x_f <- rbind(df$x_train, df$x_test)
colnames(x_f) <- paste0("x", 1:10)
y_clean_f <- 10 * sin(pi * x_f[, 1] * x_f[, 2]) + 20 * (x_f[, 3] - 0.5)^2 + 10 * x_f[, 4] + 5 * x_f[, 5]
friedman1_synthetic <- data.frame(
  x_f,
  y = c(as.numeric(df$y_train), as.numeric(df$y_test)),
  y_clean = as.numeric(y_clean_f),
  split = c(rep("train", nrow(df$x_train)), rep("test", nrow(df$x_test))),
  stringsAsFactors = FALSE
)
save_xz(friedman1_synthetic, "friedman1_synthetic", "friedman1_synthetic.rda")

# 3. Multivariate 3D Rossler-Lorenz SINDy (canonical seed = 1L)
ds <- generate_sindy3d_data(n = 500L, n_test = 250L, p = 6L, sigma = 0.05, seed = 1L)
x_s <- rbind(ds$x_train, ds$x_test)
colnames(x_s) <- paste0("x", 1:6)
y_s <- rbind(ds$y_train, ds$y_test)
yc_s <- rbind(ds$y_clean_train, ds$y_clean_test)
sindy3d_synthetic <- data.frame(
  x_s,
  dx1 = as.numeric(y_s[, 1]),
  dx2 = as.numeric(y_s[, 2]),
  dx3 = as.numeric(y_s[, 3]),
  dx1_clean = as.numeric(yc_s[, 1]),
  dx2_clean = as.numeric(yc_s[, 2]),
  dx3_clean = as.numeric(yc_s[, 3]),
  split = c(rep("train", nrow(ds$x_train)), rep("test", nrow(ds$x_test))),
  stringsAsFactors = FALSE
)
save_xz(sindy3d_synthetic, "sindy3d_synthetic", "sindy3d_synthetic.rda")

# 4-9. Six remaining UCI benchmark datasets from verified offline cache
uci_specs <- list(
  list(cache = "abalone", obj = "abalone_dataset", file = "abalone_dataset.rda", target = "Rings", binary = FALSE),
  list(cache = "concrete", obj = "concrete_dataset", file = "concrete_dataset.rda", target = "strength", binary = FALSE),
  list(cache = "airfoil", obj = "airfoil_dataset", file = "airfoil_dataset.rda", target = "sound_pressure_db", binary = FALSE),
  list(cache = "energy", obj = "energy_dataset", file = "energy_dataset.rda", target = "heating_load", binary = FALSE),
  list(cache = "breast_cancer", obj = "breast_cancer_dataset", file = "breast_cancer_dataset.rda", target = "diagnosis", binary = TRUE),
  list(cache = "pima_diabetes", obj = "pima_diabetes_dataset", file = "pima_diabetes_dataset.rda", target = "diabetes", binary = TRUE)
)

for (sp in uci_specs) {
  rds_path <- file.path("results_uci", "data_cache", paste0(sp$cache, ".rds"))
  stopifnot(file.exists(rds_path))
  cached <- readRDS(rds_path)
  X <- as.matrix(cached$X)
  storage.mode(X) <- "double"
  clean_names <- gsub("[^A-Za-z0-9_]+", "_", cached$orig_names)
  colnames(X) <- clean_names
  y_vec <- if (isTRUE(sp$binary)) as.integer(cached$y) else as.numeric(cached$y)
  out_df <- as.data.frame(X, stringsAsFactors = FALSE)
  out_df[[sp$target]] <- y_vec
  save_xz(out_df, sp$obj, sp$file)
}
cat("All 9 datasets built successfully.\n")
