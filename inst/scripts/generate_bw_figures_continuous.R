#!/usr/bin/env Rscript
# ==============================================================================
# inst/scripts/generate_bw_figures_continuous.R
# Strictly 100% Monochrome Black-and-White Publication Figures for the Pure-LRT
# Continuous Symbolic-LBBNN Manuscript (paper/figures_continuous/).
# Driven entirely by results_option_a_final_100seeds/ (git_sha=22436a6).
# ==============================================================================

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")

out_dir <- "paper/figures_continuous"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

COL_BLACK  <- "#000000"
COL_CHAR   <- "#222222"
COL_DARK   <- "#333333"
COL_MID    <- "#555555"
COL_SLATE  <- "#737373"
COL_GRAY   <- "#999999"
COL_LIGHT  <- "#CCCCCC"
COL_FILL   <- "#D9D9D9"
COL_PALE   <- "#E8E8E8"
COL_WHITE  <- "#FFFFFF"

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1L) args[1L] else "results_fullcov_vi_final_100seeds"
stage2b_dir <- if (length(args) >= 2L) args[2L] else ""

ptd      <- readRDS(file.path(data_dir, "paper_table_data.rds"))
opt_list <- ptd$opt_list
task_dfs <- ptd$task_dfs
glmm_pt  <- ptd$per_task_glmm
joint_fe <- ptd$joint_fe
uq_df    <- ptd$uq_df
if (nzchar(stage2b_dir) && file.exists(file.path(stage2b_dir, "stage2b_all_backends_2000runs.csv"))) {
  s2b_all <- utils::read.csv(file.path(stage2b_dir, "stage2b_all_backends_2000runs.csv"), stringsAsFactors = FALSE)
  s2b_fc <- s2b_all[s2b_all$backend == "fullcov_vi", , drop = FALSE]
  for (i in seq_len(nrow(uq_df))) {
    bm <- uq_df$benchmark[i]
    sub <- s2b_fc[s2b_fc$benchmark == bm, , drop = FALSE]
    if (nrow(sub) > 0L) {
      set.seed(42)
      b_cov <- replicate(2000L, mean(sample(sub$pi95_cov, replace = TRUE)))
      qs <- stats::quantile(b_cov, c(0.025, 0.975), names = FALSE)
      uq_df$pi95_cov[i] <- mean(sub$pi95_cov)
      uq_df$pi95_cov_lo[i] <- qs[1L]
      uq_df$pi95_cov_hi[i] <- qs[2L]
      uq_df$ci95_mean_cov[i] <- if (all(is.na(sub$ci95_mean_cov))) NA_real_ else mean(sub$ci95_mean_cov, na.rm = TRUE)
      uq_df$beta_ci95_cov[i] <- if (all(is.na(sub$beta_ci95_cov))) NA_real_ else mean(sub$beta_ci95_cov, na.rm = TRUE)
    }
  }
}
abl_sum  <- ptd$abl_df
abl_raw  <- utils::read.csv(file.path(data_dir, "ablation_c0_10seeds.csv"), stringsAsFactors = FALSE)
raw_real_b <- utils::read.csv("results_baselines/kepler_real/raw_kepler_real_baselines.csv", stringsAsFactors = FALSE)
df_real_v12 <- utils::read.csv("results_baselines/kepler_real/summary_kepler_real_genuine.csv", stringsAsFactors = FALSE)
load("data/exoplanet.rda")

wilson_ci <- function(k, n, z = 1.959963984540054) {
  p <- k / n
  denom <- 1.0 + z^2 / n
  center <- (p + z^2 / (2.0 * n)) / denom
  half <- (z * sqrt((p * (1.0 - p) + z^2 / (4.0 * n)) / n)) / denom
  cbind(lo = pmax(0.0, center - half), hi = pmin(1.0, center + half))
}

save_dual <- function(filename_base, width, height, plot_fn) {
  pdf_path <- file.path(out_dir, paste0(filename_base, ".pdf"))
  png_path <- file.path(out_dir, paste0(filename_base, ".png"))
  cairo_pdf(pdf_path, width = width, height = height, family = "sans")
  plot_fn()
  dev.off()
  png(png_path, width = width * 300, height = height * 300, res = 300, type = "cairo", family = "sans")
  plot_fn()
  dev.off()
  cat(sprintf("Generated %s (.pdf & .png)\n", filename_base))
}

draw_grid_h <- function(ys) abline(h = ys, col = COL_PALE, lty = 1, lwd = 0.7)
draw_grid_v <- function(xs) abline(v = xs, col = COL_PALE, lty = 1, lwd = 0.7)

draw_whiskers <- function(x, lo, hi, lwd = 1.7, length = 0.038, col = COL_BLACK, halo = FALSE) {
  valid <- is.finite(x) & is.finite(lo) & is.finite(hi)
  if (!any(valid)) return(invisible(NULL))
  xv <- x[valid]; lov <- lo[valid]; hiv <- hi[valid]
  diff_ok <- (hiv - lov) > 1e-12
  if (any(diff_ok)) {
    if (halo) {
      arrows(xv[diff_ok], lov[diff_ok], xv[diff_ok], hiv[diff_ok],
             angle = 90, code = 3, length = length, lwd = 3.2, col = COL_WHITE)
    }
    arrows(xv[diff_ok], lov[diff_ok], xv[diff_ok], hiv[diff_ok],
           angle = 90, code = 3, length = length, lwd = lwd, col = col)
  }
}

draw_padded_text <- function(x, y, labels, cex = 0.85, font = 1, col = COL_BLACK,
                             pad_x = 0.02, pad_y = 0.02, border = NA, ...) {
  sw <- max(strwidth(labels, cex = cex, font = font))
  sh <- max(strheight(labels, cex = cex, font = font))
  rect(x - 0.5 * sw - pad_x, y - 0.5 * sh - pad_y,
       x + 0.5 * sw + pad_x, y + 0.5 * sh + pad_y,
       col = COL_WHITE, border = border)
  text(x, y, labels = labels, cex = cex, font = font, col = col, ...)
}

sig_stars_from_p <- function(p) {
  if (is.na(p)) return("")
  if (p < 0.001) return("***")
  if (p < 0.01) return("**")
  if (p < 0.05) return("*")
  "ns"
}

get_stars_glmm <- function(gl_df, methods) {
  vapply(methods, function(m) {
    if (m == "Symbolic-LBBNN") return("")
    r <- gl_df[gl_df$method == m, , drop = FALSE]
    if (nrow(r) != 1L) return("")
    sig_stars_from_p(r$p_value[1])
  }, character(1))
}

extract_task_bin_ci <- function(db, methods, col_names) {
  est <- matrix(NA_real_, nrow = length(col_names), ncol = length(methods))
  lo <- est; hi <- est
  for (i in seq_along(col_names)) {
    cn <- col_names[i]
    for (j in seq_along(methods)) {
      sub <- db[db$method == methods[j], , drop = FALSE]
      n <- nrow(sub)
      if (cn == "var_spec") {
        k <- as.integer(round(mean(1.0 - sub$var_fpr) * n))
        ci <- wilson_ci(k, n)
        est[i, j] <- mean(1.0 - sub$var_fpr)
      } else if (cn == "var_tpr") {
        k <- as.integer(round(mean(sub$var_tpr) * n))
        ci <- wilson_ci(k, n)
        est[i, j] <- mean(sub$var_tpr)
      } else if (cn == "test_r2") {
        v <- pmax(sub$test_r2, 0.0)
        mu <- mean(v); se <- sd(v) / sqrt(n); tc <- qt(0.975, n - 1)
        est[i, j] <- mu; lo[i, j] <- max(0.0, mu - tc * se); hi[i, j] <- min(1.0, mu + tc * se)
        next
      } else {
        k <- sum(sub[[cn]] > 0.5)
        ci <- wilson_ci(k, n)
        est[i, j] <- k / n
      }
      lo[i, j] <- ci[1, "lo"]; hi[i, j] <- ci[1, "hi"]
    }
  }
  list(est = est, lo = lo, hi = hi)
}

draw_angled_x_labels <- function(x_centers, labels, y_offset_frac = 0.045, cex = 0.78) {
  usr <- par("usr")
  y_pos <- usr[3] - y_offset_frac * (usr[4] - usr[3])
  for (j in seq_along(x_centers)) {
    fnt <- ifelse(labels[j] == "Symbolic-LBBNN", 2, 1)
    text(x_centers[j], y_pos, labels = labels[j], srt = 35, adj = 1, xpd = TRUE,
         cex = cex, font = fnt, col = COL_BLACK)
  }
}

draw_grouped_ci_points <- function(mat_ci, methods, scale_mult = 100, ylim = c(-4, 134),
                                   ylab = "Percentage (%)", main_title = "",
                                   legend_labels = NULL, legend_pos = "topright",
                                   horiz_leg = FALSE, cex_names = 0.78,
                                   sig_stars = NULL, star_row = NULL) {
  est <- mat_ci$est * scale_mult
  lo  <- mat_ci$lo  * scale_mult
  hi  <- mat_ci$hi  * scale_mult
  n_r <- nrow(est); n_c <- ncol(est)

  x_centers <- seq_len(n_c)
  offs <- if (n_r == 2L) c(-0.16, 0.16) else c(-0.22, 0.0, 0.22)
  pchs <- if (n_r == 2L) c(16, 17) else c(16, 17, 15)
  cols <- if (n_r == 2L) c(COL_BLACK, "#666666") else c(COL_BLACK, "#555555", "#888888")
  ltys <- if (n_r == 2L) c(1, 2) else c(1, 2, 1)

  plot(NA, xlim = c(0.4, n_c + 0.6), ylim = ylim, xaxt = "n",
       xlab = "", ylab = ylab, main = main_title, las = 1)
  draw_grid_h(seq(0, 100, by = 20))
  draw_grid_v(x_centers)

  for (r in seq_len(n_r)) {
    xr <- x_centers + offs[r]
    for (c_idx in seq_len(n_c)) {
      if (is.finite(lo[r, c_idx]) && is.finite(hi[r, c_idx]) && (hi[r, c_idx] - lo[r, c_idx] > 1e-6)) {
        arrows(xr[c_idx], lo[r, c_idx], xr[c_idx], hi[r, c_idx],
               angle = 90, code = 3, length = 0.026, lwd = 1.7, lty = ltys[r], col = cols[r])
      }
      points(xr[c_idx], est[r, c_idx], pch = pchs[r], cex = 1.25, col = cols[r], bg = COL_WHITE, lwd = 1.5)
    }
  }

  if (!is.null(sig_stars) && !is.null(star_row)) {
    xr_s <- x_centers + offs[star_row]
    for (c_idx in seq_len(n_c)) {
      st <- sig_stars[c_idx]
      if (nzchar(st)) {
        y_top_m <- max(est[star_row, c_idx], hi[star_row, c_idx], na.rm = TRUE)
        if (n_r >= 2L && star_row >= 2L && max(est[1, c_idx], hi[1, c_idx], na.rm = TRUE) > y_top_m - 2.0 &&
            max(est[1, c_idx], hi[1, c_idx], na.rm = TRUE) < y_top_m + 22.0) {
          y_top_m <- max(y_top_m, est[1, c_idx], hi[1, c_idx], na.rm = TRUE)
        }
        text(xr_s[c_idx], y_top_m + 5.2, labels = st, cex = 0.78, font = 2, col = COL_BLACK)
      }
    }
  }

  draw_angled_x_labels(x_centers, methods, y_offset_frac = 0.045, cex = cex_names)

  if (!is.null(legend_labels)) {
    legend(legend_pos, legend = legend_labels, pch = pchs, col = cols, lty = ltys, lwd = 1.7,
           pt.bg = COL_WHITE, horiz = horiz_leg,
           x.intersp = if (horiz_leg) 0.50 else 1.0,
           seg.len = if (horiz_leg) 1.2 else 2.0,
           inset = c(0.01, 0.015),
           bty = "o", bg = COL_WHITE, box.col = COL_LIGHT,
           cex = if (horiz_leg) 0.63 else 0.70)
  }
}

# ==============================================================================
# FIGURE 1 (fig1_priors_and_dynamics): Depth/Complexity Prior, Pure-LRT Schedules & Ablation
# ==============================================================================
save_dual("fig1_priors_and_dynamics", width = 12.0, height = 4.6, plot_fn = function() {
  par(mfrow = c(1, 3), mar = c(4.6, 5.1, 3.2, 1.4), cex.lab = 1.04, cex.main = 1.10)

  # Panel A: Prior Inclusion Probability
  c_grid <- seq(0.4, 2.2, length.out = 200)
  logit_1_pi0 <- log((1 - 0.25) / 0.25)
  calc_pi <- function(l, c_val) 1 / (1 + exp(logit_1_pi0 + 0.4 * (l - 1) + 0.3 * c_val))

  plot(c_grid, calc_pi(1, c_grid), type = "n",
       ylim = c(0.04, 0.30), xlim = c(0.38, 2.25),
       xlab = expression(paste("Operator Complexity Cost ", c(sigma))),
       ylab = expression(paste("Prior Inclusion Probability ", pi[jk]^{(l)})),
       main = "(a) BGNLM Depth & Complexity Prior", las = 1)
  draw_grid_h(seq(0.05, 0.25, by = 0.05))
  draw_grid_v(seq(0.5, 2.0, by = 0.5))

  lines(c_grid, calc_pi(1, c_grid), lwd = 2.6, col = COL_BLACK, lty = 1)
  lines(c_grid, calc_pi(2, c_grid), lwd = 2.3, col = COL_MID,   lty = 2)
  lines(c_grid, calc_pi(3, c_grid), lwd = 2.1, col = COL_SLATE, lty = 3)

  ops_c <- c(0.5, 1.0, 1.5, 2.0)
  points(ops_c, calc_pi(1, ops_c), pch = 16, cex = 1.35, col = COL_BLACK)
  points(ops_c, calc_pi(2, ops_c), pch = 17, cex = 1.25, col = COL_MID)
  points(ops_c, calc_pi(3, ops_c), pch = 0,  cex = 1.15, col = COL_SLATE)

  y_base <- calc_pi(1, ops_c)
  y_lbls <- y_base + c(-0.036, 0.036, 0.036, 0.036)
  segments(ops_c, y_base + c(-0.008, 0.008, 0.008, 0.008), ops_c, y_lbls - c(-0.012, 0.012, 0.012, 0.012), col = COL_BLACK, lty = 3, lwd = 1.1)
  lbl_exprs <- c(
    expression(paste(sigma[id], " (0.5)")),
    expression(paste(sigma[clog], "/", sigma[sq], "/", sigma[cb], " (1.0)")),
    expression(paste(sigma[log], "/", sigma[exp], "/", sigma[sin], " (1.5)")),
    expression(paste(sigma[inv], " (2.0)"))
  )
  for (idx in seq_along(ops_c)) {
    draw_padded_text(ops_c[idx], y_lbls[idx], labels = lbl_exprs[idx], cex = 0.80, col = COL_CHAR, pad_x = 0.03, pad_y = 0.007)
  }
  legend("topright",
         legend = c(expression(paste("Layer ", italic(l) == 1)), expression(paste("Layer ", italic(l) == 2)), expression(paste("Layer ", italic(l) == 3))),
         col = c(COL_BLACK, COL_MID, COL_SLATE), lty = c(1, 2, 3), pch = c(16, 17, 0),
         lwd = 2.2, bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.80)

  # Panel B: Pure-LRT Stage-I Schedules (Linear KL Warmup f_warm=0.30, f_burn=0 + Decoupled Cosine LR)
  t_norm  <- seq(0, 1.0, length.out = 250)
  beta_kl <- pmin(1.0, t_norm / 0.30)
  lr_w    <- ifelse(t_norm <= 0.70, 1.0, 0.1 + 0.5 * 0.9 * (1.0 + cos(pi * (t_norm - 0.70) / 0.30)))
  lr_lam  <- ifelse(t_norm <= 0.70, 2.5, 1.25 + 0.5 * 1.25 * (1.0 + cos(pi * (t_norm - 0.70) / 0.30)))

  plot(t_norm * 100, lr_lam, type = "n",
       xlim = c(0, 102), ylim = c(0, 2.95),
       xlab = "Variational Training Progress (% of Epochs)",
       ylab = expression(paste("KL Weight / Relative Learning Rate (", eta / eta[w0], ")")),
       main = "(b) Pure-LRT Annealing & LR Schedules", las = 1, xaxt = "n")
  axis(1, at = c(0, 30, 70, 100), labels = c("0%", "30%", "70%", "100%"))
  draw_grid_h(seq(0, 2.5, by = 0.5))
  draw_grid_v(c(0, 30, 70, 100))

  abline(v = c(30, 70), lty = 3, col = COL_MID, lwd = 1.2)
  lines(t_norm * 100, beta_kl, lwd = 2.6, col = COL_BLACK, lty = 1)
  lines(t_norm * 100, lr_lam,  lwd = 2.2, col = COL_DARK,  lty = 2)
  lines(t_norm * 100, lr_w,    lwd = 2.1, col = COL_SLATE, lty = 4)

  text(15, 2.75, "KL Ramp", cex = 0.80, col = COL_BLACK, font = 2)
  text(50, 2.75, "Full KL", cex = 0.80, col = COL_DARK, font = 2)
  text(86, 2.75, "Cosine Decay", cex = 0.80, col = COL_DARK, font = 2)

  legend("right",
         legend = c(expression(paste("KL Weight ", beta[KL](t))),
                    expression(paste("Logit LR ", eta[lambda](t)/eta[w0], " (2.5x)")),
                    expression(paste("Weight LR ", eta[w](t)/eta[w0]))),
         col = c(COL_BLACK, COL_DARK, COL_SLATE), lty = c(1, 2, 4), lwd = c(2.6, 2.2, 2.1),
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.74)

  # Panel C: Matched 10-Seed Stage-I -> Stage-II Ablation Trajectory
  stages <- c("A_Stage1_RawMPM", "B_Stage2_FixedMaskMAP", "C_UnifiedPrune_PreSnap", "D_UnifiedPrune_PostSnap")
  s_lbls <- c("Raw\nMPM", "Fixed\nMAP", "Pruned\nPre-Snap", "Pruned\nPost-Snap")
  bms_c  <- c("kepler", "sindy_3d", "friedman_3layer")
  bm_nms <- c("Synthetic Kepler", "3D SINDy", "Friedman (Strict)")
  pchs_c <- c(16, 17, 15); ltys_c <- c(1, 2, 4); cols_c <- c(COL_BLACK, COL_DARK, COL_MID)

  plot(NA, xlim = c(0.7, 4.3), ylim = c(-5, 118), xaxt = "n",
       xlab = "Inference Stage (Matched 10 Seeds)",
       ylab = "Exact Symbolic Recovery (%)",
       main = "(c) Stage-I -> Stage-II Ablation (n = 10)", las = 1)
  draw_grid_h(seq(0, 100, by = 20))
  draw_grid_v(1:4)
  axis(1, at = 1:4, labels = s_lbls, tick = FALSE, line = 0.6, cex.axis = 0.84)

  for (bi in seq_along(bms_c)) {
    vals <- vapply(stages, function(st) {
      abl_sum$strict_exact[abl_sum$benchmark == bms_c[bi] & abl_sum$stage == st] * 100
    }, numeric(1))
    offs <- (bi - 2) * 0.05
    lines((1:4) + offs, vals, col = cols_c[bi], lty = ltys_c[bi], lwd = 2.3)
    points((1:4) + offs, vals, pch = pchs_c[bi], col = cols_c[bi], cex = 1.3)
  }
  legend("topleft", legend = bm_nms, col = cols_c, lty = ltys_c, pch = pchs_c, lwd = 2.2,
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.78)
})

# ==============================================================================
# FIGURE 2 (fig2_kepler_3stage): Kepler Post-Training Recovery (Option A Final)
# ==============================================================================
save_dual("fig2_kepler_3stage", width = 11.8, height = 4.8, plot_fn = function() {
  par(mfrow = c(1, 3), mar = c(4.6, 5.5, 3.2, 1.2), cex.lab = 1.04, cex.main = 1.10)

  dk <- opt_list[["kepler"]]
  dr <- opt_list[["kepler_real"]]
  dk_raw10 <- abl_raw$exp_err[abl_raw$benchmark == "kepler" & abl_raw$stage == "A_Stage1_RawMPM"]
  dr_raw10 <- abl_raw$exp_err[abl_raw$benchmark == "kepler_real" & abl_raw$stage == "A_Stage1_RawMPM"]

  eps_floor <- 1e-6
  series_list <- list(
    log10(pmax(dk_raw10, eps_floor)),
    log10(pmax(dr_raw10, eps_floor)),
    log10(pmax(dk$exp_err_pre, eps_floor)),
    log10(pmax(dr$exp_err_pre, eps_floor)),
    log10(pmax(dk$exp_err_post, eps_floor)),
    log10(pmax(dr$exp_err_post, eps_floor))
  )
  at_pos <- c(1, 2, 3.5, 4.5, 6, 7)
  fill_a <- rep(c(COL_LIGHT, COL_SLATE), 3)
  bord_a <- rep(c(COL_DARK, COL_BLACK), 3)

  plot(NA, xlim = c(0.4, 7.6), ylim = c(-6.5, 0.8), xaxt = "n", yaxt = "n",
       xlab = "", ylab = expression(paste(L[1], " Exponent Error ", "||", hat(w) - w^"*", "||"[1])),
       main = "(a) Stage-II Exponent Recovery (M = 100)")
  draw_grid_h(c(-6, -4, -3, -2, -1, 0))
  boxplot(series_list, at = at_pos, boxwex = 0.55,
          col = fill_a, border = bord_a, xaxt = "n", yaxt = "n", outline = FALSE, add = TRUE)

  set.seed(42)
  for (k in seq_along(series_list)) {
    yk <- series_list[[k]]
    xk <- jitter(rep(at_pos[k], length(yk)), amount = 0.11)
    pt_c <- ifelse(k %% 2 == 1, COL_SLATE, COL_BLACK)
    points(xk, yk, pch = ifelse(k %% 2 == 1, 1, 2), cex = 0.42, col = pt_c)
    mu_k <- mean(yk); se_k <- sd(yk) / sqrt(length(yk))
    ci_k <- mu_k + c(-1, 1) * qt(0.975, length(yk) - 1) * se_k
    draw_whiskers(at_pos[k] + 0.14, ci_k[1], ci_k[2], lwd = 1.6, length = 0.025, col = COL_BLACK, halo = TRUE)
    points(at_pos[k] + 0.14, mu_k, pch = 18, cex = 1.45, col = COL_WHITE)
    points(at_pos[k] + 0.14, mu_k, pch = 18, cex = 1.05, col = COL_BLACK)
  }
  axis(1, at = c(1.5, 4.0, 6.5),
       labels = c("Stage I (n=10):\nRaw MPM", "Stage II:\nPruned MAP", "Stage II:\nCond. MAP Snap"),
       tick = FALSE, line = 0.6)
  axis(2, at = c(-6, -4, -3, -2, -1, 0), labels = c("Exact (<=1e-6)", "1e-4", "1e-3", "1e-2", "1e-1", "1.0"), las = 1, cex.axis = 0.84)
  legend("topright",
         legend = c("Synthetic Kepler (p = 10)", "NASA Exoplanets (p = 8)"),
         fill = c(COL_LIGHT, COL_SLATE), border = c(COL_DARK, COL_BLACK), bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.78)

  # Panel B: Test RMSE Comparison
  db_k <- task_dfs[["kepler"]]
  db_r <- task_dfs[["kepler_real"]]
  rmse_list <- list(
    log10(dk$test_rmse_post),
    log10(db_k$test_rmse[db_k$method == "ReLU-LBBNN"]),
    log10(dr$test_rmse_post),
    log10(db_r$test_rmse[db_r$method == "ReLU-LBBNN"])
  )
  at_b <- c(1, 2, 3.5, 4.5)
  plot(NA, xlim = c(0.4, 5.1), ylim = c(-2.6, 0.9), xaxt = "n", yaxt = "n",
       xlab = "", ylab = "Held-Out Test RMSE (AU, log scale)",
       main = "(b) Out-of-Sample Generalization")
  draw_grid_h(c(-2.3, -2, -1, 0, 0.6))
  fill_b <- c(COL_SLATE, COL_LIGHT, COL_SLATE, COL_LIGHT)
  bord_b <- c(COL_BLACK, COL_MID, COL_BLACK, COL_MID)
  boxplot(rmse_list, at = at_b, boxwex = 0.56,
          col = fill_b, border = bord_b, medcol = bord_b,
          boxlwd = c(1.6, 1.3, 1.6, 1.3), xaxt = "n", yaxt = "n", outline = FALSE, add = TRUE)
  for (k in seq_along(rmse_list)) {
    yk <- rmse_list[[k]]
    xk <- jitter(rep(at_b[k], length(yk)), amount = 0.11)
    pt_c <- ifelse(k %% 2 == 1, COL_BLACK, COL_MID)
    points(xk, yk, pch = ifelse(k %% 2 == 1, 16, 1), cex = 0.42, col = pt_c)
    mu_k <- mean(yk); se_k <- sd(yk) / sqrt(length(yk))
    ci_k <- mu_k + c(-1, 1) * qt(0.975, length(yk) - 1) * se_k
    draw_whiskers(at_b[k] + 0.14, ci_k[1], ci_k[2], lwd = 1.6, length = 0.025, col = COL_BLACK, halo = TRUE)
    points(at_b[k] + 0.14, mu_k, pch = 18, cex = 1.45, col = COL_WHITE)
    points(at_b[k] + 0.14, mu_k, pch = 18, cex = 1.05, col = COL_BLACK)
  }
  red_syn  <- mean(db_k$test_rmse[db_k$method == "ReLU-LBBNN"]) / mean(dk$test_rmse_post)
  red_real <- mean(db_r$test_rmse[db_r$method == "ReLU-LBBNN"]) / mean(dr$test_rmse_post)
  axis(1, at = c(1.5, 4.0),
       labels = c(sprintf("Synthetic Kepler\n(%.1fx reduction)", red_syn),
                  sprintf("NASA Exoplanets\n(%.1fx reduction)", red_real)),
       tick = FALSE, line = 0.6, cex.axis = 0.88)
  axis(2, at = c(-2.3, -2, -1, 0, 0.6), labels = c("0.005", "0.01", "0.10", "1.00", "4.00"), las = 1)
  abline(h = log10(0.005), lty = 3, col = COL_BLACK, lwd = 1.7)
  text(1.45, log10(0.005) - 0.17, expression(paste("Oracle ", sigma == 0.005)), cex = 0.80, col = COL_BLACK, font = 2)
  legend("topleft", legend = c("Symbolic-LBBNN", "ReLU-LBBNN"),
         fill = fill_b[1:2], border = bord_b[1:2], bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.78)

  # Panel C: Active Edges on NASA Exoplanets
  edges_sym  <- dr$edges
  edges_relu <- df_real_v12$active_edges_relu
  mu_es <- mean(edges_sym); sd_es <- sd(edges_sym)
  mu_er <- mean(edges_relu)
  ci_er <- mu_er + c(-1, 1) * qt(0.975, length(edges_relu) - 1) * sd(edges_relu) / sqrt(length(edges_relu))
  x_max_c <- max(90, max(c(edges_sym, edges_relu), na.rm = TRUE) + 5)
  h_sym <- hist(edges_sym, breaks = seq(3.5, max(edges_sym) + 1.5, by = 1.0), plot = FALSE)
  h_rel <- hist(edges_relu, breaks = 15, plot = FALSE)
  y_max_c <- max(74, ceiling(max(c(h_sym$counts, h_rel$counts)) * 1.18))

  plot(NA, xlim = c(0, x_max_c), ylim = c(0, y_max_c),
       xlab = "Number of Active MPM Edges", ylab = "Frequency (out of 100 seeds)",
       main = "(c) Structural Parsimony (NASA Data)", las = 1)
  draw_grid_h(seq(0, y_max_c, by = 10))
  hist(edges_relu, breaks = 15, col = COL_LIGHT, border = COL_DARK, add = TRUE)
  hist(edges_sym,  breaks = seq(3.5, max(edges_sym) + 1.5, by = 1.0), col = COL_DARK, border = COL_BLACK, add = TRUE)

  y_es_pt <- max(h_sym$counts) + 3.0
  abline(v = mu_es, col = COL_BLACK, lwd = 2.8)
  points(mu_es, y_es_pt, pch = 18, col = COL_BLACK, cex = 1.7)
  y_er_pt <- max(h_rel$counts) + 12.0
  segments(mu_er, 0, mu_er, y_er_pt, col = COL_MID, lty = 2, lwd = 1.6)
  arrows(ci_er[1], y_er_pt, ci_er[2], y_er_pt, angle = 90, code = 3, length = 0.03, lwd = 1.9, col = COL_MID)
  points(mu_er, y_er_pt, pch = 16, col = COL_MID, cex = 1.2)

  legend("topright",
         legend = c(
           sprintf("Symbolic-LBBNN: %.2f edges (SD=%.2f)", mu_es, sd_es),
           sprintf("ReLU-LBBNN: %.1f edges [%.1f, %.1f]", mu_er, ci_er[1], ci_er[2])
         ),
         col = c(COL_BLACK, COL_MID), lty = c(1, 2), lwd = c(2.8, 1.8), pch = c(18, 16),
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.72)
})

# ==============================================================================
# FIGURE 3 (fig3_exoplanet_discovery): NASA Exoplanet Catalogue Discovery
# ==============================================================================
save_dual("fig3_exoplanet_discovery", width = 11.4, height = 4.9, plot_fn = function() {
  par(mfrow = c(1, 2), mar = c(5.0, 5.2, 3.2, 1.5), cex.lab = 1.04, cex.main = 1.08)

  M_star <- pmax(as.numeric(exoplanet$hoststar_mass), 1e-3)
  T_norm <- pmax(as.numeric(exoplanet$period) / 365.25, 1e-4)
  a_obs  <- as.numeric(exoplanet$semimajoraxis)
  valid  <- is.finite(M_star) & is.finite(T_norm) & is.finite(a_obs) & (a_obs > 0)
  M_star <- M_star[valid]; T_norm <- T_norm[valid]; a_obs <- a_obs[valid]

  set.seed(123)
  thin_by_period <- function(idx_vec, n_bins = 24L, max_per_bin = 2L) {
    if (length(idx_vec) <= n_bins) return(idx_vec)
    bins <- cut(log10(T_norm[idx_vec]), breaks = n_bins, labels = FALSE)
    unlist(lapply(split(idx_vec, bins), function(v) if (length(v) <= max_per_bin) v else sample(v, max_per_bin)))
  }
  idx_low_thin   <- thin_by_period(which(M_star < 0.7), n_bins = 22L, max_per_bin = 2L)
  idx_high_thin  <- thin_by_period(which(M_star > 1.3), n_bins = 22L, max_per_bin = 2L)
  idx_solar_thin <- thin_by_period(which(M_star >= 0.7 & M_star <= 1.3), n_bins = 24L, max_per_bin = 2L)

  plot(T_norm, a_obs, log = "xy", type = "n",
       xlab = "Normalized Orbital Period T (Earth Years, log scale)",
       ylab = "Semi-Major Axis a (AU, log scale)",
       main = "(a) NASA Exoplanets (n = 939): Discovered Law", las = 1)
  grid(col = COL_PALE, lty = 1, lwd = 0.7)

  t_seq <- 10^seq(log10(min(T_norm)), log10(max(T_norm)), length.out = 200)
  points(T_norm[idx_solar_thin], a_obs[idx_solar_thin], pch = 1,  cex = 0.78, col = COL_MID)
  points(T_norm[idx_low_thin],   a_obs[idx_low_thin],   pch = 6,  cex = 0.80, col = COL_DARK)
  points(T_norm[idx_high_thin],  a_obs[idx_high_thin],  pch = 17, cex = 0.80, col = COL_BLACK)

  lines(t_seq, (0.3^(1/3)) * (t_seq^(2/3)), col = COL_SLATE, lwd = 2.0, lty = 2)
  lines(t_seq, (2.0^(1/3)) * (t_seq^(2/3)), col = COL_DARK,  lwd = 2.0, lty = 4)
  lines(t_seq, (1.0^(1/3)) * (t_seq^(2/3)), col = COL_BLACK, lwd = 2.7, lty = 1)

  dr <- opt_list[["kepler_real"]]
  stats_lbl <- sprintf("Symbolic-LBBNN: RMSE = %.4f AU, Exact = %.0f%%, 95%% PI Cov = %.1f%%",
                       mean(dr$test_rmse_post), 100 * mean(dr$exact_post), 100 * mean(dr$pi95_cov))
  legend("topleft",
         legend = c(
           expression(paste("Solar-like (", 0.7 <= M["*"], " " <= 1.3 * M[sun], ")")),
           expression(paste("High Mass (", M["*"] > 1.3 * M[sun], ") & 2.0", M[sun], " Law")),
           expression(paste("Low Mass (", M["*"] < 0.7 * M[sun], ") & 0.3", M[sun], " Law")),
           expression(paste("Theoretical Kepler Law: ", a == M["*"]^{1/3} * T^{2/3})),
           stats_lbl
         ),
         pch = c(1, 17, 6, NA, NA), col = c(COL_MID, COL_BLACK, COL_DARK, COL_BLACK, COL_BLACK),
         lty = c(NA, 4, 2, 1, NA), lwd = c(NA, 2.0, 2.0, 2.7, NA),
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.67)

  # Panel B: Covariate Selection Frequency from Option A Final
  cov_nms <- c("M_star", "T", "mass", "radius", "ecc", "R_star", "Z_metal", "T_eff")
  k_sel <- vapply(cov_nms, function(nm) {
    sum(grepl(paste0("(^|[^a-zA-Z0-9_])", nm, "([^a-zA-Z0-9_]|$)"), dr$formula_post))
  }, integer(1))
  sel_freq <- (k_sel / nrow(dr)) * 100
  cis_sel  <- wilson_ci(k_sel, nrow(dr)) * 100
  x_cov    <- 1:8

  plot(NA, xlim = c(0.3, 8.7), ylim = c(-6, 118), xaxt = "n",
       xlab = "Candidate Astrophysical Covariates (p = 8)",
       ylab = "MPM Active Path Selection Frequency (%)",
       main = "(b) Covariate Selection Across 100 Splits", las = 1)
  draw_grid_h(seq(0, 100, by = 20))
  draw_grid_v(x_cov)
  abline(h = 50, lty = 2, col = COL_MID, lwd = 1.5)
  draw_padded_text(5.2, 50, "MPM Threshold (50%)", cex = 0.76, font = 2, col = COL_DARK)

  pt_cols <- c(COL_BLACK, COL_BLACK, rep(COL_MID, 6))
  for (j in x_cov) {
    draw_whiskers(j, cis_sel[j, "lo"], cis_sel[j, "hi"], lwd = 2.0, length = 0.045, col = pt_cols[j])
  }
  points(x_cov, sel_freq, pch = c(16, 16, rep(1, 6)), cex = c(1.6, 1.6, rep(1.3, 6)), col = pt_cols, lwd = 1.6)
  cov_exprs <- expression(M["*"], T, M[p], R[p], e, R["*"], Z[metal], T[eff])
  axis(1, at = x_cov, labels = cov_exprs, las = 1, cex.axis = 0.92)
  y_lbl_b <- cis_sel[, "hi"] + 9.2
  text(x_cov, y_lbl_b,
       labels = sprintf("%.0f%%\n[%.0f,%.0f]", sel_freq, cis_sel[, "lo"], cis_sel[, "hi"]),
       cex = 0.66, font = 2, col = pt_cols)
})

# ==============================================================================
# FIGURE 4 (fig4_friedman_nonlinear): Friedman #1 Nonlinear Benchmark (Option A Final)
# ==============================================================================
save_dual("fig4_friedman_nonlinear", width = 11.4, height = 4.8, plot_fn = function() {
  par(mfrow = c(1, 2), mar = c(4.8, 4.8, 3.2, 1.5), cex.lab = 1.02, cex.main = 1.08)

  df_fr <- opt_list[["friedman_3layer"]]
  occ_mat <- sapply(1:10, function(j) {
    pat <- paste0("(^|[^a-zA-Z0-9_])x", j, "([^0-9]|$)")
    vapply(df_fr$formula_post, function(fs) {
      m <- gregexpr(pat, fs)[[1]]
      if (length(m) == 1L && m[1] == -1L) 0L else length(m)
    }, integer(1))
  })
  y_top_a <- max(2.4, max(occ_mat) * 1.15)
  plot(NA, xlim = c(0.4, 10.7), ylim = c(0, y_top_a), xaxt = "n",
       xlab = expression(paste("Covariate Index (", X[1] - X[5], ": True Signals, ", X[6] - X[10], ": Noise)")),
       ylab = "Active Symbolic Occurrences per Formula",
       main = "(a) Friedman #1: Variable Separation (M = 100)", las = 1)
  draw_grid_h(pretty(c(0, y_top_a)))
  fill_nl <- c(rep(COL_SLATE, 5), rep(COL_PALE, 5))
  bord_nl <- c(rep(COL_BLACK, 5), rep(COL_MID, 5))
  boxplot(occ_mat, boxwex = 0.56, col = fill_nl, border = bord_nl,
          medcol = bord_nl, xaxt = "n", yaxt = "n", outline = FALSE, add = TRUE)
  for (j in 1:10) {
    yj <- occ_mat[, j]; mu_j <- mean(yj)
    ci_j <- mu_j + c(-1, 1) * qt(0.975, length(yj) - 1) * sd(yj) / sqrt(length(yj))
    draw_whiskers(j + 0.18, ci_j[1], ci_j[2], lwd = 1.5, length = 0.025, col = COL_BLACK, halo = TRUE)
    points(j + 0.18, mu_j, pch = 18, cex = 1.40, col = COL_WHITE)
    points(j + 0.18, mu_j, pch = 18, cex = 1.00, col = COL_BLACK)
  }
  axis(1, at = 1:10, labels = parse(text = paste0("X[", 1:10, "]")), cex.axis = 0.90)
  abline(v = 5.5, lty = 2, col = COL_BLACK, lwd = 1.8)
  mu_sig_occ <- mean(occ_mat[, 1:5]); mu_noi_occ <- mean(occ_mat[, 6:10])
  legend("topright",
         legend = c(
           as.expression(bquote(paste("True Signals ", X[1] * ".." * X[5], " (Mean = ", .(sprintf("%.2f", mu_sig_occ)), ")"))),
           as.expression(bquote(paste("Noise Covariates ", X[6] * ".." * X[10], " (Mean = ", .(sprintf("%.3f", mu_noi_occ)), ")")))
         ),
         fill = c(COL_SLATE, COL_PALE), border = c(COL_BLACK, COL_MID),
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.78)

  # Panel B: Joint Distribution of MPM Density vs Test RMSE
  tot_edges_fr <- 10 * 12 + 22 * 8 + 18 * 8 + 18 * 1
  dens_pct <- (df_fr$edges / tot_edges_fr) * 100
  rmse_v   <- df_fr$test_rmse_post
  mu_d <- mean(dens_pct); se_d <- sd(dens_pct) / sqrt(length(dens_pct))
  mu_r <- mean(rmse_v);   se_r <- sd(rmse_v) / sqrt(length(rmse_v))
  t_cr <- qt(0.975, length(dens_pct) - 1)
  ci_d <- mu_d + c(-1, 1) * t_cr * se_d; ci_r <- mu_r + c(-1, 1) * t_cr * se_r

  x_lim_b <- c(0.8, max(c(dens_pct, ci_d)) + 1.0)
  y_lim_b <- range(c(0.90, rmse_v, ci_r)) + c(-0.05, 0.16)
  plot(dens_pct, rmse_v, type = "n", xlim = x_lim_b, ylim = y_lim_b,
       xlab = "MPM Active Path Network Density (%)",
       ylab = expression(paste("Held-Out Test Set RMSE (", n[test], " = 300)")),
       main = sprintf("(b) Sparsity-Accuracy Trade-Off (%.1f%% Pruned)", 100.0 - mu_d), las = 1)
  draw_grid_h(pretty(y_lim_b)); draw_grid_v(pretty(x_lim_b))
  points(dens_pct, rmse_v, pch = ifelse(df_fr$strict_exact_post == 1L, 16, 1),
         col = ifelse(df_fr$strict_exact_post == 1L, COL_BLACK, COL_MID), cex = 0.90)

  S_cov <- cov(cbind(dens_pct, rmse_v)); eig <- eigen(S_cov)
  rad <- sqrt(qchisq(0.95, df = 2)); th <- seq(0, 2 * pi, length.out = 200)
  ell_pts <- t(c(mu_d, mu_r) + rad * (eig$vectors %*% diag(sqrt(pmax(eig$values, 0))) %*% rbind(cos(th), sin(th))))
  lines(ell_pts[, 1], ell_pts[, 2], col = COL_BLACK, lty = 2, lwd = 1.9)
  abline(h = 1.00, lty = 3, col = COL_DARK, lwd = 2.1)

  draw_whiskers(mu_d, ci_r[1], ci_r[2], lwd = 2.0, col = COL_BLACK, halo = TRUE)
  arrows(ci_d[1], mu_r, ci_d[2], mu_r, angle = 90, code = 3, length = 0.04, lwd = 2.0, col = COL_BLACK)
  points(mu_d, mu_r, pch = 18, col = COL_WHITE, cex = 2.3)
  points(mu_d, mu_r, pch = 18, col = COL_BLACK, cex = 1.9)

  legend("topright",
         legend = c(
           sprintf("Mean Density = %.2f%% [%.2f%%, %.2f%%]", mu_d, ci_d[1], ci_d[2]),
           sprintf("Mean RMSE = %.3f [%.3f, %.3f]", mu_r, ci_r[1], ci_r[2]),
           "Strict Exact (filled) / Other (open)",
           "95% Ellipse / Oracle (sigma = 1.00)"
         ),
         pch = c(18, NA, 16, NA), lty = c(NA, NA, NA, 2), lwd = c(NA, NA, NA, 1.9),
         col = c(COL_BLACK, COL_BLACK, COL_BLACK, COL_DARK),
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.70)
})

# ==============================================================================
# FIGURE 5 (fig5_sindy_3d): Multivariate 3D SINDy Discovery & Contrasts
# ==============================================================================
save_dual("fig5_sindy_3d", width = 11.8, height = 5.0, plot_fn = function() {
  par(mfrow = c(1, 2), mar = c(6.4, 5.2, 3.4, 1.5), cex.lab = 1.02, cex.main = 1.08)

  db_s <- task_dfs[["sindy_3d"]]
  m_sin <- c("Symbolic-LBBNN", "FBMS-BGNLM", "SR-PySR", "SR-Operon", "MARS", "Lasso", "RandomForest", "GAM", "ReLU-LBBNN")
  ci_s <- extract_task_bin_ci(db_s, m_sin, c("support_recovery", "exact_strict", "test_r2"))
  stars_s <- get_stars_glmm(glmm_pt[["sindy_3d"]][["Exact System Match"]], m_sin)
  draw_grouped_ci_points(
    ci_s, methods = m_sin, ylim = c(-4, 140),
    main_title = "(a) Task 4: Multivariate 3D SINDy Discovery & Fit",
    legend_labels = expression("Joint Support (%)", "Exact 3-ODE System (%)", paste("Mean Test ", italic(R)^2, " (%)")),
    legend_pos = "top", horiz_leg = TRUE, cex_names = 0.74,
    sig_stars = stars_s, star_row = 2L
  )

  par(mar = c(6.4, 8.4, 3.4, 2.2))
  d5 <- glmm_pt[["sindy_3d"]][["Out-of-Sample $R^2$"]]
  d5 <- d5[!d5$is_ref, ]; d5 <- d5[order(d5$estimate), ]
  k5 <- nrow(d5); y5 <- rev(seq_len(k5))
  xr5 <- range(c(0, d5$ci_lo, d5$ci_hi)); pad5 <- max(0.15, 0.08 * diff(xr5))
  plot(NA, xlim = c(xr5[1] - pad5, xr5[2] + pad5), ylim = c(0.4, k5 + 0.6), yaxt = "n",
       xlab = expression(paste("Beta GLMM ", italic(R)^2, " Log-Odds ", Delta*hat(eta)[m], " (95% CI vs. Ref.)")),
       ylab = "", main = expression(paste("(b) Task 4 (3D SINDy): Out-of-Sample ", italic(R)^2, " Log-Odds")), las = 1)
  draw_grid_v(pretty(xr5)); abline(h = y5, col = COL_PALE, lty = 3); abline(v = 0, lty = 2, col = COL_DARK, lwd = 1.9)
  axis(2, at = y5, labels = d5$method, las = 1, cex.axis = 0.84)
  for (j in seq_len(k5)) {
    draw_whiskers_h <- function() arrows(d5$ci_lo[j], y5[j], d5$ci_hi[j], y5[j], angle = 90, code = 3, length = 0.03, lwd = 1.7, col = COL_BLACK)
    if (abs(d5$ci_hi[j] - d5$ci_lo[j]) > 1e-6) draw_whiskers_h()
    points(d5$estimate[j], y5[j], pch = 16, cex = 1.25, col = COL_BLACK)
  }
})

# ==============================================================================
# FIGURE 6 (fig6_baseline_comparisons): Cross-Benchmark Synthesis + UQ Calibration
# ==============================================================================
save_dual("fig6_baseline_comparisons", width = 12.2, height = 9.0, plot_fn = function() {
  par(mfrow = c(2, 2), mar = c(6.4, 4.8, 3.2, 1.4), cex.lab = 1.02, cex.main = 1.08)

  # Panel A: Synthetic Kepler
  db_k <- task_dfs[["kepler"]]
  m_kep <- c("Symbolic-LBBNN", "FBMS-BGNLM", "SR-PySR", "SR-Operon", "MARS", "GAM", "Lasso", "RandomForest", "ReLU-LBBNN")
  ci_a <- extract_task_bin_ci(db_k, m_kep, c("support_recovery", "exact_strict"))
  stars_a <- get_stars_glmm(glmm_pt[["kepler"]][["Exact Rational Law"]], m_kep)
  draw_grouped_ci_points(
    ci_a, methods = m_kep, ylim = c(-4, 134), ylab = "Recovery Rate (%)",
    main_title = "(a) Task 1: Synthetic Kepler Law (p = 10)",
    legend_labels = c(expression(paste("Exact Support {", M["*"], ", T} (%)")),
                      expression(paste("Exact Rational Law ", a == M["*"]^{1/3} * T^{2/3}, " (%)"))),
    legend_pos = "topright", cex_names = 0.76, sig_stars = stars_a, star_row = 2L
  )

  # Panel B: NASA Exoplanet Archive Test RMSE
  db_r <- task_dfs[["kepler_real"]]
  m_real <- c("Symbolic-LBBNN", "SR-PySR", "FBMS-BGNLM", "SR-Operon", "MARS", "Lasso", "RandomForest", "ReLU-LBBNN", "GAM")
  gm_est <- numeric(length(m_real)); gm_lo <- gm_est; gm_hi <- gm_est; am_est <- gm_est
  for (j in seq_along(m_real)) {
    v <- db_r$test_rmse[db_r$method == m_real[j]]
    lv <- log(v); se_l <- sd(lv) / sqrt(length(lv)); tc <- qt(0.975, length(lv) - 1)
    gm_est[j] <- exp(mean(lv)); gm_lo[j] <- exp(mean(lv) - tc * se_l); gm_hi[j] <- exp(mean(lv) + tc * se_l)
    am_est[j] <- mean(v)
  }
  stars_b <- get_stars_glmm(glmm_pt[["kepler_real"]][["Test RMSE"]], m_real)
  x_b <- seq_along(m_real)
  plot(NA, xlim = c(0.4, length(m_real) + 0.6), ylim = log10(c(0.008, 18.0)), xaxt = "n", yaxt = "n",
       xlab = "", ylab = "Held-Out Test RMSE (AU, log10 scale)",
       main = "(b) Task 2: NASA Exoplanets (n = 939) Test Error", las = 1)
  axis(2, at = c(-2, -1, 0, 1), labels = c("0.01", "0.10", "1.00", "10.0"), las = 1)
  draw_grid_h(c(-2, -1, 0, 1)); draw_grid_v(x_b)
  draw_whiskers(x_b, log10(gm_lo), log10(gm_hi), lwd = 1.9, length = 0.035, col = COL_BLACK)
  segments(x_b, log10(gm_est), x_b, log10(am_est), lty = 3, col = COL_MID, lwd = 1.4)
  points(x_b, log10(gm_est), pch = 16, cex = 1.35, col = COL_BLACK)
  points(x_b, log10(am_est), pch = 5,  cex = 1.20, col = COL_DARK, lwd = 1.4)
  lbl_b <- ifelse(nzchar(stars_b), sprintf("%.3f%s", am_est, stars_b), sprintf("%.3f", am_est))
  text(x_b, pmax(log10(am_est), log10(gm_hi)), labels = lbl_b, pos = 3, offset = 0.45, cex = 0.74, font = 2, col = COL_BLACK)
  draw_angled_x_labels(x_b, m_real, y_offset_frac = 0.045, cex = 0.76)
  legend("topleft",
         legend = c("Geometric Mean (filled circles + 95% CI)", "Arithmetic Mean (open diamonds + GLMM sig.)"),
         pch = c(16, 5), lty = c(1, 3), col = c(COL_BLACK, COL_DARK), lwd = 1.7,
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.72)

  # Panel C: Friedman #1
  db_f <- task_dfs[["friedman_3layer"]]
  m_nl <- c("Symbolic-LBBNN", "FBMS-BGNLM", "MARS", "RandomForest", "Lasso", "SR-Operon", "GAM", "SR-PySR", "ReLU-LBBNN")
  ci_c <- extract_task_bin_ci(db_f, m_nl, c("support_recovery", "exact_func", "exact_strict"))
  stars_c <- get_stars_glmm(glmm_pt[["friedman_3layer"]][["Strict Exact Eq."]], m_nl)
  draw_grouped_ci_points(
    ci_c, methods = m_nl, ylim = c(-4, 134),
    main_title = "(c) Task 3: Friedman #1 Support & Equation Discovery",
    legend_labels = c("Exact Support (%)", "Functional Exact (%)", "Strict Exact (%)"),
    legend_pos = "top", horiz_leg = TRUE, cex_names = 0.76, sig_stars = stars_c, star_row = 3L
  )

  # Panel D: Student-t_nu UQ Calibration Across All 4 Tasks (100 seeds each)
  bm_ord <- c("kepler", "kepler_real", "friedman_3layer", "sindy_3d")
  bm_lbl <- c("Synthetic\nKepler", "NASA\nExoplanets", "Friedman #1\n(3-Layer)", "Multivariate\n3D SINDy")
  u_ord  <- uq_df[match(bm_ord, uq_df$benchmark), ]
  x_d    <- seq_len(4)
  plot(NA, xlim = c(0.5, 4.5), ylim = c(62, 108), xaxt = "n",
       xlab = "", ylab = "Empirical 95% Coverage (%)",
       main = expression(paste("(d) 100-Seed Held-Out Full-Cov VI UQ Calibration")), las = 1)
  draw_grid_h(seq(65, 100, by = 5)); draw_grid_v(x_d)
  abline(h = 95, lty = 2, col = COL_BLACK, lwd = 1.8)
  draw_padded_text(1.4, 95, "Nominal 95%", cex = 0.75, font = 2, col = COL_BLACK)

  draw_whiskers(x_d - 0.14, u_ord$pi95_cov_lo * 100, u_ord$pi95_cov_hi * 100, lwd = 2.0, col = COL_BLACK)
  points(x_d - 0.14, u_ord$pi95_cov * 100, pch = 16, cex = 1.45, col = COL_BLACK)
  text(x_d - 0.14, u_ord$pi95_cov_hi * 100 + 2.5, sprintf("%.1f%%", u_ord$pi95_cov * 100), cex = 0.78, font = 2, col = COL_BLACK)

  ok_m <- is.finite(u_ord$ci95_mean_cov)
  points(x_d[ok_m] + 0.14, u_ord$ci95_mean_cov[ok_m] * 100, pch = 17, cex = 1.35, col = COL_MID)
  text(x_d[ok_m] + 0.14, u_ord$ci95_mean_cov[ok_m] * 100 - 3.2, sprintf("%.1f%%", u_ord$ci95_mean_cov[ok_m] * 100), cex = 0.74, font = 2, col = COL_MID)

  ok_b <- is.finite(u_ord$beta_ci95_cov)
  points(x_d[ok_b] + 0.28, u_ord$beta_ci95_cov[ok_b] * 100, pch = 22, cex = 1.25, col = COL_DARK, bg = COL_WHITE, lwd = 1.5)

  axis(1, at = x_d, labels = bm_lbl, tick = FALSE, line = 0.6, cex.axis = 0.84)
  legend("bottomleft",
         legend = c("95% Predictive Interval (y*)", "95% Epistemic Mean CI (f_true)", expression(paste("95% ", beta, " Skip/Monomial CI"))),
         pch = c(16, 17, 22), col = c(COL_BLACK, COL_MID, COL_DARK), pt.bg = COL_WHITE,
         bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.70)
})

# ==============================================================================
# FIGURE 7 (fig7_glmm_contrasts): Beta GLMM Out-of-Sample R^2 & Joint Contrast Forest Plots
# ==============================================================================
draw_forest_panel <- function(df_list, lbls, xlab, main_title, xlim,
                              pch_vec = c(16, 17), lty_vec = c(1, 2),
                              col_vec = c(COL_BLACK, COL_MID),
                              leg_labels = NULL) {
  k <- length(lbls)
  y_pos <- rev(seq_len(k))
  y_top <- if (is.null(leg_labels)) k + 0.6 else k + 1.35
  plot(NA, xlim = xlim, ylim = c(0.4, y_top), yaxt = "n", xlab = xlab, ylab = "", main = main_title, las = 1)
  draw_grid_v(pretty(xlim)); abline(h = y_pos, col = COL_PALE, lty = 3); abline(v = 0, lty = 2, col = COL_DARK, lwd = 1.9)
  axis(2, at = y_pos, labels = lbls, las = 1, cex.axis = 0.82)

  n_ser <- length(df_list)
  offs  <- if (n_ser == 1L) 0 else c(0.16, -0.16)
  for (s in seq_len(n_ser)) {
    d_s <- df_list[[s]]
    for (j in seq_len(k)) {
      row_j <- d_s[d_s$method == lbls[j], , drop = FALSE]
      if (nrow(row_j) == 1L && is.finite(row_j$estimate)) {
        yy <- y_pos[j] + offs[s]
        if (abs(row_j$ci_hi - row_j$ci_lo) > 1e-6) {
          arrows(row_j$ci_lo, yy, row_j$ci_hi, yy, angle = 90, code = 3, length = 0.03, lwd = 1.7, lty = lty_vec[s], col = col_vec[s])
        }
        points(row_j$estimate, yy, pch = pch_vec[s], cex = 1.25, col = col_vec[s], bg = COL_WHITE)
      }
    }
  }
  if (!is.null(leg_labels)) {
    legend("top", legend = leg_labels, pch = pch_vec[seq_len(n_ser)],
           lty = lty_vec[seq_len(n_ser)], col = col_vec[seq_len(n_ser)], pt.bg = COL_WHITE,
           horiz = TRUE, bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.78)
  }
}

save_dual("fig7_glmm_contrasts", width = 12.6, height = 8.6, plot_fn = function() {
  par(mfrow = c(2, 2), cex.lab = 0.98, cex.main = 1.03)

  # Panel A: Tasks 1 & 2 (Synthetic Kepler + NASA Exoplanets) Beta GLMM R^2
  par(mar = c(4.5, 9.6, 3.4, 1.4))
  d1 <- glmm_pt[["kepler"]][["Out-of-Sample $R^2$"]]
  d1 <- d1[!d1$is_ref, ]
  d2 <- glmm_pt[["kepler_real"]][["Out-of-Sample $R^2$"]]
  d2 <- d2[!d2$is_ref, ]
  ord_a <- d2$method[order(d2$estimate)]
  xr12 <- range(c(0, d1$ci_lo, d1$ci_hi, d2$ci_lo, d2$ci_hi))
  pad12 <- max(0.15, 0.08 * diff(xr12))
  draw_forest_panel(
    list(d1, d2), lbls = ord_a,
    xlab = expression(paste("Beta GLMM ", italic(R)^2, " Log-Odds ", Delta*hat(eta)[m], " (95% CI vs. Ref.)")),
    main_title = expression(paste("(a) Tasks 1 & 2 (Kepler): Out-of-Sample ", italic(R)^2, " (Beta GLMM)")),
    xlim = c(xr12[1] - pad12, xr12[2] + pad12),
    pch_vec = c(16, 17), lty_vec = c(1, 2), col_vec = c(COL_MID, COL_BLACK),
    leg_labels = c("Synthetic Kepler (p = 10)", "NASA Exoplanets (n = 939)")
  )

  # Panel B: Task 3 (Friedman #1) Beta GLMM R^2
  par(mar = c(4.5, 9.6, 3.4, 1.4))
  d3 <- glmm_pt[["friedman_3layer"]][["Out-of-Sample $R^2$"]]
  d3 <- d3[!d3$is_ref, ]; d3 <- d3[order(d3$estimate), ]
  xr3 <- range(c(0, d3$ci_lo, d3$ci_hi)); pad3 <- max(0.10, 0.08 * diff(xr3))
  draw_forest_panel(
    list(d3), lbls = d3$method,
    xlab = expression(paste("Beta GLMM ", italic(R)^2, " Log-Odds ", Delta*hat(eta)[m], " (95% CI vs. Ref.)")),
    main_title = expression(paste("(b) Task 3 (Friedman #1): Out-of-Sample ", italic(R)^2, " (Beta GLMM)")),
    xlim = c(xr3[1] - pad3, xr3[2] + pad3), col_vec = COL_BLACK
  )

  # Panel C: Task 4 (3D SINDy) Beta GLMM R^2
  par(mar = c(4.5, 9.6, 3.4, 1.4))
  d4 <- glmm_pt[["sindy_3d"]][["Out-of-Sample $R^2$"]]
  d4 <- d4[!d4$is_ref, ]; d4 <- d4[order(d4$estimate), ]
  xr4 <- range(c(0, d4$ci_lo, d4$ci_hi)); pad4 <- max(0.10, 0.08 * diff(xr4))
  draw_forest_panel(
    list(d4), lbls = d4$method,
    xlab = expression(paste("Beta GLMM ", italic(R)^2, " Log-Odds ", Delta*hat(eta)[m], " (95% CI vs. Ref.)")),
    main_title = expression(paste("(c) Task 4 (3D SINDy): Out-of-Sample ", italic(R)^2, " (Beta GLMM)")),
    xlim = c(xr4[1] - pad4, xr4[2] + pad4), col_vec = COL_BLACK
  )

  # Panel D: Balanced 4-Task x 9-Method Joint Hierarchical GLMM (N = 3,600)
  par(mar = c(4.5, 9.6, 5.0, 1.4))
  dj_r2   <- joint_fe[joint_fe$metric == "test_r2" & !joint_fe$is_ref, ]
  dj_goal <- joint_fe[joint_fe$metric == "exact_strict" & !joint_fe$is_ref, ]
  dj_r2   <- dj_r2[order(dj_r2$estimate), ]
  lbl_d   <- dj_r2$method
  k_d     <- length(lbl_d); y_d <- rev(seq_len(k_d))
  max_r2  <- max(abs(c(1.0, dj_r2$ci_lo, dj_r2$ci_hi)))
  max_gl  <- max(abs(c(1.0, dj_goal$ci_lo, dj_goal$ci_hi)))
  lo_scale <- max(1.0, max_gl / max_r2)

  xr_bot <- range(c(-0.5, 0.25, dj_r2$ci_lo, dj_r2$ci_hi, dj_goal$ci_lo / lo_scale, dj_goal$ci_hi / lo_scale))
  pad_d  <- 0.08 * diff(xr_bot); xr_bot <- c(xr_bot[1] - pad_d, xr_bot[2] + pad_d)
  plot(NA, xlim = xr_bot, ylim = c(0.45, k_d + 1.70), yaxt = "n",
       xlab = expression(paste("Joint Beta ", italic(R)^2, " Log-Odds ", Delta*hat(eta)[m], " (95% CI, filled circles)")),
       ylab = "", main = "", las = 1)
  draw_grid_v(pretty(xr_bot)); abline(h = y_d, col = COL_PALE, lty = 3); abline(v = 0, lty = 2, col = COL_DARK, lwd = 1.9)
  axis(2, at = y_d, labels = lbl_d, las = 1, cex.axis = 0.80)
  top_ticks <- pretty(xr_bot * lo_scale)
  axis(3, at = top_ticks / lo_scale, labels = top_ticks, cex.axis = 0.80, mgp = c(1.6, 0.38, 0))
  mtext(expression(paste("Strict Exact Discovery Log-Odds ", Delta*hat(eta)[m], " (open squares, top axis)")),
        side = 3, line = 1.45, cex = 0.72, col = COL_DARK)
  title(main = "(d) Balanced Joint GLMM (4 Tasks x 9 Methods, N = 3,600)", line = 3.45, cex.main = 1.03)

  for (j in seq_len(k_d)) {
    r1 <- dj_r2[dj_r2$method == lbl_d[j], ]
    r2 <- dj_goal[dj_goal$method == lbl_d[j], ]
    arrows(r1$ci_lo, y_d[j] + 0.16, r1$ci_hi, y_d[j] + 0.16, angle = 90, code = 3, length = 0.025, lwd = 1.8, lty = 1, col = COL_BLACK)
    points(r1$estimate, y_d[j] + 0.16, pch = 16, cex = 1.20, col = COL_BLACK)
    est2 <- r2$estimate / lo_scale; lo2 <- r2$ci_lo / lo_scale; hi2 <- r2$ci_hi / lo_scale
    arrows(lo2, y_d[j] - 0.16, hi2, y_d[j] - 0.16, angle = 90, code = 3, length = 0.025, lwd = 1.6, lty = 2, col = COL_MID)
    points(est2, y_d[j] - 0.16, pch = 22, cex = 1.15, col = COL_BLACK, bg = COL_WHITE, lwd = 1.3)
  }
  legend("top",
         legend = expression(paste("Beta ", italic(R)^2, " Log-Odds (bottom axis)"), "Strict Exact Log-Odds (top axis)"),
         pch = c(16, 22), lty = c(1, 2), col = c(COL_BLACK, COL_MID), pt.bg = COL_WHITE,
         horiz = TRUE, bty = "o", bg = COL_WHITE, box.col = COL_LIGHT, cex = 0.74)
})

cat("All 7 strictly monochrome continuous paper figures generated in ", out_dir, "\n", sep = "")
