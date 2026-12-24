# ==============================================================================
# tests_current/stage2_cache_helpers.R
# Bit-exact atomic serialization and reconstruction of Stage II-a pruned &
# Farey-snapped LBBNN models (M* <= M_MPM) prior to Stage II-b post-training.
# ==============================================================================

extract_layer_tensors_for_pt <- function(layer) {
  out <- list(
    alpha_active_path = layer$alpha_active_path$detach()$clone()$cpu()
  )
  if (!is.null(layer$weight_grad_mask)) {
    out$weight_grad_mask <- layer$weight_grad_mask$detach()$clone()$cpu()
  }
  if (!is.null(layer$bias_grad_mask)) {
    out$bias_grad_mask <- layer$bias_grad_mask$detach()$clone()$cpu()
  }
  if (!is.null(layer$lambda_grad_mask)) {
    out$lambda_grad_mask <- layer$lambda_grad_mask$detach()$clone()$cpu()
  }
  out
}

extract_layer_r_meta <- function(layer) {
  list(
    snapped_rationals = if (!is.null(layer$snapped_rationals)) layer$snapped_rationals else list(),
    bias_active = if (!is.null(layer$bias_active)) as.logical(layer$bias_active) else rep(TRUE, as.integer(layer$out_features)),
    debias_mode = isTRUE(layer$debias_mode),
    deterministic_mpm = isTRUE(layer$deterministic_mpm)
  )
}

restore_layer_from_pt_and_meta <- function(layer, pt_layer, r_meta) {
  torch::with_no_grad({
    if (!is.null(pt_layer$alpha_active_path)) {
      layer$alpha_active_path$copy_(pt_layer$alpha_active_path$to(device = layer$alpha_active_path$device))
    }
    if (!is.null(pt_layer$weight_grad_mask) && !is.null(layer$weight_grad_mask)) {
      layer$weight_grad_mask$copy_(pt_layer$weight_grad_mask$to(device = layer$weight_grad_mask$device))
    }
    if (!is.null(pt_layer$bias_grad_mask) && !is.null(layer$bias_grad_mask)) {
      layer$bias_grad_mask$copy_(pt_layer$bias_grad_mask$to(device = layer$bias_grad_mask$device))
    }
    if (!is.null(pt_layer$lambda_grad_mask) && !is.null(layer$lambda_grad_mask)) {
      layer$lambda_grad_mask$copy_(pt_layer$lambda_grad_mask$to(device = layer$lambda_grad_mask$device))
    }
  })
  layer$snapped_rationals <- if (!is.null(r_meta$snapped_rationals)) r_meta$snapped_rationals else list()
  if (!is.null(r_meta$bias_active)) {
    layer$bias_active <- as.logical(r_meta$bias_active)
  }
  layer$debias_mode <- isTRUE(r_meta$debias_mode)
  layer$deterministic_mpm <- isTRUE(r_meta$deterministic_mpm)
  invisible(NULL)
}

save_stage2a_model <- function(model, model_pt_path, meta_rds_path, meta_list) {
  dir.create(dirname(model_pt_path), recursive = TRUE, showWarnings = FALSE)
  dir.create(dirname(meta_rds_path), recursive = TRUE, showWarnings = FALSE)

  sd <- lapply(model$state_dict(), function(x) x$detach()$clone()$cpu())
  pt_bundle <- list(
    state_dict = sd,
    layers = lapply(model$layers$children, extract_layer_tensors_for_pt),
    out_layer = extract_layer_tensors_for_pt(model$out_layer)
  )

  meta_full <- c(
    meta_list,
    list(
      layer_r_meta = lapply(model$layers$children, extract_layer_r_meta),
      out_r_meta = extract_layer_r_meta(model$out_layer),
      raw_state = model$raw_state,
      readout_posterior = model$readout_posterior
    )
  )

  pid <- Sys.getpid()
  tmp_pt <- paste0(model_pt_path, ".tmp.", pid)
  tmp_rds <- paste0(meta_rds_path, ".tmp.", pid)

  torch::torch_save(pt_bundle, tmp_pt)
  if (!isTRUE(file.rename(tmp_pt, model_pt_path))) {
    file.copy(tmp_pt, model_pt_path, overwrite = TRUE)
    unlink(tmp_pt)
  }

  saveRDS(meta_full, tmp_rds)
  if (!isTRUE(file.rename(tmp_rds, meta_rds_path))) {
    file.copy(tmp_rds, meta_rds_path, overwrite = TRUE)
    unlink(tmp_rds)
  }

  invisible(list(model_pt_path = model_pt_path, meta_rds_path = meta_rds_path))
}

load_stage2a_model <- function(model_pt_path, meta_rds_path) {
  meta <- readRDS(meta_rds_path)
  pt <- torch::torch_load(model_pt_path)

  spec <- get_c0_benchmark_spec(
    benchmark = meta$benchmark,
    seed = meta$seed,
    std_val = if (!is.null(meta$std_val)) meta$std_val else 5.0
  )
  model <- spec$model_factory()

  torch::with_no_grad({
    model$load_state_dict(pt$state_dict)
    for (i in seq_along(model$layers$children)) {
      restore_layer_from_pt_and_meta(
        model$layers$children[[i]],
        pt$layers[[i]],
        meta$layer_r_meta[[i]]
      )
    }
    restore_layer_from_pt_and_meta(
      model$out_layer,
      pt$out_layer,
      meta$out_r_meta
    )
  })
  model$raw_state <- meta$raw_state
  model$readout_posterior <- meta$readout_posterior
  model$conditional_posterior <- NULL
  model$fullcov_vi_posterior <- NULL
  model$eval()

  list(model = model, meta = meta)
}
