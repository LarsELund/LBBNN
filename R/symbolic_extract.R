#' @title Format Numeric Value or Rational Label
#' @keywords internal
fmt_num <- function(x, digits = 3, rational_label = NULL) {
  if (!is.null(rational_label) && nzchar(rational_label)) {
    if (grepl("/", rational_label, fixed = TRUE)) {
      return(paste0("(", rational_label, ")"))
    }
    return(rational_label)
  }
  if (abs(x - round(x)) < 1e-6) {
    return(as.character(as.integer(round(x))))
  }
  as.character(round(x, digits))
}

#' @title Format LaTeX Exponent or Coefficient
#' @keywords internal
fmt_latex_exp <- function(x, digits = 3, rational_label = NULL) {
  if (!is.null(rational_label) && nzchar(rational_label)) {
    return(rational_label)
  }
  if (abs(x - round(x)) < 1e-6) {
    return(as.character(as.integer(round(x))))
  }
  as.character(round(x, digits))
}

#' @title Format Variable Name for LaTeX
#' @keywords internal
var_to_latex <- function(v) {
  if (grepl("^([a-zA-Z]+)_?([0-9]+)$", v)) {
    sub("^([a-zA-Z]+)_?([0-9]+)$", "\\1_{\\2}", v)
  } else {
    gsub("_", "\\_", v, fixed = TRUE)
  }
}

#' @title Extract Closed-Form Symbolic Expression from Active MPM Paths
#' @description
#' Performs a bottom-up symbolic traversal across all active paths of a trained
#' Neuro-Symbolic \code{\link{lbbnn_net}} model:
#' \enumerate{
#'   \item Collapses \eqn{\exp(b + \sum_j w_j \log(x_j))} directly into canonical
#'     monomial form \code{C * x1^(w1) * x2^(w2)}.
#'   \item Collapses \code{"logic_and"} and \code{"logic_or"} neurons into
#'     canonical Boolean clauses \code{(x1 & !x2 & x4)}.
#'   \item Collapses linear combinations of identical symbolic basis terms.
#' }
#' @param model A trained \code{\link{lbbnn_net}} object.
#' @param var_names Optional character vector of length \eqn{p} giving input
#'   variable names. Defaults to \code{c("x1", "x2", ..., "xp")}.
#' @param digits Integer number of decimal places for floating-point constants
#'   (default \code{3}).
#' @param simplify Logical, whether to combine like symbolic basis terms and
#'   simplify unit coefficients / zero intercepts (default \code{TRUE}).
#' @param zero_tol Numeric threshold below which linear coefficients are dropped
#'   (default \code{1e-4}).
#' @return An S3 object of class \code{"lbbnn_symbolic"} containing:
#'   \describe{
#'     \item{\code{formula_str}}{Human-readable symbolic equation string.}
#'     \item{\code{latex}}{Formatted LaTeX equation string.}
#'     \item{\code{r_expr}}{Evaluable R \code{expression} object.}
#'     \item{\code{active_paths_df}}{Data frame of all surviving active edges,
#'       operator types, inclusion probabilities \eqn{\alpha_{i,j}}, raw
#'       variational weights, and debiased/snapped weights.}
#'     \item{\code{basis_terms}}{Named numeric vector of simplified basis terms
#'       and their coefficients.}
#'   }
#' @export
extract_symbolic_mpm <- function(model,
                                 var_names = NULL,
                                 digits = 3,
                                 simplify = TRUE,
                                 zero_tol = 1e-4) {
  p <- as.integer(model$sizes[1])
  if (is.null(var_names)) {
    var_names <- paste0("x", seq_len(p))
  } else if (length(var_names) != p) {
    stop(sprintf("var_names must have length %d (matching model$sizes[1]).", p))
  }
  latex_vars <- vapply(var_names, var_to_latex, character(1))

  if (!isTRUE(model$computed_paths)) {
    if (isTRUE(model$input_skip)) {
      model$compute_paths_input_skip()
    } else {
      model$compute_paths()
    }
  }

  n_hid <- length(model$layers$children)
  edge_rows <- list()

  # Helper to get raw & debiased weights if stored by train_symbolic_lbbnn
  get_w_raw <- function(l_idx, r, c, is_out = FALSE) {
    if (!is.null(model$raw_state)) {
      if (is_out) return(model$raw_state$out_layer$weight_mean[r, c])
      return(model$raw_state$layers[[l_idx]]$weight_mean[r, c])
    }
    if (is_out) return(as.numeric(model$out_layer$weight_mean[r, c]$cpu()))
    as.numeric(model$layers$children[[l_idx]]$weight_mean[r, c]$cpu())
  }
  get_w_deb <- function(l_idx, r, c, is_out = FALSE) {
    if (!is.null(model$debiased_state)) {
      if (is_out) return(model$debiased_state$out_layer$weight_mean[r, c])
      return(model$debiased_state$layers[[l_idx]]$weight_mean[r, c])
    }
    if (is_out) return(as.numeric(model$out_layer$weight_mean[r, c]$cpu()))
    as.numeric(model$layers$children[[l_idx]]$weight_mean[r, c]$cpu())
  }

  # Represent each input node
  input_nodes <- vector("list", p)
  for (j in seq_len(p)) {
    input_nodes[[j]] <- list(
      type = "input",
      var_idx = j,
      r_str = var_names[j],
      latex_str = latex_vars[j],
      scale = 1.0
    )
  }

  prev_nodes <- input_nodes

  # Traverse hidden layers l = 1, ..., n_hid
  for (l_idx in seq_len(n_hid)) {
    l <- model$layers$children[[l_idx]]
    d_out <- as.integer(l$out_features)
    d_in <- as.integer(l$in_features)
    act_mat <- as.matrix(l$alpha_active_path$detach()$cpu())
    probs_mat <- as.matrix(torch::torch_sigmoid(l$lambda_l$detach())$cpu())
    if (!is.null(l$lambda_grad_mask)) {
      probs_mat <- probs_mat * as.matrix(l$lambda_grad_mask$detach()$cpu())
    }
    w_mat <- as.matrix(l$weight_mean$detach()$cpu())
    b_vec <- as.numeric(l$bias_mean$detach()$cpu())
    act_vec <- if (!is.null(l$act_vec)) l$act_vec else rep("relu", d_out)

    # Combined incoming node list (previous layer nodes + optional input-skip nodes)
    in_nodes <- if (l_idx == 1L || !isTRUE(model$input_skip)) {
      prev_nodes
    } else {
      c(prev_nodes, input_nodes)
    }

    curr_nodes <- vector("list", d_out)
    for (r in seq_len(d_out)) {
      op_name <- act_vec[r]
      active_cols <- which(act_mat[r, ] > 0.5)
      if (length(active_cols) == 0L) {
        curr_nodes[[r]] <- list(type = "zero", r_str = "0", latex_str = "0", scale = 0.0)
        next
      }

      # Record active edges in active_paths_df
      for (c_in in active_cols) {
        from_lbl <- if (l_idx == 1L) {
          var_names[c_in]
        } else if (isTRUE(model$input_skip) && c_in > length(prev_nodes)) {
          paste0("skip:", var_names[c_in - length(prev_nodes)])
        } else {
          paste0("L", l_idx - 1L, "_N", c_in)
        }
        snap_key <- paste0(r, "_", c_in)
        rat_lbl <- if (!is.null(l$snapped_rationals) && !is.null(l$snapped_rationals[[snap_key]])) {
          l$snapped_rationals[[snap_key]]$q_label
        } else {
          ""
        }
        edge_rows[[length(edge_rows) + 1L]] <- data.frame(
          layer = paste0("L", l_idx),
          from_node = from_lbl,
          to_node = paste0("L", l_idx, "_N", r),
          operator = op_name,
          alpha = probs_mat[r, c_in],
          weight_raw = get_w_raw(l_idx, r, c_in, FALSE),
          weight_debiased = get_w_deb(l_idx, r, c_in, FALSE),
          weight_snapped = w_mat[r, c_in],
          rational_str = rat_lbl,
          stringsAsFactors = FALSE
        )
      }

      if (op_name == "clog") {
        c_in <- active_cols[1]
        src <- in_nodes[[c_in]]
        curr_nodes[[r]] <- list(
          type = "clog",
          var_idx = src$var_idx,
          var_r = src$r_str,
          var_latex = src$latex_str,
          r_str = paste0("log(", src$r_str, ")"),
          latex_str = paste0("\\log(", src$latex_str, ")"),
          scale = 1.0
        )

      } else if (op_name %in% c("logic_and", "logic_or")) {
        # Sort active columns by underlying variable index for canonical ordering
        var_indices <- vapply(active_cols, function(ci) {
          nd <- in_nodes[[ci]]
          if (!is.null(nd$var_idx)) nd$var_idx else ci
        }, integer(1))
        ord <- order(var_indices)
        active_cols_sorted <- active_cols[ord]

        lits_r <- character(length(active_cols_sorted))
        lits_tex <- character(length(active_cols_sorted))
        for (k in seq_along(active_cols_sorted)) {
          ci <- active_cols_sorted[k]
          src <- in_nodes[[ci]]
          w_val <- w_mat[r, ci]
          if (w_val >= 0) {
            lits_r[k] <- src$r_str
            lits_tex[k] <- src$latex_str
          } else {
            lits_r[k] <- paste0("!", src$r_str)
            lits_tex[k] <- paste0("\\neg ", src$latex_str)
          }
        }
        join_r <- if (op_name == "logic_and") " & " else " | "
        join_tex <- if (op_name == "logic_and") " \\land " else " \\lor "
        curr_nodes[[r]] <- list(
          type = op_name,
          r_str = paste0("(", paste(lits_r, collapse = join_r), ")"),
          latex_str = paste0("\\left(", paste(lits_tex, collapse = join_tex), "\\right)"),
          scale = 1.0
        )

      } else if (op_name == "exp") {
        # Separate incoming clog/log terms from general terms
        log_terms <- list()
        other_r <- character(0)
        other_tex <- character(0)

        for (ci in active_cols) {
          src <- in_nodes[[ci]]
          if (identical(src$type, "zero")) next
          w_val <- w_mat[r, ci]
          if (abs(w_val) < zero_tol) next
          snap_key <- paste0(r, "_", ci)
          rat_lbl <- if (!is.null(l$snapped_rationals) && !is.null(l$snapped_rationals[[snap_key]])) {
            l$snapped_rationals[[snap_key]]$q_label
          } else {
            NULL
          }

          if (src$type %in% c("clog", "log_var")) {
            v_r <- src$var_r
            if (is.null(log_terms[[v_r]])) {
              log_terms[[v_r]] <- list(
                var_r = v_r,
                var_latex = src$var_latex,
                var_idx = src$var_idx,
                w = w_val,
                rat_lbl = rat_lbl
              )
            } else {
              log_terms[[v_r]]$w <- log_terms[[v_r]]$w + w_val
              log_terms[[v_r]]$rat_lbl <- NULL
            }
          } else {
            w_s <- fmt_num(w_val, digits = digits, rational_label = rat_lbl)
            other_r <- c(other_r, paste0(w_s, " * ", src$r_str))
            other_tex <- c(other_tex, paste0(fmt_latex_exp(w_val, digits, rat_lbl), " ", src$latex_str))
          }
        }

        c_mult <- exp(b_vec[r])
        monomial_r <- character(0)
        monomial_tex <- character(0)
        if (length(log_terms) > 0L) {
          # Order by variable index
          v_idxs <- vapply(log_terms, function(lt) lt$var_idx, integer(1))
          log_terms <- log_terms[order(v_idxs)]
          for (lt in log_terms) {
            if (abs(lt$w) < zero_tol) next
            if (abs(lt$w - 1.0) < 1e-6) {
              monomial_r <- c(monomial_r, lt$var_r)
              monomial_tex <- c(monomial_tex, lt$var_latex)
            } else {
              exp_r <- fmt_num(lt$w, digits = digits, rational_label = lt$rat_lbl)
              exp_tex <- fmt_latex_exp(lt$w, digits = digits, rational_label = lt$rat_lbl)
              monomial_r <- c(monomial_r, paste0(lt$var_r, "^", exp_r))
              monomial_tex <- c(monomial_tex, paste0(lt$var_latex, "^{", exp_tex, "}"))
            }
          }
        }

        if (length(other_r) > 0L) {
          monomial_r <- c(monomial_r, paste0("exp(", paste(other_r, collapse = " + "), ")"))
          monomial_tex <- c(monomial_tex, paste0("\\exp\\left(", paste(other_tex, collapse = " + "), "\\right)"))
        }

        if (length(monomial_r) == 0L) {
          curr_nodes[[r]] <- list(type = "const", r_str = "1", latex_str = "1", scale = c_mult)
        } else {
          curr_nodes[[r]] <- list(
            type = "monomial",
            r_str = paste(monomial_r, collapse = " * "),
            latex_str = paste(monomial_tex, collapse = " "),
            scale = c_mult
          )
        }

      } else {
        # General unary operator (id, linear, log, sqrt, inv, square, sin, cos)
        lin_r <- character(0)
        lin_tex <- character(0)
        for (ci in active_cols) {
          src <- in_nodes[[ci]]
          if (identical(src$type, "zero")) next
          w_eff <- w_mat[r, ci] * (if (!is.null(src$scale)) src$scale else 1.0)
          if (abs(w_eff) < zero_tol) next
          snap_key <- paste0(r, "_", ci)
          rat_lbl_u <- if (!is.null(l$snapped_rationals) && !is.null(l$snapped_rationals[[snap_key]]) &&
                           abs((if (!is.null(src$scale)) src$scale else 1.0) - 1.0) < 1e-6) {
            l$snapped_rationals[[snap_key]]$q_label
          } else {
            NULL
          }
          if (!is.null(rat_lbl_u) && nzchar(rat_lbl_u)) {
            rat_tex_u <- gsub("pi", "\\pi", rat_lbl_u, fixed = TRUE)
            rat_tex_u <- gsub("*", " ", rat_tex_u, fixed = TRUE)
            if (rat_lbl_u == "1") {
              lin_r <- c(lin_r, src$r_str)
              lin_tex <- c(lin_tex, src$latex_str)
            } else if (rat_lbl_u == "-1") {
              lin_r <- c(lin_r, paste0("-", src$r_str))
              lin_tex <- c(lin_tex, paste0("-", src$latex_str))
            } else {
              lin_r <- c(lin_r, paste0(rat_lbl_u, " * ", src$r_str))
              lin_tex <- c(lin_tex, paste0(rat_tex_u, " ", src$latex_str))
            }
          } else if (abs(w_eff - 1.0) < 1e-5) {
            lin_r <- c(lin_r, src$r_str)
            lin_tex <- c(lin_tex, src$latex_str)
          } else if (abs(w_eff + 1.0) < 1e-5) {
            lin_r <- c(lin_r, paste0("-", src$r_str))
            lin_tex <- c(lin_tex, paste0("-", src$latex_str))
          } else if (abs(w_eff - pi) < 1e-3) {
            lin_r <- c(lin_r, paste0("pi * ", src$r_str))
            lin_tex <- c(lin_tex, paste0("\\pi ", src$latex_str))
          } else if (abs(w_eff + pi) < 1e-3) {
            lin_r <- c(lin_r, paste0("-pi * ", src$r_str))
            lin_tex <- c(lin_tex, paste0("-\\pi ", src$latex_str))
          } else {
            lin_r <- c(lin_r, paste0(round(w_eff, digits), " * ", src$r_str))
            lin_tex <- c(lin_tex, paste0(round(w_eff, digits), " ", src$latex_str))
          }
        }
        if (abs(b_vec[r]) >= zero_tol) {
          lin_r <- c(lin_r, as.character(round(b_vec[r], digits)))
          lin_tex <- c(lin_tex, as.character(round(b_vec[r], digits)))
        }
        if (length(lin_r) == 0L) {
          curr_nodes[[r]] <- list(type = "zero", r_str = "0", latex_str = "0", scale = 0.0)
        } else {
          inner_r <- paste(lin_r, collapse = " + ")
          inner_tex <- paste(lin_tex, collapse = " + ")
          if (op_name %in% c("id", "linear")) {
            if (length(lin_r) > 1L) {
              inner_r <- paste0("(", inner_r, ")")
              inner_tex <- paste0("\\left(", inner_tex, "\\right)")
            }
            curr_nodes[[r]] <- list(type = "linear", r_str = inner_r, latex_str = inner_tex, scale = 1.0)
          } else {
            op_spec <- get_symbolic_op(op_name)
            curr_nodes[[r]] <- list(
              type = op_name,
              r_str = op_spec$sym_str(inner_r),
              latex_str = op_spec$latex_str(inner_tex),
              scale = 1.0
            )
          }
        }
      }
    }
    prev_nodes <- curr_nodes
  }

  # Output Layer Aggregation & Simplification (supports univariate & multivariate q >= 1)
  out_l <- model$out_layer
  act_out <- as.matrix(out_l$alpha_active_path$detach()$cpu())
  probs_out <- as.matrix(torch::torch_sigmoid(out_l$lambda_l$detach())$cpu())
  w_out <- as.matrix(out_l$weight_mean$detach()$cpu())
  b_out_vec <- as.numeric(out_l$bias_mean$detach()$cpu())
  q_out <- nrow(w_out)

  out_in_nodes <- if (isTRUE(model$input_skip) && n_hid >= 1L) {
    c(prev_nodes, input_nodes)
  } else {
    prev_nodes
  }

  eq_list <- vector("list", q_out)
  formulas_vec <- character(q_out)
  latex_vec <- character(q_out)

  for (r_out in seq_len(q_out)) {
    active_out_cols <- which(act_out[r_out, ] > 0.5)
    basis_env <- list()
    intercept <- b_out_vec[r_out]
    y_lbl <- if (q_out == 1L) "y" else paste0("y", r_out)

    for (co in active_out_cols) {
      from_lbl <- if (isTRUE(model$input_skip) && co > length(prev_nodes)) {
        paste0("skip:", var_names[co - length(prev_nodes)])
      } else {
        paste0("L", n_hid, "_N", co)
      }
      snap_key <- paste0(r_out, "_", co)
      rat_lbl <- if (!is.null(out_l$snapped_rationals) && !is.null(out_l$snapped_rationals[[snap_key]])) {
        out_l$snapped_rationals[[snap_key]]$q_label
      } else {
        ""
      }
      edge_rows[[length(edge_rows) + 1L]] <- data.frame(
        layer = "Output",
        from_node = from_lbl,
        to_node = y_lbl,
        operator = "linear",
        alpha = probs_out[r_out, co],
        weight_raw = get_w_raw(n_hid + 1L, r_out, co, TRUE),
        weight_debiased = get_w_deb(n_hid + 1L, r_out, co, TRUE),
        weight_snapped = w_out[r_out, co],
        rational_str = rat_lbl,
        stringsAsFactors = FALSE
      )

      src <- out_in_nodes[[co]]
      if (is.null(src) || identical(src$type, "zero")) next
      sc <- if (!is.null(src$scale)) src$scale else 1.0
      coef_val <- w_out[r_out, co] * sc
      if (abs(coef_val) < zero_tol) next

      if (identical(src$type, "const")) {
        intercept <- intercept + coef_val
      } else {
        b_key <- src$r_str
        if (is.null(basis_env[[b_key]])) {
          basis_env[[b_key]] <- list(
            coef = coef_val,
            r_str = src$r_str,
            latex_str = src$latex_str
          )
        } else {
          basis_env[[b_key]]$coef <- basis_env[[b_key]]$coef + coef_val
        }
      }
    }

    terms_r <- character(0)
    terms_tex <- character(0)
    basis_vec <- numeric(0)

    if (abs(intercept) >= zero_tol) {
      c0_str <- fmt_num(intercept, digits = digits)
      terms_r <- c(terms_r, c0_str)
      terms_tex <- c(terms_tex, c0_str)
      basis_vec["(Intercept)"] <- intercept
    }

    for (b_key in names(basis_env)) {
      item <- basis_env[[b_key]]
      cf <- item$coef
      if (abs(cf) < zero_tol) next
      basis_vec[b_key] <- cf

      if (isTRUE(simplify) && abs(cf - 1.0) < 1e-4) {
        terms_r <- c(terms_r, item$r_str)
        terms_tex <- c(terms_tex, item$latex_str)
      } else if (isTRUE(simplify) && abs(cf + 1.0) < 1e-4) {
        terms_r <- c(terms_r, paste0("-1 * ", item$r_str))
        terms_tex <- c(terms_tex, paste0("-", item$latex_str))
      } else {
        cf_str <- fmt_num(cf, digits = digits)
        terms_r <- c(terms_r, paste0(cf_str, " * ", item$r_str))
        terms_tex <- c(terms_tex, paste0(cf_str, " ", item$latex_str))
      }
    }

    if (length(terms_r) == 0L) {
      f_str <- "0"
      l_str <- "0"
    } else {
      f_str <- paste(terms_r, collapse = " + ")
      f_str <- gsub("\\+ -", "- ", f_str)
      l_str <- paste(terms_tex, collapse = " + ")
      l_str <- gsub("\\+ -", "- ", l_str)
    }

    formulas_vec[r_out] <- f_str
    latex_vec[r_out] <- l_str
    eq_list[[r_out]] <- list(
      formula_str = f_str,
      latex = l_str,
      r_expr = parse(text = f_str),
      basis_terms = basis_vec
    )
  }

  active_paths_df <- if (length(edge_rows) > 0L) {
    do.call(rbind, edge_rows)
  } else {
    data.frame(
      layer = character(0), from_node = character(0), to_node = character(0),
      operator = character(0), alpha = numeric(0), weight_raw = numeric(0),
      weight_debiased = numeric(0), weight_snapped = numeric(0),
      rational_str = character(0), stringsAsFactors = FALSE
    )
  }

  if (q_out == 1L) {
    res <- list(
      formula_str = formulas_vec[1],
      latex = latex_vec[1],
      r_expr = eq_list[[1]]$r_expr,
      active_paths_df = active_paths_df,
      basis_terms = eq_list[[1]]$basis_terms,
      var_names = var_names,
      readout_posterior = model$readout_posterior
    )
  } else {
    names(formulas_vec) <- paste0("y", seq_len(q_out))
    names(latex_vec) <- paste0("y", seq_len(q_out))
    names(eq_list) <- paste0("y", seq_len(q_out))
    res <- list(
      formula_str = formulas_vec,
      latex = latex_vec,
      equations = eq_list,
      r_expr = lapply(eq_list, function(eq) eq$r_expr),
      active_paths_df = active_paths_df,
      basis_terms = lapply(eq_list, function(eq) eq$basis_terms),
      var_names = var_names,
      readout_posterior = model$readout_posterior
    )
  }
  class(res) <- "lbbnn_symbolic"
  res
}

#' @title Print Method for Extracted Symbolic LBBNN Objects
#' @param x An object of class \code{"lbbnn_symbolic"}.
#' @param ... Further arguments passed to or from other methods.
#' @export
print.lbbnn_symbolic <- function(x, ...) {
  cat("Neuro-Symbolic LBBNN Median Probability Model (MPM)\n")
  cat("===================================================\n")
  if (length(x$formula_str) == 1L) {
    cat("Formula: ", x$formula_str, "\n")
    cat("LaTeX:   $", x$latex, "$\n", sep = "")
  } else {
    for (k in seq_along(x$formula_str)) {
      cat(sprintf("Eq %d (%s): %s\n", k, names(x$formula_str)[k], x$formula_str[k]))
    }
  }
  cat("Active Edges:", nrow(x$active_paths_df), "\n")
  invisible(x)
}

#' @keywords internal
extract_balanced_call_args <- function(s, fn_name = "sin") {
  if (is.na(s) || !nzchar(s)) return(character(0))
  pat <- paste0("\\b", fn_name, "\\(")
  m <- gregexpr(pat, s, perl = TRUE)[[1]]
  if (length(m) == 1L && m[1] == -1L) return(character(0))
  lens <- attr(m, "match.length")
  chars <- strsplit(s, "", fixed = TRUE)[[1]]
  n <- length(chars)
  out <- character(0)
  for (idx in seq_along(m)) {
    start_inner <- m[idx] + lens[idx]
    depth <- 1L
    k <- start_inner
    while (k <= n && depth > 0L) {
      if (chars[k] == "(") depth <- depth + 1L
      else if (chars[k] == ")") depth <- depth - 1L
      k <- k + 1L
    }
    if (depth == 0L) {
      out <- c(out, substr(s, start_inner, k - 2L))
    }
  }
  out
}

#' @keywords internal
extract_balanced_squared_bases <- function(s) {
  if (is.na(s) || !nzchar(s)) return(character(0))
  m <- gregexpr("\\)\\^2(?![0-9.])", s, perl = TRUE)[[1]]
  chars <- strsplit(s, "", fixed = TRUE)[[1]]
  out <- character(0)
  if (!(length(m) == 1L && m[1] == -1L)) {
    for (pos_close in m) {
      depth <- 1L
      k <- pos_close - 1L
      while (k >= 1L && depth > 0L) {
        if (chars[k] == ")") depth <- depth + 1L
        else if (chars[k] == "(") depth <- depth - 1L
        k <- k - 1L
      }
      if (depth == 0L) {
        out <- c(out, substr(s, k + 2L, pos_close - 1L))
      }
    }
  }
  if (grepl("\\bx3\\^2(?![0-9.])", s, perl = TRUE)) {
    out <- c(out, "x3")
  }
  out
}

#' @title Evaluate Friedman #1 Symbolic Formula Recovery (Functional & Strict)
#' @param f_str Character scalar extracted formula string.
#' @param pred_vec Numeric vector of model predictions on \code{x_test_mat}.
#' @param x_test_mat Numeric test feature matrix (\code{n_test x p}).
#' @return Named list with \code{var_tpr}, \code{var_fpr}, \code{support_recovery},
#'   \code{functional_exact}, \code{strict_exact}, and \code{clean_r2}.
#' @export
evaluate_friedman_symbolic <- function(f_str, pred_vec, x_test_mat) {
  p_eff <- ncol(x_test_mat)
  y_clean <- 10.0 * sin(pi * x_test_mat[, 1] * x_test_mat[, 2]) +
    20.0 * (x_test_mat[, 3] - 0.5)^2 + 10.0 * x_test_mat[, 4] + 5.0 * x_test_mat[, 5]
  denom <- sum((y_clean - mean(y_clean))^2)
  clean_r2 <- if (denom <= 0 || length(pred_vec) != length(y_clean) || any(!is.finite(pred_vec))) {
    -Inf
  } else {
    1.0 - sum((y_clean - pred_vec)^2) / denom
  }
  if (length(f_str) != 1L || is.na(f_str) || !nzchar(f_str)) {
    return(list(
      var_tpr = 0.0, var_fpr = 0.0, support_recovery = 0L,
      functional_exact = 0L, strict_exact = 0L, clean_r2 = clean_r2
    ))
  }

  inc_vars <- vapply(paste0("x", seq_len(p_eff)), function(v) {
    grepl(paste0("\\b", v, "\\b"), f_str)
  }, logical(1))
  var_tpr <- mean(inc_vars[1:5])
  var_fpr <- if (p_eff > 5L) mean(inc_vars[6:p_eff]) else 0.0
  support_rec <- as.integer(var_tpr == 1.0 && var_fpr == 0.0)

  sin_args <- extract_balanced_call_args(f_str, "sin")
  cos_args <- extract_balanced_call_args(f_str, "cos")
  clean_sin_x1x2 <- any(vapply(sin_args, function(a) {
    grepl(
      "^\\s*[+-]?\\s*(?:1(?:\\.0+)?\\s*\\*\\s*)?(?:pi|3\\.14[0-9]*)\\s*\\*\\s*(?:x1\\s*\\*\\s*x2|x2\\s*\\*\\s*x1)\\s*$",
      a, perl = TRUE
    )
  }, logical(1)))

  functional_exact <- as.integer(
    support_rec == 1L && isTRUE(clean_sin_x1x2) && is.finite(clean_r2) && clean_r2 > 0.995
  )

  sq_bases <- extract_balanced_squared_bases(f_str)
  clean_x3_sq <- any(vapply(sq_bases, function(b) {
    has_x3 <- grepl("\\bx3\\b", b)
    has_other_x <- grepl("\\bx(?:[12456789]|10)\\b", b, perl = TRUE)
    has_nonlin <- grepl("(sin|cos|exp|log|\\^)", b, perl = TRUE)
    has_x3 && !has_other_x && !has_nonlin
  }, logical(1)))
  has_trig_x3 <- any(grepl("\\bx3\\b", c(sin_args, cos_args)))

  strict_exact <- as.integer(functional_exact == 1L && isTRUE(clean_x3_sq) && !has_trig_x3)
  list(
    var_tpr = var_tpr,
    var_fpr = var_fpr,
    support_recovery = support_rec,
    functional_exact = functional_exact,
    strict_exact = strict_exact,
    clean_r2 = clean_r2
  )
}

