#!/usr/bin/env python3
"""
tests_current/run_uci_native_sr.py
Batch symbolic regression runner for UCI regression & binary classification:
  - SR-PySR   (pysr.PySRRegressor / SymbolicRegression.jl; LogitDistLoss for binary classification)
  - SR-Operon (pyoperon.sklearn.SymbolicRegressor; 1D training-fold logistic calibration for classification)
"""

import argparse
import json
import os
import tempfile
import time
import warnings

import numpy as np
import sympy as sp
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
os.environ.setdefault("JULIA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def analyze_sympy_expr(expr_str: str, col_names: list[str]) -> tuple[int, list[int], list[str]]:
    if not expr_str or expr_str.strip() in ("", "0", "0.0", "1", "nan", "inf", "NA"):
        return 0, [], []
    try:
        cleaned = expr_str.replace("^", "**")
        local_dict = {nm: sp.Symbol(nm, real=True) for nm in col_names}
        local_dict.update({
            "square": lambda z: z ** 2,
            "cube": lambda z: z ** 3,
            "pow": lambda a, b: a ** b,
            "abs": sp.Abs,
            "Abs": sp.Abs,
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "exp": sp.exp,
            "log": sp.log,
        })
        expr = sp.sympify(cleaned, locals=local_dict)
        used_idx = [i + 1 for i, nm in enumerate(col_names) if local_dict[nm] in expr.free_symbols]
        used_names = [col_names[i - 1] for i in used_idx]
        expanded = sp.expand(expr)
        args = sp.Add.make_args(expanded)
        non_const = []
        for term in args:
            if term.free_symbols:
                coeff, rest = term.as_coeff_Mul()
                try:
                    if abs(complex(coeff)) < 1e-10:
                        continue
                except Exception:
                    pass
                non_const.append(rest)
        return max(len(non_const), 1 if used_idx else 0), used_idx, used_names
    except Exception:
        import re
        used_idx = []
        for i, nm in enumerate(col_names):
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(nm)}(?![A-Za-z0-9_])", expr_str):
                used_idx.append(i + 1)
        used_names = [col_names[i - 1] for i in used_idx]
        return max(1, len(used_idx)), used_idx, used_names


def fit_1d_platt(f_tr: np.ndarray, y_tr: np.ndarray, f_te: np.ndarray) -> np.ndarray:
    f_tr = np.asarray(f_tr, dtype=float)
    f_te = np.asarray(f_te, dtype=float)
    f_tr_med = float(np.nanmedian(f_tr)) if np.any(np.isfinite(f_tr)) else 0.0
    f_tr = np.where(np.isfinite(f_tr), f_tr, f_tr_med)
    f_te = np.where(np.isfinite(f_te), f_te, f_tr_med)
    # Guard extreme spikes before logistic calibration
    mu = float(np.mean(f_tr))
    sd = float(np.std(f_tr))
    if not np.isfinite(sd) or sd < 1e-8:
        p_const = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
        return np.full(len(f_te), p_const, dtype=float)
    lo, hi = mu - 8.0 * sd, mu + 8.0 * sd
    f_tr_s = (np.clip(f_tr, lo, hi) - mu) / sd
    f_te_s = (np.clip(f_te, lo, hi) - mu) / sd
    lr = LogisticRegression(C=1e4, max_iter=500, solver="lbfgs")
    lr.fit(f_tr_s.reshape(-1, 1), y_tr.astype(int))
    p_te = lr.predict_proba(f_te_s.reshape(-1, 1))[:, 1]
    return np.clip(p_te, 1e-6, 1.0 - 1e-6)


def run_pysr_task(t: dict, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, col_names: list[str]) -> dict:
    from pysr import PySRRegressor

    t0 = time.time()
    seed = int(t.get("seed", 1))
    is_cls = str(t.get("task_type", "regression")) == "binary classification"
    n_iter = int(t.get("pysr_niterations", 50))
    pop_n = int(t.get("pysr_populations", 15))
    max_sz = int(t.get("pysr_maxsize", 25))
    loss_fn = "LogitDistLoss()" if is_cls else "L2DistLoss()"

    # For LogitDistLoss in SymbolicRegression.jl, labels must be {-1, +1} or {0, 1}?
    # Verify convention: in LossFunctions.jl LogitDistLoss uses y in {-1, +1}!
    # Handle cleanly by passing y_fit = 2*y - 1 for LogitDistLoss!
    y_fit = (2.0 * y_tr - 1.0) if is_cls else y_tr

    with tempfile.TemporaryDirectory(prefix="uci_pysr_") as td:
        model = PySRRegressor(
            niterations=n_iter,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sin", "exp", "log", "sqrt", "square"],
            maxsize=max_sz,
            populations=pop_n,
            procs=0,
            parallelism="serial",
            deterministic=True,
            random_state=seed,
            progress=False,
            verbosity=0,
            elementwise_loss=loss_fn,
            model_selection="best",
            tempdir=td,
            temp_equation_file=True,
            delete_tempfiles=True,
        )
        try:
            model.fit(X_tr, y_fit, variable_names=col_names)
            raw_te = np.asarray(model.predict(X_te), dtype=float).reshape(-1)
            raw_tr = np.asarray(model.predict(X_tr), dtype=float).reshape(-1)
            best_row = model.get_best()
            eq_str = str(best_row["equation"])
            n_terms, vars_idx, _ = analyze_sympy_expr(eq_str, col_names)
            if is_cls:
                # Apply sigmoid directly (LogitDistLoss outputs logit eta for y in {-1, +1})
                raw_te_c = np.clip(np.where(np.isfinite(raw_te), raw_te, 0.0), -25.0, 25.0)
                pred_te = np.clip(expit(raw_te_c), 1e-6, 1.0 - 1e-6)
                pred_tr = np.clip(expit(np.clip(np.where(np.isfinite(raw_tr), raw_tr, 0.0), -25.0, 25.0)), 1e-6, 1.0 - 1e-6)
            else:
                mu_y = float(np.mean(y_tr))
                sd_y = float(np.std(y_tr)) if np.std(y_tr) > 1e-8 else 1.0
                lo, hi = float(np.min(y_tr)) - 5.0 * sd_y, float(np.max(y_tr)) + 5.0 * sd_y
                pred_te = np.where(np.isfinite(raw_te), np.clip(raw_te, lo, hi), mu_y)
                pred_tr = np.where(np.isfinite(raw_tr), np.clip(raw_tr, lo, hi), mu_y)
            return {
                "method": "SR-PySR",
                "ok": True,
                "error": "",
                "pred_test": pred_te.tolist(),
                "pred_train": pred_tr.tolist(),
                "n_terms": int(n_terms),
                "vars_idx": [int(i) for i in vars_idx],
                "formula": eq_str,
                "runtime_sec": float(time.time() - t0),
            }
        except Exception as exc:
            fallback = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6)) if is_cls else float(np.mean(y_tr))
            return {
                "method": "SR-PySR",
                "ok": False,
                "error": str(exc),
                "pred_test": [fallback] * len(X_te),
                "pred_train": [fallback] * len(X_tr),
                "n_terms": 0,
                "vars_idx": [],
                "formula": "",
                "runtime_sec": float(time.time() - t0),
            }


def run_operon_task(t: dict, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, col_names: list[str]) -> dict:
    from pyoperon.sklearn import SymbolicRegressor

    t0 = time.time()
    seed = int(t.get("seed", 1))
    is_cls = str(t.get("task_type", "regression")) == "binary classification"
    gens = int(t.get("operon_generations", 80))
    pop = int(t.get("operon_population_size", 250))
    max_len = int(t.get("operon_max_length", 25))
    max_dep = int(t.get("operon_max_depth", 5))

    reg = SymbolicRegressor(
        allowed_symbols="add,sub,mul,aq,sin,exp,log,sqrt,square,constant,variable",
        generations=gens,
        population_size=pop,
        max_length=max_len,
        max_depth=max_dep,
        n_threads=1,
        random_state=seed,
    )
    try:
        reg.fit(X_tr, y_tr)
        f_tr = np.asarray(reg.predict(X_tr), dtype=float).reshape(-1)
        f_te = np.asarray(reg.predict(X_te), dtype=float).reshape(-1)
        raw_str = str(reg.get_model_string(reg.model_, 4))
        # Operon outputs X1..Xp (1-indexed)
        expr_str = raw_str
        for i in range(len(col_names), 0, -1):
            expr_str = expr_str.replace(f"X{i}", col_names[i - 1])
        n_terms, vars_idx, _ = analyze_sympy_expr(expr_str, col_names)
        if is_cls:
            pred_te = fit_1d_platt(f_tr, y_tr, f_te)
            pred_tr = fit_1d_platt(f_tr, y_tr, f_tr)
        else:
            mu_y = float(np.mean(y_tr))
            sd_y = float(np.std(y_tr)) if np.std(y_tr) > 1e-8 else 1.0
            lo, hi = float(np.min(y_tr)) - 5.0 * sd_y, float(np.max(y_tr)) + 5.0 * sd_y
            pred_te = np.where(np.isfinite(f_te), np.clip(f_te, lo, hi), mu_y)
            pred_tr = np.where(np.isfinite(f_tr), np.clip(f_tr, lo, hi), mu_y)
        return {
            "method": "SR-Operon",
            "ok": True,
            "error": "",
            "pred_test": pred_te.tolist(),
            "pred_train": pred_tr.tolist(),
            "n_terms": int(n_terms),
            "vars_idx": [int(i) for i in vars_idx],
            "formula": expr_str,
            "runtime_sec": float(time.time() - t0),
        }
    except Exception as exc:
        fallback = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6)) if is_cls else float(np.mean(y_tr))
        return {
            "method": "SR-Operon",
            "ok": False,
            "error": str(exc),
            "pred_test": [fallback] * len(X_te),
            "pred_train": [fallback] * len(X_tr),
            "n_terms": 0,
            "vars_idx": [],
            "formula": "",
            "runtime_sec": float(time.time() - t0),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", default="SR-PySR,SR-Operon")
    args = parser.parse_args()

    wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
    with open(args.input, "r") as f:
        payload = json.load(f)

    out_results = []
    for t in payload["tasks"]:
        X_tr = np.asarray(t["X_train"], dtype=float)
        y_tr = np.asarray(t["y_train"], dtype=float).reshape(-1)
        X_te = np.asarray(t["X_test"], dtype=float)
        col_names = [str(c) for c in t["col_names"]]
        if "SR-PySR" in wanted:
            out_results.append(run_pysr_task(t, X_tr, y_tr, X_te, col_names))
        if "SR-Operon" in wanted:
            out_results.append(run_operon_task(t, X_tr, y_tr, X_te, col_names))

    with open(args.output, "w") as f:
        json.dump({"results": out_results}, f)


if __name__ == "__main__":
    main()
