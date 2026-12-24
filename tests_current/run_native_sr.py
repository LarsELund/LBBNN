#!/usr/bin/env python3
"""
tests_current/run_native_sr.py
Genuine batch symbolic regression runner for:
  - SR_PySR   (pysr.PySRRegressor / SymbolicRegression.jl)
  - SR_Operon (pyoperon.sklearn.SymbolicRegressor / C++ Operon)
with SymPy canonical expression parsing (additive term count K_eff and active
variable support) and domain-consistent Kepler power-law exponent verification.
"""

import argparse
import json
import math
import os
import tempfile
import warnings

import numpy as np
import sympy as sp

warnings.filterwarnings("ignore")

os.environ.setdefault("JULIA_NUM_THREADS", "1")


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
        used_idx = [i + 1 for i, nm in enumerate(col_names) if nm in expr_str]
        used_names = [col_names[i - 1] for i in used_idx]
        return max(1, len(used_idx)), used_idx, used_names


def estimate_kepler_exp_err(predict_fn, X_ref: np.ndarray, vars_idx: list[int]) -> float:
    """
    Evaluate domain-consistent log-log partial elasticities wrt (col 0, col 1)
    across 5 quantiles of positive reference data when support is {1, 2}.
    """
    if vars_idx != [1, 2] or X_ref.shape[1] < 2:
        return float("nan")
    try:
        pos_mask = (X_ref[:, 0] > 1e-3) & (X_ref[:, 1] > 1e-3)
        X_pos = X_ref[pos_mask]
        if len(X_pos) < 5:
            return float("nan")
        base_med = np.median(X_pos, axis=0)
        q_idx = np.linspace(0, len(X_pos) - 1, 5, dtype=int)
        order0 = np.argsort(X_pos[:, 0] * X_pos[:, 1])
        pts = X_pos[order0[q_idx]]
        pts[:, 2:] = base_med[2:]

        eps = 1e-3
        max_dev = 0.0
        for row in pts:
            r0p = row.copy(); r0p[0] *= (1.0 + eps)
            r0m = row.copy(); r0m[0] *= (1.0 - eps)
            r1p = row.copy(); r1p[1] *= (1.0 + eps)
            r1m = row.copy(); r1m[1] *= (1.0 - eps)
            vals = np.asarray(predict_fn(np.vstack([r0p, r0m, r1p, r1m])), dtype=float)
            if vals.shape != (4,) or not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
                return float("nan")
            e1 = (math.log(vals[0]) - math.log(vals[1])) / (math.log(1.0 + eps) - math.log(1.0 - eps))
            e2 = (math.log(vals[2]) - math.log(vals[3])) / (math.log(1.0 + eps) - math.log(1.0 - eps))
            dev = abs(e1 - (1.0 / 3.0)) + abs(e2 - (2.0 / 3.0))
            if dev > max_dev:
                max_dev = dev
        return float(max_dev)
    except Exception:
        return float("nan")


def run_operon_task(t: dict, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, col_names: list[str]) -> dict:
    from pyoperon.sklearn import SymbolicRegressor

    seed = int(t.get("seed", 1))
    task_name = str(t.get("task", t.get("benchmark", "nonlinear")))
    max_len = int(t.get("operon_max_length", t.get("max_length", 25)))
    max_dep = int(t.get("operon_max_depth", t.get("max_depth", 4)))
    gens = int(t.get("operon_generations", t.get("generations", 60)))
    pop = int(t.get("operon_population_size", t.get("population_size", 250)))
    n_threads = int(t.get("n_threads", 4))

    default_syms = (
        "add,sub,mul,div,exp,log,sqrt,square,constant,variable"
        if task_name in ("kepler", "kepler_real")
        else "add,sub,mul,div,sin,cos,exp,square,constant,variable"
    )
    allowed_syms = str(t.get("allowed_symbols", default_syms))
    sym_parts = [s.strip() for s in allowed_syms.split(",") if s.strip()]
    if "variable" not in sym_parts:
        sym_parts.append("variable")
    allowed_syms = ",".join(sym_parts)

    reg = SymbolicRegressor(
        allowed_symbols=allowed_syms,
        optimizer="lm",
        optimizer_iterations=10,
        max_length=max_len,
        max_depth=max_dep,
        generations=gens,
        population_size=pop,
        model_selection_criterion="minimum_description_length",
        n_threads=n_threads,
        random_state=seed,
    )
    reg.fit(X_tr, y_tr)
    expr_str = reg.get_model_string(reg.model_, precision=6, names=col_names)
    pred_te = np.asarray(reg.predict(X_te), dtype=float).reshape(-1)
    y_mean = float(np.mean(y_tr))
    if not np.all(np.isfinite(pred_te)):
        pred_te = np.where(np.isfinite(pred_te), pred_te, y_mean)

    n_terms, used_idx, used_names = analyze_sympy_expr(expr_str, col_names)
    exp_err = (
        estimate_kepler_exp_err(reg.predict, X_te, used_idx)
        if task_name in ("kepler", "kepler_real")
        else float("nan")
    )
    return {
        "task_id": t.get("task_id", 0),
        "method": "SR_Operon",
        "seed": seed,
        "eq": int(t.get("eq", 1)),
        "formula": expr_str,
        "n_terms": int(n_terms),
        "vars_idx": used_idx,
        "used_vars": used_names,
        "exp_err": None if not math.isfinite(exp_err) else exp_err,
        "pred_test": pred_te.tolist(),
    }


def run_pysr_task(t: dict, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, col_names: list[str]) -> dict:
    from pysr import PySRRegressor

    seed = int(t.get("seed", 1))
    task_name = str(t.get("task", t.get("benchmark", "nonlinear")))
    n_iters = int(t.get("pysr_niterations", 25))
    n_pops = int(t.get("pysr_populations", 12))
    pop_sz = int(t.get("pysr_population_size", 33))
    maxsize = int(t.get("pysr_maxsize", 20))

    if task_name in ("kepler", "kepler_real"):
        bin_ops = ["+", "-", "*", "/", "^"]
        un_ops = ["exp", "log", "sqrt", "square"]
        constraints = {"^": (-1, 1)}
    else:
        bin_ops = ["+", "-", "*", "/"]
        un_ops = ["sin", "cos", "exp", "square"]
        constraints = {}

    with tempfile.TemporaryDirectory(prefix="pysr_tmp_") as tmpdir:
        reg = PySRRegressor(
            niterations=n_iters,
            populations=n_pops,
            population_size=pop_sz,
            maxsize=maxsize,
            binary_operators=bin_ops,
            unary_operators=un_ops,
            constraints=constraints if constraints else None,
            model_selection="best",
            procs=0,
            multithreading=False,
            deterministic=True,
            random_state=seed,
            temp_equation_file=True,
            tempdir=tmpdir,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        reg.fit(X_tr, y_tr, variable_names=col_names)
        best_row = reg.get_best()
        expr_str = str(best_row["equation"]) if "equation" in best_row else str(reg.sympy())
        pred_te = np.asarray(reg.predict(X_te), dtype=float).reshape(-1)
        y_mean = float(np.mean(y_tr))
        if not np.all(np.isfinite(pred_te)):
            pred_te = np.where(np.isfinite(pred_te), pred_te, y_mean)

        n_terms, used_idx, used_names = analyze_sympy_expr(expr_str, col_names)
        exp_err = (
            estimate_kepler_exp_err(reg.predict, X_te, used_idx)
            if task_name in ("kepler", "kepler_real")
            else float("nan")
        )

    return {
        "task_id": t.get("task_id", 0),
        "method": "SR_PySR",
        "seed": seed,
        "eq": int(t.get("eq", 1)),
        "formula": expr_str,
        "n_terms": int(n_terms),
        "vars_idx": used_idx,
        "used_vars": used_names,
        "exp_err": None if not math.isfinite(exp_err) else exp_err,
        "pred_test": pred_te.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", default="SR_PySR,SR_Operon")
    args = parser.parse_args()

    req_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    with open(args.input, "r", encoding="utf-8") as f:
        payload = json.load(f)

    tasks = payload["tasks"]
    results = []
    for idx, t in enumerate(tasks):
        X_tr = np.asarray(t["X_train"], dtype=float)
        y_tr = np.asarray(t["y_train"], dtype=float)
        X_te = np.asarray(t["X_test"], dtype=float)
        raw_cols = t.get("col_names") or []
        col_names = [str(c) for c in raw_cols] if len(raw_cols) == X_tr.shape[1] else [f"x{i+1}" for i in range(X_tr.shape[1])]

        for m_name in req_methods:
            try:
                if m_name == "SR_Operon":
                    results.append(run_operon_task(t, X_tr, y_tr, X_te, col_names))
                elif m_name == "SR_PySR":
                    results.append(run_pysr_task(t, X_tr, y_tr, X_te, col_names))
                else:
                    raise ValueError(f"Unsupported SR method: {m_name}")
            except Exception as exc:
                y_mean = float(np.mean(y_tr))
                results.append({
                    "task_id": t.get("task_id", idx),
                    "method": m_name,
                    "seed": int(t.get("seed", 1)),
                    "eq": int(t.get("eq", 1)),
                    "formula": "0",
                    "n_terms": 0,
                    "vars_idx": [],
                    "used_vars": [],
                    "exp_err": None,
                    "pred_test": [y_mean] * len(X_te),
                    "error": str(exc),
                })

        if (idx + 1) % 10 == 0 or (idx + 1) == len(tasks):
            print(f"[run_native_sr] completed {idx + 1}/{len(tasks)} tasks ({','.join(req_methods)})", flush=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f)


if __name__ == "__main__":
    main()
