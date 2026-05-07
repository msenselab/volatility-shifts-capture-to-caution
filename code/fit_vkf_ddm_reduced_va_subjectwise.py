"""
Reduced VKF + DDM-style RT model comparison aligned with the manuscript HSSM.

Asks whether the dynamic latent state pi_t improves prediction through
drift, boundary, or both, by fitting four nested specifications subjectwise
with analytic DDM moments and aggregating with AIC/BIC.

Models:
  M0_gain_only:
      v_t = v0 * exp(beta_g * g_t)
      a_t = a0

  Mv_drift:
      v_t = v0 * exp(beta_g * g_t) + w_v * pi_centered_t
      a_t = a0

  Ma_boundary:
      v_t = v0 * exp(beta_g * g_t)
      a_t = a0 * exp(w_a * pi_centered_t)

  Mva_drift_boundary:
      v_t = v0 * exp(beta_g * g_t) + w_v * pi_centered_t
      a_t = a0 * exp(w_a * pi_centered_t)

The likelihood follows the existing VKF scripts: Bernoulli correctness plus
Gaussian RT around analytic DDM mean moments, fit subjectwise and aggregated
with AIC/BIC.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

RT_MIN = 0.150
RT_MAX = 4.000
EPS = 1e-9
DEFAULT_EXCLUDED_SUBS = ["7", "14", "17"]
DEFAULT_MODELS = ["M0_gain_only", "Mv_drift", "Ma_boundary", "Mva_drift_boundary"]


@dataclass
class SubFit:
    sub: str
    model: str
    success: bool
    nll: float
    n_trials: int
    params: dict[str, float]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    _ROOT = Path(__file__).resolve().parents[1]
    ap.add_argument("--data", type=Path, default=_ROOT / "data" / "behavior_all.csv")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "modeling_vkf_reduced_va_subjectwise")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--excluded-subs", nargs="*", default=DEFAULT_EXCLUDED_SUBS)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--maxiter", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    return ap.parse_args()


def load_data(path: Path, excluded_subs: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "volatility" not in df.columns and "Volatility" in df.columns:
        df = df.rename(columns={"Volatility": "volatility"})

    req = ["sub", "rt", "correct", "dist_pos", "volatility"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df["sub"] = df["sub"].astype(str).str.replace(r"^s", "", regex=True)
    if excluded_subs:
        df = df[~df["sub"].isin([str(s) for s in excluded_subs])].copy()

    df = df[(df["rt"] >= RT_MIN) & (df["rt"] <= RT_MAX)].copy()
    df = df.dropna(subset=["rt", "correct", "dist_pos", "volatility"]).copy()
    df["correct"] = df["correct"].astype(float).clip(0, 1)
    df["x_present"] = (df["dist_pos"] > 0).astype(float)
    df["g"] = df["x_present"]

    if "trial_order" not in df.columns:
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "trial_order"})
        else:
            df = df.reset_index(drop=False).rename(columns={"index": "trial_order"})

    df["volatility"] = df["volatility"].astype(str).str.lower()
    df = df[df["volatility"].isin(["high", "low"])].copy()
    df = df.sort_values(["sub", "volatility", "trial_order"]).reset_index(drop=True)
    return df


def _ddm_predicted_rt(v: np.ndarray, a: np.ndarray, t0: float) -> np.ndarray:
    v_abs = np.maximum(np.abs(v), 1e-4)
    return t0 + (a / v_abs) * np.tanh(a * v_abs)


def _choice_prob(v: np.ndarray, a: np.ndarray) -> np.ndarray:
    return expit(2.0 * a * v)


def _latent_trajectory(x: np.ndarray, eta0: float, eta1: float, rho: float, pi0: float) -> np.ndarray:
    pi = np.zeros(len(x))
    m = 0.5
    nu = 0.1
    p = pi0
    for t, xt in enumerate(x):
        delta = xt - m
        alpha = expit(eta0 + eta1 * nu)
        pi[t] = p
        m = m + alpha * delta
        nu = (1.0 - rho) * nu + rho * abs(delta)
        p = float(np.clip(p + alpha * delta, -3.0, 3.0))
    return pi


def _spec(model: str) -> tuple[list[str], list[tuple[float, float]], list[float]]:
    names = ["v0", "beta_g", "a0", "t0", "sigma_rt"]
    bounds = [(0.05, 6.0), (-3.0, 3.0), (0.2, 5.0), (0.05, 1.0), (0.02, 1.2)]
    init = [1.2, 0.2, 1.2, 0.25, 0.25]

    if model == "M0_gain_only":
        return names, bounds, init

    if model not in {"Mv_drift", "Ma_boundary", "Mva_drift_boundary"}:
        raise ValueError(f"Unsupported model: {model}")

    names += ["eta0", "eta1", "rho", "pi0"]
    bounds += [(-6.0, 6.0), (-6.0, 6.0), (0.01, 0.99), (-2.5, 2.5)]
    init += [-1.0, 1.0, 0.2, 0.0]

    if model in {"Mv_drift", "Mva_drift_boundary"}:
        names.append("w_v")
        bounds.append((-3.0, 3.0))
        init.append(0.2)

    if model in {"Ma_boundary", "Mva_drift_boundary"}:
        names.append("w_a")
        bounds.append((-3.0, 3.0))
        init.append(0.2)

    return names, bounds, init


def _fit_one_subject(task: tuple[str, str, dict[str, np.ndarray], int, int]) -> SubFit:
    sub, model, arrays, n_starts, maxiter = task
    rt = arrays["rt"]
    correct = arrays["correct"]
    x = arrays["x_present"]
    g = arrays["g"]

    seed = int(sub) * 1009 + sum(ord(c) for c in model)
    rng = np.random.default_rng(seed)
    names, bounds, init = _spec(model)

    def unpack(theta: np.ndarray) -> dict[str, float]:
        return {k: float(v) for k, v in zip(names, theta, strict=True)}

    def objective(theta: np.ndarray) -> float:
        p = unpack(theta)
        v_base = p["v0"] * np.exp(p["beta_g"] * g)
        v = v_base.copy()
        a = np.full_like(v, p["a0"], dtype=float)

        if model != "M0_gain_only":
            pi = _latent_trajectory(x, p["eta0"], p["eta1"], p["rho"], p["pi0"])
            pi = pi - np.mean(pi)
            pi = pi / (np.std(pi) + 1e-6)

            if model in {"Mv_drift", "Mva_drift_boundary"}:
                v = v + p["w_v"] * pi
            if model in {"Ma_boundary", "Mva_drift_boundary"}:
                a = p["a0"] * np.exp(p["w_a"] * pi)

        v = np.clip(v, -6.0, 6.0)
        a = np.clip(a, 0.05, 8.0)
        p_corr = np.clip(_choice_prob(v, a), EPS, 1.0 - EPS)
        mu_rt = np.clip(_ddm_predicted_rt(v, a, p["t0"]), RT_MIN, RT_MAX)

        ll_choice = correct * np.log(p_corr) + (1.0 - correct) * np.log(1.0 - p_corr)
        z = (rt - mu_rt) / p["sigma_rt"]
        ll_rt = -0.5 * (np.log(2.0 * np.pi) + 2.0 * np.log(p["sigma_rt"]) + z * z)
        nll = -float(np.sum(ll_choice + ll_rt))
        if not np.isfinite(nll):
            return 1e12
        return nll

    best = None
    for i in range(n_starts):
        if i == 0:
            x0 = np.array(init, dtype=float)
        else:
            x0 = np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=float)
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res

    assert best is not None
    return SubFit(
        sub=sub,
        model=model,
        success=bool(best.success),
        nll=float(best.fun),
        n_trials=len(rt),
        params=unpack(best.x),
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data, args.excluded_subs)
    subs = sorted(df["sub"].unique().tolist(), key=lambda x: int(x))
    print(f"Loaded data: n_trials={len(df)}, n_sub={len(subs)}, excluded={args.excluded_subs}")

    tasks = []
    for model in args.models:
        for sub in subs:
            sdf = df[df["sub"] == sub]
            arrays = {
                "rt": sdf["rt"].to_numpy(float),
                "correct": sdf["correct"].to_numpy(float),
                "x_present": sdf["x_present"].to_numpy(float),
                "g": sdf["g"].to_numpy(float),
            }
            tasks.append((sub, model, arrays, args.n_starts, args.maxiter))

    fits: list[SubFit] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_fit_one_subject, task) for task in tasks]
        for i, fut in enumerate(as_completed(futures), start=1):
            fits.append(fut.result())
            if i == 1 or i == len(futures) or i % max(1, len(subs)) == 0:
                print(f"Completed {i}/{len(futures)} subject-model fits", flush=True)

    rows = []
    for fit in fits:
        row = {
            "sub": fit.sub,
            "model": fit.model,
            "success": fit.success,
            "nll": fit.nll,
            "n_trials": fit.n_trials,
        }
        row.update({f"param_{k}": v for k, v in fit.params.items()})
        rows.append(row)

    fit_df = pd.DataFrame(rows)
    fit_df.to_csv(args.out_dir / "subject_fits.csv", index=False)

    comp = (
        fit_df.groupby("model", as_index=False)
        .agg(
            total_nll=("nll", "sum"),
            n_trials=("n_trials", "sum"),
            n_sub=("sub", "nunique"),
            success_rate=("success", "mean"),
        )
    )
    k_map = {model: len(_spec(model)[0]) * len(subs) for model in args.models}
    comp["n_params_total"] = comp["model"].map(k_map)
    comp["aic"] = 2 * comp["n_params_total"] + 2 * comp["total_nll"]
    comp["bic"] = comp["n_params_total"] * np.log(comp["n_trials"]) + 2 * comp["total_nll"]
    comp = comp.sort_values("aic").reset_index(drop=True)
    comp["delta_aic"] = comp["aic"] - comp["aic"].min()
    comp["delta_bic"] = comp["bic"] - comp["bic"].min()
    comp.to_csv(args.out_dir / "model_comparison_subjectwise.csv", index=False)

    param_cols = [c for c in fit_df.columns if c.startswith("param_")]
    hier = fit_df.groupby("model")[param_cols].agg(["mean", "std"]).reset_index()
    hier.columns = ["_".join([x for x in c if x]).rstrip("_") for c in hier.columns]
    hier.to_csv(args.out_dir / "hierarchical_param_summary.csv", index=False)

    with (args.out_dir / "hierarchical_param_summary.json").open("w") as f:
        out = {}
        for model in args.models:
            mdf = fit_df[fit_df["model"] == model]
            out[model] = {
                col.replace("param_", ""): {
                    "mean": float(mdf[col].mean()),
                    "sd": float(mdf[col].std(ddof=1)),
                }
                for col in param_cols
                if col in mdf.columns and not mdf[col].isna().all()
            }
        json.dump(out, f, indent=2)

    print("Saved:")
    print(args.out_dir / "subject_fits.csv")
    print(args.out_dir / "model_comparison_subjectwise.csv")
    print(args.out_dir / "hierarchical_param_summary.csv")


if __name__ == "__main__":
    main()
