"""
Hierarchical Bayesian DDM fit for the three-level volatility paradox.

Fits four competing specifications via HSSM (Wiener first-passage likelihood):
  M0 — Null: v, a, t0 all fixed across conditions
  M1 — Drift-only:  v ~ Volatility * Abe_Pre
  M2 — Boundary-only: a ~ Volatility
  M3 — Full (hypothesized): v ~ Volatility * Abe_Pre, a ~ Volatility, t ~ Volatility

All models include subject-level random intercepts on v, a, t.

Compared with LOO-PSIS. Posterior contrasts extracted for:
  - v_high_present - v_low_present  (Level 1 gating, expected < 0)
  - v_high_absent  - v_low_absent   (expected ~ 0: gating effect present-trial specific)
  - a_high - a_low                  (Level 3 caution, expected > 0)
  - t_high - t_low                  (non-decision inflation)

Usage:
  # API smoke test (fast; ~minutes):
  uv run --extra modeling python code/fit_hssm_ddm_three_level.py --smoke

  # Full fit:
  uv run --extra modeling python code/fit_hssm_ddm_three_level.py \\
      --draws 2000 --tune 2000 --chains 4
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

# Enable parallel chains on multi-core CPU for the JAX/NumPyro sampler.
# Must be set BEFORE jax is imported (which happens transitively via hssm/pymc).
_HOST_DEV_COUNT = int(os.environ.get("HSSM_HOST_DEVICES", "4"))
os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={_HOST_DEV_COUNT}")

import arviz as az
import numpy as np
import pandas as pd

import numpyro
numpyro.set_host_device_count(_HOST_DEV_COUNT)

import hssm

RT_MIN = 0.150
RT_MAX = 4.000
DEFAULT_EXCLUDED_SUBS = ["7", "14", "17"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    _ROOT = Path(__file__).resolve().parents[1]
    ap.add_argument("--data", type=Path, default=_ROOT / "data" / "behavior_all.csv")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "modeling_hssm_three_level")
    ap.add_argument("--excluded-subs", nargs="*", default=DEFAULT_EXCLUDED_SUBS)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tune", type=int, default=2000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--target-accept", type=float, default=0.95)
    ap.add_argument("--models", nargs="*", default=["M0", "M1", "M2", "M3"])
    ap.add_argument("--smoke", action="store_true",
                    help="Quick smoke-test run (small draws/tune, 1 chain) — validates API before full run.")
    ap.add_argument("--max-trials-per-cell", type=int, default=0,
                    help="If >0, cap trials per (sub × volatility × abepre) cell (random subsample). 0 = use all.")
    ap.add_argument("--sampler", type=str, default="nuts_numpyro",
                    choices=["nuts_numpyro", "pymc"],
                    help="HSSM sampler. nuts_numpyro = JAX (much faster on CPU).")
    ap.add_argument("--seed", type=int, default=20260424)
    return ap.parse_args()


def load_data(path: Path, excluded_subs: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["sub"] = df["sub"].astype(str)

    if excluded_subs:
        df = df[~df["sub"].isin(excluded_subs)].copy()

    df = df[(df["rt"] >= RT_MIN) & (df["rt"] <= RT_MAX)].copy()
    df = df.dropna(subset=["rt", "correct", "Volatility", "Abe_Pre"]).copy()

    df["volatility"] = df["Volatility"].astype("category")
    df["volatility"] = df["volatility"].cat.reorder_categories(["low", "high"], ordered=False)

    df["abepre"] = df["Abe_Pre"].astype("category")
    df["abepre"] = df["abepre"].cat.reorder_categories(["absent", "present"], ordered=False)

    df["correct"] = df["correct"].astype(int).clip(0, 1)
    # HSSM uses response ∈ {-1, 1} for the two accumulators.
    # Map correct=1 → +1 (upper boundary, correct accumulator); correct=0 → -1.
    df["response"] = np.where(df["correct"] == 1, 1.0, -1.0)

    df = df[["sub", "volatility", "abepre", "rt", "response"]].reset_index(drop=True)
    return df


def cap_trials_per_cell(df: pd.DataFrame, n_per_cell: int, seed: int = 20260424) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for _, gdf in df.groupby(["sub", "volatility", "abepre"], sort=False):
        if len(gdf) <= n_per_cell:
            out.append(gdf)
        else:
            idx = rng.choice(len(gdf), size=n_per_cell, replace=False)
            out.append(gdf.iloc[idx])
    return pd.concat(out, ignore_index=True)


def build_model(name: str, data: pd.DataFrame) -> hssm.HSSM:
    """Construct an HSSM DDM with the specified parameterization."""
    # Subject random intercepts on every free parameter.
    v_null = "v ~ 1 + (1|sub)"
    a_null = "a ~ 1 + (1|sub)"
    t_null = "t ~ 1 + (1|sub)"

    v_full = "v ~ 1 + volatility * abepre + (1|sub)"
    a_full = "a ~ 1 + volatility + (1|sub)"
    t_full = "t ~ 1 + volatility + (1|sub)"

    specs = {
        "M0": dict(v=v_null, a=a_null, t=t_null),
        "M1": dict(v=v_full, a=a_null, t=t_null),
        "M2": dict(v=v_null, a=a_full, t=t_null),
        "M3": dict(v=v_full, a=a_full, t=t_full),
    }
    if name not in specs:
        raise ValueError(f"Unknown model name: {name}")
    spec = specs[name]

    include = [
        {"name": "v", "formula": spec["v"], "link": "identity"},
        {"name": "a", "formula": spec["a"], "link": "log"},
        {"name": "t", "formula": spec["t"], "link": "log"},
    ]

    model = hssm.HSSM(
        data=data,
        model="ddm",
        loglik_kind="analytical",
        include=include,
    )
    return model


def extract_contrasts(idata: az.InferenceData) -> dict:
    """Extract posterior contrasts for the three-level predictions.

    Works from the InferenceData posterior after sampling; pulls parameter
    combinations corresponding to the four cells of Volatility × Abe_Pre
    (for v) and the two Volatility levels (for a, t).

    Treatment-coded with low as reference and absent as reference (alphabetical
    -> manual reorder puts low/absent first). Parameter names depend on HSSM's
    chosen naming scheme; we fall back to searching the posterior var_names.
    """
    post = idata.posterior
    var_names = list(post.data_vars)

    def find(patterns: list[str]) -> str | None:
        for vn in var_names:
            lower = vn.lower()
            if all(p.lower() in lower for p in patterns):
                return vn
        return None

    contrasts = {}

    v_vol_abe = find(["v_volatility:abepre"])
    v_vol = find(["v_volatility"]) if find(["v_volatility"]) != v_vol_abe else None
    v_abe = find(["v_abepre"]) if find(["v_abepre"]) != v_vol_abe else None
    a_vol = find(["a_volatility"])
    t_vol = find(["t_volatility"])

    # HSSM/Bambi uses the categorical's first level as reference. We reordered
    # to ["low", "high"] for volatility and ["absent", "present"] for abepre,
    # so the appearing coefficient is for the *non-reference* level.
    # Detect which level is encoded in the variable name and set sign accordingly:
    #   if name contains "[high]"   -> coef = high - low (use as-is for "high - low")
    #   if name contains "[low]"    -> coef = low - high (negate to get "high - low")
    def _sign(name: str | None) -> int:
        if name is None:
            return 0
        lower = name.lower()
        if "[high]" in lower:
            return +1
        if "[low]" in lower:
            return -1
        return +1  # default

    def _abe_sign(name: str | None) -> int:
        if name is None:
            return 0
        lower = name.lower()
        if "[present]" in lower:
            return +1
        if "[absent]" in lower:
            return -1
        return +1

    s_v_vol = _sign(v_vol)
    s_v_vol_abe = _sign(v_vol_abe) * _abe_sign(v_vol_abe)
    s_a_vol = _sign(a_vol)
    s_t_vol = _sign(t_vol)

    try:
        if v_vol is not None:
            # high - low on absent trials = sign × coef(volatility[level])
            contrasts["v_high_absent_minus_low_absent"] = _summarize(s_v_vol * post[v_vol])
        if v_vol is not None and v_vol_abe is not None:
            # high - low on present trials = above + sign × coef(volatility:abepre interaction)
            combined = s_v_vol * post[v_vol] + s_v_vol_abe * post[v_vol_abe]
            contrasts["v_high_present_minus_low_present"] = _summarize(combined)
    except Exception as exc:
        contrasts["v_contrast_error"] = str(exc)

    if a_vol is not None:
        # Note: a uses log link by construction; this is the LOG-scale contrast.
        contrasts["a_high_minus_low_log"] = _summarize(s_a_vol * post[a_vol])

    if t_vol is not None:
        contrasts["t_high_minus_low_log"] = _summarize(s_t_vol * post[t_vol])

    contrasts["_meta"] = {
        "v_vol_var": v_vol, "v_vol_sign": s_v_vol,
        "v_vol_abe_var": v_vol_abe, "v_vol_abe_sign": s_v_vol_abe,
        "a_vol_var": a_vol, "a_vol_sign": s_a_vol,
        "t_vol_var": t_vol, "t_vol_sign": s_t_vol,
    }

    return contrasts


def _summarize(da) -> dict:
    vals = da.values.reshape(-1)
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals)),
        "hdi_2.5": float(np.quantile(vals, 0.025)),
        "hdi_97.5": float(np.quantile(vals, 0.975)),
        "p_gt_0": float(np.mean(vals > 0)),
        "p_lt_0": float(np.mean(vals < 0)),
    }


def fit_and_save(name: str, data: pd.DataFrame, out_dir: Path,
                 draws: int, tune: int, chains: int, cores: int,
                 target_accept: float, seed: int,
                 sampler: str = "nuts_numpyro") -> dict:
    print(f"\n=== Fitting {name} (sampler={sampler}) ===", flush=True)
    model = build_model(name, data)

    sample_kwargs = dict(
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_seed=seed,
        idata_kwargs={"log_likelihood": True},
    )
    if sampler == "nuts_numpyro":
        # JAX/NumPyro: chains run in parallel across host devices when
        # XLA_FLAGS=--xla_force_host_platform_device_count is set.
        sample_kwargs["sampler"] = "nuts_numpyro"
        sample_kwargs["chain_method"] = "parallel"
    else:
        sample_kwargs["cores"] = cores

    idata = model.sample(**sample_kwargs)

    # Save trace.
    nc_path = out_dir / f"{name}_idata.nc"
    idata.to_netcdf(str(nc_path))

    # Summary.
    summary = az.summary(idata, round_to=4)
    summary.to_csv(out_dir / f"{name}_summary.csv")

    # Diagnostics.
    diag = {
        "max_rhat": float(summary["r_hat"].max()) if "r_hat" in summary else None,
        "min_ess_bulk": float(summary["ess_bulk"].min()) if "ess_bulk" in summary else None,
        "n_divergences": int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else None,
    }
    print(f"  diagnostics: {diag}", flush=True)

    # LOO on this model.
    try:
        loo = az.loo(idata)
        loo_dict = {
            "elpd_loo": float(loo.elpd_loo),
            "p_loo": float(loo.p_loo),
            "se": float(loo.se),
        }
    except Exception as exc:
        loo_dict = {"error": str(exc)}

    # Contrasts of interest.
    contrasts = extract_contrasts(idata)

    report = {
        "model": name,
        "diagnostics": diag,
        "loo": loo_dict,
        "contrasts": contrasts,
    }
    with open(out_dir / f"{name}_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    return {"idata": idata, "report": report}


def main() -> None:
    args = parse_args()

    if args.smoke:
        args.draws = 200
        args.tune = 200
        args.chains = 2
        args.cores = 1
        args.models = ["M0", "M3"]
        if args.max_trials_per_cell == 0:
            args.max_trials_per_cell = 100
        print(f"[SMOKE] Reduced sampling: {args.draws} draws, {args.chains} chains, "
              f"≤{args.max_trials_per_cell} trials/cell. Models: {args.models}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data, args.excluded_subs)
    if args.max_trials_per_cell > 0:
        df = cap_trials_per_cell(df, args.max_trials_per_cell, seed=args.seed)
        print(f"  capped to ≤{args.max_trials_per_cell} trials per (sub × vol × abepre) cell", flush=True)
    print(f"Loaded {len(df)} trials, {df['sub'].nunique()} subjects", flush=True)
    print(f"  vol counts: {df['volatility'].value_counts().to_dict()}", flush=True)
    print(f"  abepre counts: {df['abepre'].value_counts().to_dict()}", flush=True)
    (args.out_dir / "data_summary.json").write_text(json.dumps({
        "n_trials": int(len(df)),
        "n_subjects": int(df["sub"].nunique()),
        "excluded_subs": list(args.excluded_subs),
        "vol_counts": df["volatility"].value_counts().to_dict(),
        "abepre_counts": df["abepre"].value_counts().to_dict(),
    }, indent=2, default=str))

    results = {}
    for name in args.models:
        results[name] = fit_and_save(
            name, df, args.out_dir,
            draws=args.draws, tune=args.tune,
            chains=args.chains, cores=args.cores,
            target_accept=args.target_accept, seed=args.seed,
            sampler=args.sampler,
        )

    # Cross-model LOO comparison table.
    if len(results) >= 2:
        try:
            compare_dict = {k: v["idata"] for k, v in results.items()}
            comp = az.compare(compare_dict, ic="loo")
            comp.to_csv(args.out_dir / "loo_comparison.csv")
            print("\nLOO comparison:\n", comp, flush=True)
        except Exception as exc:
            print(f"LOO comparison failed: {exc}", flush=True)

    print("\nAll fits complete. Outputs in:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
