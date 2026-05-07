"""Merge all behavioral subject .mat files into a single CSV.

Default input:
  data/raw/behavior/s<sub>_exp<session>.mat

Outputs:
  data/behavior_all.csv
  data/behavior_info.csv

Usage:
  uv run python code/merge_behavior.py

Notes:
- Scans the directory for s*_exp*.mat (no hardcoded subject lists).
- Keeps the same derived columns as the original analysis (dist repetition, attendance, switch, etc.).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


SUBEXP_RE = re.compile(r"s(?P<sub>\d+)_exp(?P<exp>\d+)\.mat$", re.IGNORECASE)


def parse_args():
    _ROOT = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=_ROOT / "data" / "raw" / "behavior",
                    help="Directory containing behavioral .mat files named s<sub>_exp<exp>.mat")
    ap.add_argument("--out-data", type=Path, default=_ROOT / "data" / "behavior_all.csv")
    ap.add_argument("--out-info", type=Path, default=_ROOT / "data" / "behavior_info.csv")
    return ap.parse_args()


def load_behavior_mat(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (info_df, trials_df) for one subject/session."""
    raw = loadmat(path)

    # expInfo fields: name, age, sex, exp_type
    name = raw["expInfo"]["name"][0][0][0]
    age = raw["expInfo"]["age"][0][0][0][0]
    sex = raw["expInfo"]["sex"][0][0][0]
    exp_type = raw["expInfo"]["exp_type"][0][0][0][0]
    question = raw.get("u", None)

    # normalize subject label (strip leading 's')
    if isinstance(name, str) and name.startswith("s"):
        sub = name[1:]
    else:
        sub = str(name)

    info = pd.DataFrame([[sub, age, sex, exp_type, question]])

    trials = raw["trials"]
    # selected columns: tar_pos (0), dist_pos (1), correct (11), rt (14)
    df = pd.DataFrame({
        "tar_pos": trials[:, 0],
        "dist_pos": trials[:, 1],
        "correct": trials[:, 11],
        "rt": trials[:, 14],
    })

    df["sub"] = sub
    df["Volatility"] = exp_type

    # derived columns
    df["Dist_repe"] = np.nan
    df["dist_attendance"] = None
    df["dist_switch"] = None
    df["coincident"] = None

    repetation_tmp = 0
    for idx in range(len(df)):
        # attendance relative to previous trial
        if idx > 0 and df.loc[idx, "dist_pos"] != 0 and df.loc[idx - 1, "dist_pos"] != 0:
            df.loc[idx, "dist_attendance"] = "PP"
        elif idx > 0 and df.loc[idx, "dist_pos"] != 0 and df.loc[idx - 1, "dist_pos"] == 0:
            df.loc[idx, "dist_attendance"] = "AP"
        elif idx > 0 and df.loc[idx, "dist_pos"] == 0 and df.loc[idx - 1, "dist_pos"] == 0:
            df.loc[idx, "dist_attendance"] = "AA"
        elif idx > 0 and df.loc[idx, "dist_pos"] == 0 and df.loc[idx - 1, "dist_pos"] != 0:
            df.loc[idx, "dist_attendance"] = "PA"

        # distractor repetition counter
        if df.loc[idx, "dist_pos"] == 0:
            repetation_tmp = 0
            df.loc[idx, "Dist_repe"] = 0
        else:
            repetation_tmp += 1
            df.loc[idx, "Dist_repe"] = repetation_tmp

        # coincident: if previous trial had distractor and current is absent and target matches prev dist
        if idx > 0 and df.loc[idx - 1, "dist_pos"] > 0 and df.loc[idx, "dist_pos"] == 0:
            if df.loc[idx, "tar_pos"] == df.loc[idx - 1, "dist_pos"]:
                df.loc[idx, "coincident"] = "coincident"
            else:
                df.loc[idx, "coincident"] = "non-coincident"
        else:
            df.loc[idx, "coincident"] = "none"

    # finalize factor columns
    df["Volatility"] = np.where(df["Volatility"] == 1, "high", "low")
    df["dist_switch"] = np.where(
        df["dist_attendance"].isin(["PP", "AA"]),
        "non_switch",
        np.where(df["dist_attendance"].isin(["PA", "AP"]), "switch", None),
    )
    df["Abe_Pre"] = np.where(df["dist_pos"] == 0, "absent", "present")

    return info, df


def main():
    args = parse_args()
    data_dir = args.data_dir
    if not data_dir.exists():
        raise SystemExit(f"Data dir not found: {data_dir}")

    mats = sorted([p for p in data_dir.iterdir() if p.suffix.lower() == '.mat' and SUBEXP_RE.search(p.name)])
    if not mats:
        raise SystemExit(f"No s*_exp*.mat files found in {data_dir}")

    infos = []
    all_trials = []
    for p in mats:
        info, df = load_behavior_mat(p)
        infos.append(info)
        all_trials.append(df)

    info_all = pd.concat(infos, ignore_index=True)
    info_all.columns = ["sub", "age", "gender", "volatility", "question"]
    # question to string without brackets/commas
    info_all["question"] = info_all["question"].astype(str).str.replace(r"\[|\]|,", "", regex=True)

    trials_all = pd.concat(all_trials, ignore_index=True)

    args.out_info.parent.mkdir(parents=True, exist_ok=True)
    args.out_data.parent.mkdir(parents=True, exist_ok=True)

    info_all.to_csv(args.out_info, index=False)
    trials_all.to_csv(args.out_data, index=False)

    print(f"Wrote info: {args.out_info} ({len(info_all)} rows)")
    print(f"Wrote data: {args.out_data} ({len(trials_all)} rows)")


if __name__ == "__main__":
    main()
