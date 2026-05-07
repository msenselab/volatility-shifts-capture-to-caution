"""Merge all eye-tracking subject .mat files into a single CSV.

Default input:
  data/raw/eyetracking/*.mat

Output:
  data/eyetracking_all.csv

Usage:
  uv run python code/merge_eyetracking.py

Notes:
- Scans the directory for .mat files (no hardcoded subject lists).
- Preserves the same columns/derived factors as the original analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def parse_args():
    _ROOT = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=_ROOT / "data" / "raw" / "eyetracking")
    ap.add_argument("--out", type=Path, default=_ROOT / "data" / "eyetracking_all.csv")
    return ap.parse_args()


COLS = [
    'tar_pos','dist_pos','tar_updown','dist_updown','e1','tar_pos_real','dist_pos_real','ncoinc','seqlength', 'seqcount','resp_key',
    'correct','resptime','disptime','rt','marker', 'snfix', 'first_fix', 'tar_latency', 'dist_latency',
    'tnfix', 'dnfix', 'ftfixdur', 'mtfixdur', 'fdfixdur', 'mdfixdur', 'first_fix_ind',
    'first_fix_latency', 'first_fix_dur', 'tar_fix_type', 'first_tar_fix_dur','final_target_dwell_time','final_target_resp_time'
]


def read_eye_mat(path: Path) -> pd.DataFrame:
    data = loadmat(path)
    raw = pd.DataFrame(data['trials'])
    raw.columns = COLS

    raw['sub'] = [data['expInfo']['name'][0][0][0] for _ in raw.iterrows()]
    raw['age'] = [data['expInfo']['age'][0][0][0][0] for _ in raw.iterrows()]
    raw['sex'] = [data['expInfo']['sex'][0][0][0] for _ in raw.iterrows()]
    raw['order'] = ["highfirst" if data['expInfo']['para'][0][0][0][0] % 2 == 1 else "lowfirst" for _ in raw.iterrows()]
    raw['session'] = [data['expInfo']['exp_type'][0][0][0][0] for _ in raw.iterrows()]
    raw['volatility'] = ["high" if data['expInfo']['exp_type'][0][0][0][0] == 1 else "low" for _ in raw.iterrows()]

    raw['outlier'] = [1 if (raw['rt'][i] < 0.15 or raw['rt'][i] > 4) else 0 for i in range(len(raw))]

    p = raw.index.values
    raw.insert(0, column='trialnum', value=p)

    # distractor repetition counters
    raw['dist_rep'] = 0
    raw['ndist_rep'] = 0
    dr = 0
    ndr = 0
    for i in range(len(raw)):
        if raw.loc[i, 'dist_pos'] > 0:
            dr += 1
            ndr = 0
        else:
            dr = 0
            ndr += 1
        raw.loc[i, 'dist_rep'] = dr
        raw.loc[i, 'ndist_rep'] = ndr

    # attendance relative to previous trial
    raw['dist_attendance'] = None
    for idx in range(len(raw)):
        if idx > 0 and raw.loc[idx, 'dist_pos'] != 0 and raw.loc[idx - 1, 'dist_pos'] != 0:
            raw.loc[idx, 'dist_attendance'] = 'PP'
        elif idx > 0 and raw.loc[idx, 'dist_pos'] != 0 and raw.loc[idx - 1, 'dist_pos'] == 0:
            raw.loc[idx, 'dist_attendance'] = 'AP'
        elif idx > 0 and raw.loc[idx, 'dist_pos'] == 0 and raw.loc[idx - 1, 'dist_pos'] == 0:
            raw.loc[idx, 'dist_attendance'] = 'AA'
        elif idx > 0 and raw.loc[idx, 'dist_pos'] == 0 and raw.loc[idx - 1, 'dist_pos'] != 0:
            raw.loc[idx, 'dist_attendance'] = 'PA'

    return raw


def main():
    args = parse_args()
    data_dir = args.data_dir
    if not data_dir.exists():
        raise SystemExit(f"Data dir not found: {data_dir}")

    mats = sorted([p for p in data_dir.iterdir() if p.suffix.lower() == '.mat'])
    if not mats:
        raise SystemExit(f"No .mat files found in {data_dir}")

    raw_all = []
    for p in mats:
        raw_all.append(read_eye_mat(p))

    df = pd.concat(raw_all, ignore_index=True)

    # derived factors
    df['first_fix'] = np.where(df['first_fix'] == 0, 'Non-target', np.where(df['first_fix'] == 1, 'Target', 'Dist'))
    df['dist_switch'] = np.where(
        df['dist_attendance'].isin(['PP', 'AA']),
        'non_switch',
        np.where(df['dist_attendance'].isin(['PA', 'AP']), 'switch', None)
    )
    df['coinc'] = np.where(df['tar_pos'] == df['dist_pos'].shift(1), 'Coincident', 'Non-coincident')
    df['ldrep'] = df['dist_rep'].shift(1)
    df['dist_present'] = np.where(df['dist_pos'] > 0, 'Present', 'Absent')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote: {args.out} ({len(df)} rows)")


if __name__ == '__main__':
    main()
