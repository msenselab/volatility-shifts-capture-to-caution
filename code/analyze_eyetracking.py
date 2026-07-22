"""
Eye-tracking analysis for the volatility-in-suppression study.

Produces the statistical tables that back the manuscript:
1. First-saccade proportions (target / distractor / non-target) — Volatility ×
   Distractor and Volatility × Repetition ANOVAs (§3.2, §3.5, §3.7).
2. Target-fixation latency — Volatility × Distractor and Volatility × Repetition
   ANOVAs (§3.3, §3.6).
3. Distractor dwell time on present trials with valid distractor fixations
   (§S3, used by the TOST audit).
4. Number of fixations per trial (§3.3, §3.6).
5. Final target dwell time (§3.3, §3.6).

DATA QC NOTES
-------------
The merged eye-tracking CSV contains:
- Negative latencies (sentinel values for invalid/missing) -> set to NaN.
- Large missingness for dist_latency (expected when distractor absent).
- Many zeros for distractor dwell-time metrics (often "no distractor fixation").

Therefore, analyses use metric-specific trial inclusion criteria.

Usage:
    uv run python code/analyze_eyetracking.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import stats_helpers as sh

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_EXCLUDED_SUBS = ['7', '14', '17']
# Method screens sequences for runs of length >= 3 (31-subsequence floor across
# volatility regimes); rep=4 cells are sparse and unscreened, so analyses are
# restricted to rep 1-3.
MAX_DIST_REP = 3

VOL_ORDER = ['high', 'low']
PRESENT_ORDER = ['Absent', 'Present']


# ============================================================================
# QC + cleaning
# ============================================================================

def qc_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c]
        rows.append({
            'column': c,
            'n': int(s.notna().sum()),
            'missing_frac': float(s.isna().mean()),
            'min': float(np.nanmin(s.values)) if s.notna().any() else np.nan,
            'median': float(np.nanmedian(s.values)) if s.notna().any() else np.nan,
            'max': float(np.nanmax(s.values)) if s.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def clean_eyedata(dat: pd.DataFrame) -> pd.DataFrame:
    """Clean raw merged eye-tracking data.

    - Normalize subject IDs
    - Remove excluded subjects
    - Replace invalid sentinel values:
        * negative latencies -> NaN
        * distractor-related metrics when distractor absent -> NaN
    """
    dat = dat.copy()

    dat['sub'] = dat['sub'].astype(str).str.replace(r'\D', '', regex=True)

    if 'dist_present' in dat.columns:
        dat['dist_present'] = dat['dist_present'].astype(str)

    for col in ['tar_latency', 'dist_latency', 'first_fix_latency']:
        if col in dat.columns:
            dat.loc[dat[col] < 0, col] = np.nan

    if 'dist_present' in dat.columns:
        absent = dat['dist_present'].str.lower().eq('absent')
        for col in ['dist_latency', 'fdfixdur', 'mdfixdur', 'dnfix']:
            if col in dat.columns:
                dat.loc[absent, col] = np.nan

    return dat


def load_and_preprocess(
    data_path: Path,
    excluded_subs: list[str] = DEFAULT_EXCLUDED_SUBS,
    max_dist_rep: int = MAX_DIST_REP,
) -> tuple[pd.DataFrame, dict]:
    """Load + clean + apply basic trial filters.

    Base trial filters (apply to all analyses):
    - exclude subjects
    - keep correct trials
    - keep dist_rep <= max_dist_rep

    Metric-specific NaN handling is done inside each analysis.
    """
    raw = pd.read_csv(data_path)

    raw['sub'] = raw['sub'].astype(str).str.replace(r'\D', '', regex=True)
    if excluded_subs:
        raw = raw[~raw['sub'].isin(excluded_subs)].copy()

    qc_cols = [
        'rt', 'tar_latency', 'dist_latency', 'first_fix_latency',
        'fdfixdur', 'ftfixdur', 'final_target_dwell_time', 'snfix'
    ]
    qc_before = qc_table(raw, [c for c in qc_cols if c in raw.columns])

    dat = clean_eyedata(raw)
    qc_after_clean = qc_table(dat, [c for c in qc_cols if c in dat.columns])

    if 'outlier' in dat.columns:
        dat = dat[dat['outlier'] == 0].copy()
    dat = dat[dat['correct'] == 1].copy()
    dat = dat[dat['dist_rep'] <= max_dist_rep].copy()

    dat['rt_ms'] = dat['rt'] * 1000

    meta = {
        'qc_before': qc_before,
        'qc_after_clean': qc_after_clean,
        'n_raw': int(len(raw)),
        'n_after_base_filters': int(len(dat)),
        'n_subs': int(dat['sub'].nunique()),
    }
    return dat, meta


def write_qc_report(meta: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append('# Eye-tracking QC report')
    lines.append('')
    lines.append(f"- n_raw (after subject exclusion): {meta['n_raw']}")
    lines.append(f"- n_after_base_filters (correct + outlier==0 + dist_rep<=max): {meta['n_after_base_filters']}")
    lines.append(f"- n_subjects: {meta['n_subs']}")
    lines.append('')
    lines.append('## QC before cleaning')
    lines.append(meta['qc_before'].to_markdown(index=False))
    lines.append('')
    lines.append('## QC after cleaning (sentinel masking)')
    lines.append(meta['qc_after_clean'].to_markdown(index=False))
    lines.append('')
    (out_dir / 'qc_report.md').write_text('\n'.join(lines))


# ============================================================================
# Aggregation
# ============================================================================

def aggregate_by_condition(dat: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trial-level data to subject-level means per condition.

    Grouping: dist_rep × volatility × sub × dist_present
    """

    agg = dat.groupby(['dist_rep', 'volatility', 'sub', 'dist_present']).agg({
        'rt_ms': 'mean',
        'first_fix': [
            lambda x: (x == 'Target').mean(),
            lambda x: (x == 'Dist').mean(),
            lambda x: (x == 'Non-target').mean(),
        ],
        'tar_latency': 'mean',
        'dist_latency': 'mean',
        'first_fix_latency': 'mean',
        'fdfixdur': 'mean',
        'ftfixdur': 'mean',
        'final_target_dwell_time': 'mean',
        'snfix': 'mean',
    })

    agg.columns = [
        'rt_ms', 'ftfix_prop', 'fdfix_prop', 'fntfix_prop',
        'tar_latency', 'dist_latency', 'first_fix_latency',
        'fdfixdur', 'ftfixdur', 'final_target_dwell_time', 'snfix'
    ]

    return agg.reset_index()


# ============================================================================
# Analyses
# ============================================================================

def analyze_first_saccade(dat_agg: pd.DataFrame) -> dict:
    """First-saccade proportions to Target/Distractor/Non-target (§3.2/§3.5/§3.7)."""
    results = {}

    for dv in ['ftfix_prop', 'fdfix_prop', 'fntfix_prop']:
        sub_agg = dat_agg.groupby(['sub', 'volatility', 'dist_present'], as_index=False).agg(
            **{dv: (dv, 'mean')}
        )
        results[f'aov_{dv}_global'] = sh.rm_anova(sub_agg, dv=dv, within=['volatility', 'dist_present'], subject='sub')

    dat_present = dat_agg[dat_agg['dist_rep'] > 0].copy()
    for dv in ['ftfix_prop', 'fdfix_prop', 'fntfix_prop']:
        sub_rep = dat_present.groupby(['sub', 'volatility', 'dist_rep'], as_index=False).agg(
            **{dv: (dv, 'mean')}
        )
        results[f'aov_{dv}_repetition'] = sh.rm_anova(sub_rep, dv=dv, within=['volatility', 'dist_rep'], subject='sub')

    return results


def analyze_target_latency(dat_agg: pd.DataFrame) -> dict:
    """Target-fixation latency (§3.3/§3.6)."""
    results = {}

    sub_agg = dat_agg.groupby(['sub', 'volatility', 'dist_present'], as_index=False).agg(
        tar_latency=('tar_latency', 'mean')
    ).dropna(subset=['tar_latency'])

    results['aov_tar_latency_global'] = sh.rm_anova(
        sub_agg, dv='tar_latency', within=['volatility', 'dist_present'], subject='sub'
    )

    dat_present = dat_agg[dat_agg['dist_rep'] > 0].copy()
    sub_rep = dat_present.groupby(['sub', 'volatility', 'dist_rep'], as_index=False).agg(
        tar_latency=('tar_latency', 'mean')
    ).dropna(subset=['tar_latency'])

    results['aov_tar_latency_repetition'] = sh.rm_anova(
        sub_rep, dv='tar_latency', within=['volatility', 'dist_rep'], subject='sub'
    )

    return results


def analyze_distractor_dwell(dat: pd.DataFrame) -> dict:
    """Distractor dwell time on present trials with valid distractor fixations (§S3)."""
    results = {}

    trial = dat.copy()
    trial = trial[trial['dist_present'].str.lower() == 'present']
    trial = trial[(trial['fdfixdur'].notna()) & (trial['fdfixdur'] > 0)]

    sub_rep = trial.groupby(['sub', 'volatility', 'dist_rep'], as_index=False).agg(
        fdfixdur=('fdfixdur', 'mean')
    )
    sub_rep = sub_rep[sub_rep['dist_rep'] > 0]

    results['aov_fdfixdur_repetition'] = sh.rm_anova(
        sub_rep, dv='fdfixdur', within=['volatility', 'dist_rep'], subject='sub'
    )

    return results


def analyze_fixation_count(dat_agg: pd.DataFrame) -> dict:
    """Number of fixations per trial (§3.3/§3.6)."""
    results = {}

    sub_agg = dat_agg.groupby(['sub', 'volatility', 'dist_present'], as_index=False).agg(
        snfix=('snfix', 'mean')
    )

    results['aov_snfix_global'] = sh.rm_anova(sub_agg, dv='snfix', within=['volatility', 'dist_present'], subject='sub')

    dat_present = dat_agg[dat_agg['dist_rep'] > 0]
    sub_rep = dat_present.groupby(['sub', 'volatility', 'dist_rep'], as_index=False).agg(snfix=('snfix', 'mean'))
    results['aov_snfix_repetition'] = sh.rm_anova(sub_rep, dv='snfix', within=['volatility', 'dist_rep'], subject='sub')

    return results


def analyze_final_target_dwell(dat_agg: pd.DataFrame) -> dict:
    """Final target dwell time (§3.3/§3.6)."""
    results = {}

    sub_agg = dat_agg.groupby(['sub', 'volatility', 'dist_present'], as_index=False).agg(
        final_target_dwell_time=('final_target_dwell_time', 'mean')
    )

    results['aov_final_dwell_global'] = sh.rm_anova(
        sub_agg, dv='final_target_dwell_time', within=['volatility', 'dist_present'], subject='sub'
    )

    sub_rep = dat_agg.groupby(['sub', 'volatility', 'dist_rep'], as_index=False).agg(
        final_target_dwell_time=('final_target_dwell_time', 'mean')
    )

    results['aov_final_dwell_repetition'] = sh.rm_anova(
        sub_rep, dv='final_target_dwell_time', within=['volatility', 'dist_rep'], subject='sub'
    )

    return results


# ============================================================================
# Saving
# ============================================================================

def save_results(results: dict, out_dir: Path):
    for name, df in results.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(out_dir / f'{name}.csv', index=True)

    lines = ['# Eye-tracking Analysis Results\n']
    for name, df in results.items():
        if isinstance(df, pd.DataFrame):
            lines.append(f'\n## {name}\n')
            lines.append(df.to_markdown())
            lines.append('')
    (out_dir / 'results_summary.md').write_text('\n'.join(lines))


# ============================================================================
# Main
# ============================================================================

def main():
    _ROOT = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Eye-tracking analysis for volatility study')
    parser.add_argument('--data', type=Path, default=_ROOT / 'data' / 'eyetracking_all_recovered.csv')
    parser.add_argument('--out', type=Path, default=_ROOT / 'results' / 'eyetracking')
    parser.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDED_SUBS)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print('Loading + preprocessing...')
    dat, meta = load_and_preprocess(args.data, args.exclude)
    write_qc_report(meta, args.out)

    print('Aggregating...')
    dat_agg = aggregate_by_condition(dat)

    all_results = {}

    print('§3.2/§3.5/§3.7: first-saccade proportions')
    all_results.update(analyze_first_saccade(dat_agg))

    print('§3.3/§3.6: target latency')
    all_results.update(analyze_target_latency(dat_agg))

    print('§S3: distractor dwell time (strict inclusion)')
    all_results.update(analyze_distractor_dwell(dat))

    print('§3.3/§3.6: fixation count')
    all_results.update(analyze_fixation_count(dat_agg))

    print('§3.3/§3.6: final target dwell')
    all_results.update(analyze_final_target_dwell(dat_agg))

    save_results(all_results, args.out)
    print(f'Done. Tables in {args.out}')


if __name__ == '__main__':
    main()
