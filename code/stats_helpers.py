"""Statistical helper functions (pandas 3.x compatible).

Why this exists:
- pingouin 0.5.5 currently breaks under pandas 3.0 for rm_anova
- statsmodels' AnovaRM is stable, but requires *balanced* repeated-measures data

Approach:
- Use statsmodels.AnovaRM
- If the design is unbalanced, automatically restrict to subjects with complete
  data across all within-subject cells (listwise deletion) and report counts.

This matches common practice for RM-ANOVA; if you want to keep all subjects,
use mixed-effects models instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.anova import AnovaRM


def _complete_subjects(data: pd.DataFrame, within: list[str], subject: str, dv: str) -> tuple[pd.DataFrame, dict]:
    """Return data restricted to subjects with complete data across all within cells."""

    d = data[[subject, dv] + within].copy()
    # Drop rows with missing dv or within
    d = d.dropna(subset=[dv] + within)

    # All possible within-cell combinations observed in the dataset
    cells = d[within].drop_duplicates()
    n_cells = len(cells)

    # Count how many unique cells each subject has
    subj_cells = d.drop_duplicates([subject] + within).groupby(subject).size()
    keep = subj_cells[subj_cells == n_cells].index

    meta = {
        'n_cells_required': int(n_cells),
        'n_subjects_before': int(d[subject].nunique()),
        'n_subjects_after': int(len(keep)),
    }

    d_bal = d[d[subject].isin(keep)].copy()
    return d_bal, meta


def rm_anova(data: pd.DataFrame, dv: str, within: list[str], subject: str) -> pd.DataFrame:
    """Repeated-measures ANOVA using statsmodels.AnovaRM.

    Returns an ANOVA table with columns: F, DF1, DF2, p-unc, np2.
    If unbalanced, automatically balances by dropping incomplete subjects.
    """

    data = data.copy()
    for w in within:
        data[w] = data[w].astype('category')

    # Balance if needed
    balanced, meta = _complete_subjects(data, within=within, subject=subject, dv=dv)

    # Fit
    try:
        model = AnovaRM(balanced, dv, subject, within=within)
        res = model.fit()

        table = res.anova_table.copy()
        # partial eta squared
        table['np2'] = table['F Value'] * table['Num DF'] / (
            table['F Value'] * table['Num DF'] + table['Den DF']
        )

        table = table.rename(columns={
            'F Value': 'F',
            'Pr > F': 'p-unc',
            'Num DF': 'DF1',
            'Den DF': 'DF2',
        })
        table = table[['F', 'DF1', 'DF2', 'p-unc', 'np2']].round(3)

        # Attach balancing info as attributes (optional)
        table.attrs['balance_info'] = meta
        return table

    except Exception as e:
        # Return informative table
        out = pd.DataFrame({'F': [np.nan], 'DF1': [np.nan], 'DF2': [np.nan], 'p-unc': [np.nan], 'np2': [np.nan]}, index=['ERROR'])
        out.attrs['error'] = str(e)
        out.attrs['balance_info'] = meta
        return out


# Optional: pingouin-based pairwise tests (safe for pandas 3)
import pingouin as pg


def pairwise_tests(data: pd.DataFrame, dv: str, within: str, subject: str,
                   padjust: str = 'holm', effsize: str = 'cohen') -> pd.DataFrame:
    try:
        return pg.pairwise_tests(
            data=data, dv=dv, within=within, subject=subject,
            padjust=padjust, effsize=effsize
        ).round(3)
    except Exception as e:
        df = pd.DataFrame()
        df.attrs['error'] = str(e)
        return df


def ttest_paired(data: pd.DataFrame, dv: str, within: str, subject: str) -> pd.DataFrame:
    levels = pd.unique(data[within])
    if len(levels) != 2:
        raise ValueError(f"Expected 2 levels, got {len(levels)}")

    a = data[data[within] == levels[0]].set_index(subject)[dv]
    b = data[data[within] == levels[1]].set_index(subject)[dv]

    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]

    return pg.ttest(a, b, paired=True).round(3)
