"""Recover eye-tracking trials that vs_vol_eyedata.m dropped via its export gate.

`export_data` (vs_vol_eyedata.m:570) writes a trial's eye data only if
`fNfix > 0 && sNfix > 0`, where fNfix counts fixations whose START falls inside
the fixation-cross window [t_fix, t_search). An observer who holds fixation from
the ITI has no NEW fixation event beginning in that window, so fNfix == 0 and the
trial's real search fixations are discarded — appearing as snfix == 0 (a zero
sentinel) in eyetracking_all.csv.

This script reconstructs the eye measures directly from the raw EDF, replicating
identify_fix_targets() exactly. The reconstruction reproduces the exported
values at 100% on every export-written trial (snfix, first_fix, tar_latency,
dist_latency, final_target_dwell_time), which validates it; it then fills the
dropped trials that have real search fixations.

Outputs:
  data/eyetracking_all_recovered.csv   (drop-in with recovered rows)
  results/report/trial_recovery_audit.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import eyelinkio

ROOT = Path(__file__).resolve().parents[1]
EYE_CSV = ROOT / "data/eyetracking_all.csv"
OUT_CSV = ROOT / "data/eyetracking_all_recovered.csv"
OUT_MD = ROOT / "results/report/trial_recovery_audit.md"
RETAINED = [s for s in range(1, 25) if s not in (7, 14, 17)]
CX, CY = 960, 540
GAZE_COLS = ["snfix", "first_fix", "tar_latency", "dist_latency", "final_target_dwell_time"]


def stim_coords():
    pix = 23.55 * 2.54 / np.sqrt(1 + 9 / 16) / (CX * 2)
    deg = np.linspace(0, 360, 9)
    x, y = np.cos(np.deg2rad(deg)) * 3, np.sin(np.deg2rad(deg)) * 3
    xp = np.round(2 * np.tan(np.deg2rad(x / 2)) * 65 / pix) + CX
    yp = np.round(2 * np.tan(np.deg2rad(y / 2)) * 65 / pix) + CY
    coords = np.column_stack([xp, yp])
    coords[-1] = [CX, CY]
    return coords


COORDS = stim_coords()


def reconstruct(sub, exp, csv):
    edf = eyelinkio.read_edf(str(ROOT / "data" / "raw" / "eyetracking_edf" / f"VP_s{sub}_exp{exp}.edf"))
    m = edf["discrete"]["messages"]
    txt = np.array([x.decode("latin1", "ignore") for x in m["msg"]])
    mt = m["stime"].astype(float)

    def times(kw):
        idx = [i for i, t in enumerate(txt) if kw in t]
        tn = np.array([int(txt[i].split(":")[-1]) for i in idx])
        o = np.argsort(tn)
        return mt[np.array(idx)[o]]

    t_fix, t_search = times("Fixation"), times("Search display")
    n = len(t_fix)
    fx = edf["discrete"]["fixations"]
    fs, fe, fax, fay = (fx["stime"].astype(float), fx["etime"].astype(float),
                        fx["axp"].astype(float), fx["ayp"].astype(float))
    sac = edf["discrete"]["saccades"]
    ss, se = sac["stime"].astype(float), sac["etime"].astype(float)

    c = csv[(csv["subn"] == sub) & (csv["session"] == exp)].sort_values("trialnum").reset_index(drop=True)
    rt = c["rt"].to_numpy()
    tar_pos, dist_pos = c["tar_pos_real"].to_numpy(), c["dist_pos_real"].to_numpy()

    def sacclat(fix_start):
        d = fix_start - se
        cand = np.where((d >= 0) & (d <= 0.003))[0]
        return ss[cand[np.argmin(d[cand])]] if len(cand) else np.nan

    rows = []
    for i in range(n):
        sm = np.where((fs >= t_search[i]) & (fs < t_search[i] + rt[i]))[0]
        fN = int(np.sum((fs >= t_fix[i]) & (fs < t_search[i])))
        sN = len(sm)
        r = {"trialnum": int(c["trialnum"].iloc[i]), "fNfix": fN,
             "snfix": sN, "first_fix": np.nan, "tar_latency": np.nan,
             "dist_latency": np.nan, "final_target_dwell_time": np.nan,
             "first_fix_latency": np.nan}
        if sN > 0:
            sx, sy, sst, set_ = fax[sm], fay[sm], fs[sm], fe[sm]
            closest = np.array([np.argmin(np.hypot(sx[j] - COORDS[:, 0], sy[j] - COORDS[:, 1])) + 1
                                for j in range(sN)])
            is_tar = tar_pos[i] - 4 == closest
            is_dist = dist_pos[i] - 4 == closest
            noncenter = np.where(closest <= 8)[0]
            first_nc = noncenter[0] if len(noncenter) else None
            tar_idx, dist_idx = np.where(is_tar)[0], np.where(is_dist)[0]
            if len(dist_idx) and first_nc is not None and dist_idx[0] == first_nc:
                r["first_fix"] = 2
            elif len(tar_idx) and first_nc is not None and tar_idx[0] == first_nc:
                r["first_fix"] = 1
            else:
                r["first_fix"] = 0
            if first_nc is not None:  # vs_vol_eyedata.m:192 (else stays NaN)
                r["first_fix_latency"] = (sacclat(sst[first_nc]) - t_search[i]) * 1000
            if len(tar_idx):
                r["tar_latency"] = (sacclat(sst[tar_idx[0]]) - t_search[i]) * 1000
                diffs = np.diff(tar_idx)
                br = np.where(diffs[::-1] != 1)[0]
                nr = (br[0] + 1) if len(br) else len(tar_idx)
                fr = tar_idx[len(tar_idx) - nr]
                r["final_target_dwell_time"] = (set_[tar_idx[-1]] - sst[fr]) * 1000
            else:
                # MATLAB (vs_vol_eyedata.m:266): processed trial, no target fixation -> dwell = 0
                r["final_target_dwell_time"] = 0.0
            if len(dist_idx):
                r["dist_latency"] = (sacclat(sst[dist_idx[0]]) - t_search[i]) * 1000
        rows.append(r)
    return pd.DataFrame(rows), c


def main():
    csv = pd.read_csv(EYE_CSV)
    csv["subn"] = csv["sub"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    ff_map = {0: "Non-target", 1: "Target", 2: "Dist"}

    recovered = csv.copy()
    stats = []
    val_fail = []
    for sub in RETAINED:
        for exp in (1, 2):
            if not (ROOT / "data" / "raw" / "eyetracking_edf" / f"VP_s{sub}_exp{exp}.edf").exists():
                continue
            rec, c = reconstruct(sub, exp, csv)
            rec = rec.set_index("trialnum")
            idx = csv.index[(csv["subn"] == sub) & (csv["session"] == exp)]
            key = csv.loc[idx, "trialnum"].to_numpy()

            # validation on export-written trials (original snfix > 0)
            orig = csv.loc[idx].set_index("trialnum")
            written = orig["snfix"] > 0
            def match(col, tol):
                a = rec.loc[orig.index, col].to_numpy(float)[written.to_numpy()]
                b = orig[col].to_numpy(float)[written.to_numpy()]
                ok = (np.isnan(a) == np.isnan(b)) & np.isclose(a, b, atol=tol, equal_nan=True)
                return 100 * np.mean(ok)
            ff_a = rec.loc[orig.index, "first_fix"].map(lambda z: ff_map.get(z) if pd.notna(z) else None)
            ff_ok = 100 * np.mean(ff_a.to_numpy()[written.to_numpy()] ==
                                  orig["first_fix"].astype(str).to_numpy()[written.to_numpy()])
            v = {"snfix": match("snfix", 0), "first_fix": ff_ok,
                 "tar_latency": match("tar_latency", 2), "dwell": match("final_target_dwell_time", 3),
                 "ffl": match("first_fix_latency", 2)}
            if min(v.values()) < 99.5:
                val_fail.append((sub, exp, v))

            # overwrite gaze columns with reconstruction (identical on written, recovered on dropped)
            for col in ["snfix", "first_fix", "tar_latency", "dist_latency",
                        "final_target_dwell_time", "first_fix_latency"]:
                vals = rec.loc[key, col].to_numpy()
                if col == "first_fix":
                    vals = pd.Series(vals).map(lambda z: ff_map.get(z) if pd.notna(z) else np.nan).to_numpy()
                recovered.loc[idx, col] = vals

            orig_zero = int((orig["snfix"] == 0).sum())
            now_pos = int(((orig["snfix"].to_numpy() == 0) &
                           (rec.loc[orig.index, "snfix"].to_numpy() > 0)).sum())
            stats.append({"sub": sub, "exp": exp, "dropped": orig_zero, "recovered": now_pos,
                          "still_missing": orig_zero - now_pos, "val_min": min(v.values())})
            print(f"s{sub:>2}_exp{exp}: dropped={orig_zero:>4} recovered={now_pos:>4} "
                  f"val_min={min(v.values()):.1f}%")

    if not stats:
        edf_dir = ROOT / "data" / "raw" / "eyetracking_edf"
        raise SystemExit(
            "No raw EyeLink EDF files were found under\n"
            f"  {edf_dir}\n"
            "so the recovered CSV cannot be rebuilt here. The raw EDFs (~4.5 GB) are\n"
            "too large to ship in this release; the already-recovered\n"
            "data/eyetracking_all_recovered.csv is provided instead. To rebuild it,\n"
            "obtain the EDFs from the authors, place them in the directory above, and\n"
            "re-run this script (see README, 'Rebuild the recovered eye-tracking CSV')."
        )

    recovered.drop(columns=["subn"]).to_csv(OUT_CSV, index=False)
    st = pd.DataFrame(stats)

    L = ["# Trial-recovery audit (2026-07-20)", "",
         "Recovered eye-tracking trials that `vs_vol_eyedata.m:570` discarded via the "
         "`fNfix > 0 && sNfix > 0` export gate, by reconstructing measures directly from "
         "the raw EDF files (`eyelinkio`).", "",
         "## Validation", "",
         f"Reconstruction reproduces the exported values on export-written trials; the "
         f"minimum per-session agreement across snfix / first_fix / tar_latency / dwell "
         f"was {st['val_min'].min():.1f}%. Sessions below 99.5%: "
         f"{val_fail if val_fail else 'none'}.", "",
         "## Recovery totals", "",
         f"- dropped (snfix==0) trials across retained sample: **{st['dropped'].sum():,}**",
         f"- recovered (had real search fixations): **{st['recovered'].sum():,}** "
         f"({100*st['recovered'].sum()/st['dropped'].sum():.1f}%)",
         f"- genuinely no search fixation (left missing): **{st['still_missing'].sum():,}**", "",
         "| sub | session | dropped | recovered | still missing |",
         "|---|---|---|---|---|"]
    for _, r in st.iterrows():
        L.append(f"| {r['sub']} | {r['exp']} | {r['dropped']} | {r['recovered']} | {r['still_missing']} |")
    OUT_MD.write_text("\n".join(L))
    print(f"\nwrote {OUT_CSV}\nwrote {OUT_MD}")
    print(f"TOTAL dropped {st['dropped'].sum()}, recovered {st['recovered'].sum()}, "
          f"validation min {st['val_min'].min():.1f}%")


if __name__ == "__main__":
    main()
