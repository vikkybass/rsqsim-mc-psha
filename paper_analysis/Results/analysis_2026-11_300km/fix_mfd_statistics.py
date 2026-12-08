"""
Rebuild mfd_results/51kyr/mfd_statistics_{region}_{mode}.csv correctly (2026-11-26).

Bug in compute_mfd.compute_mfd_statistics_by_window (cluster copy in
'Relevant file from cluster/scripts/compute_mfd.py'): the loop ran over the bin EDGES
(MAG_BINS[:-1] = 5.0, 5.1, ...) but matched the per-window bin CENTRES (5.05, 5.15, ...)
with |diff| < 0.06, so every row pooled the 14 windows of TWO adjacent 0.1-M bins
(n_windows_with_events = 28). The std then included the rate difference between the
neighbouring bins, which inflated the window-to-window CoV (e.g. 10-20% instead of 2-4%
at M5.5-6.2; "57%/72%" peaks were artefacts).

This script recomputes the statistics from the saved per-window event catalogs
(catalog_events_{region}_{mode}.csv.gz, column window_id), one row per true bin, and
adds the window-to-window mean/std of the CUMULATIVE rate (rate of M >= bin minimum),
which plot_mfd.py now uses for the Figure 4 band instead of summing incremental stds.
Old files are kept as *.pooled_bug.csv.

Run from Results/:  ~/anaconda3/bin/python analysis_2026-11_300km/fix_mfd_statistics.py
"""
import os, shutil
import numpy as np, pandas as pd

D = "mfd_results/51kyr"
EDGES = np.round(np.arange(5.0, 9.5, 0.1), 2)
WINDOW_YR = 51002.42

for region in ["los_angeles", "san_francisco"]:
    for mode in ["sequential", "random"]:
        ev = pd.read_csv(f"{D}/catalog_events_{region}_{mode}.csv.gz", usecols=["Magnitude", "window_id"])
        wins = sorted(ev.window_id.unique())
        inc = np.array([np.histogram(ev.Magnitude[ev.window_id == w], bins=EDGES)[0] for w in wins]) / WINDOW_YR
        cum = inc[:, ::-1].cumsum(axis=1)[:, ::-1]
        rows = []
        for i in range(len(EDGES) - 1):
            n_with = int((inc[:, i] > 0).sum())
            if n_with == 0:
                continue
            rows.append({
                "magnitude_bin_center": round((EDGES[i] + EDGES[i + 1]) / 2, 2),
                "mean_annual_rate": inc[:, i].mean(),
                "std_annual_rate": inc[:, i].std(ddof=1),
                "median_annual_rate": float(np.median(inc[:, i])),
                "min_annual_rate": inc[:, i].min(),
                "max_annual_rate": inc[:, i].max(),
                "n_windows_with_events": n_with,
                "total_complete_windows": len(wins),
                "mean_ruptures_per_window": inc[:, i].mean() * WINDOW_YR,
                "mean_cumulative_rate": cum[:, i].mean(),
                "std_cumulative_rate": cum[:, i].std(ddof=1),
            })
        out = f"{D}/mfd_statistics_{region}_{mode}.csv"
        bak = out.replace(".csv", ".pooled_bug.csv")
        if not os.path.exists(bak):
            shutil.copy2(out, bak)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{region} {mode}: {len(wins)} windows, {len(rows)} bins -> {out}")
