"""Step 4c. NSHM 2023 fault-system ground motion at 475/2475 yr from M>=6.5 ruptures only, per site and IMT,
by log-log interpolation of the M>=6.5 fault exceedance rate across the three fetched levels.
lo = 6.4-6.6 bin excluded, hi = included, mid = half (default).
Reads and writes $RSQSIM_WORK/nshm2023/disagg/ (nshm_fault_mag_split.csv -> nshm_fault_M6p5_iml.csv)."""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths as P
d = pd.read_csv(P.NSHM_DISAGG / "nshm_fault_mag_split.csv")
# "Fault sources alone" in the paper = Total - Grid (FaultSystem + FaultCluster + Interface + Slab).
# Interface/Slab are not in fault_pct; their share = 100 - fault_pct - grid_pct, counted as M>=6.5
# (Cascadia interface ruptures are M>=7.9; slab is <0.4% where present).
d["other_pct"] = (100 - d.fault_pct - d.grid_pct).clip(lower=0)
d["fault_rate"] = d.total_rate * (100 - d.grid_pct) / 100
for tag, w in (("lo", 0.0), ("mid", 0.5), ("hi", 1.0)):
    d[f"rate_{tag}"] = d.total_rate * (d.fault_pct_gt6p6 + w * d.fault_pct_bin6p5 + d.other_pct) / 100
out = []
for key, g in d.groupby(["region", "lon", "lat", "rp", "im"]):
    g = g.sort_values("iml_g"); target = 1 / key[3]
    rec = dict(zip(["region", "lon", "lat", "rp", "im"], key))
    rec["check_fault_rate_x_rp_at_f1"] = float(g[g.factor == 1.0].fault_rate.iloc[0] * key[3])
    rec["m65_share_of_fault_rate_at_f1"] = float(g[g.factor == 1.0].rate_mid.iloc[0] / g[g.factor == 1.0].fault_rate.iloc[0])
    for tag in ("lo", "mid", "hi"):
        x, y = np.log(g.iml_g.values), np.log(g[f"rate_{tag}"].values)
        rec[f"extrap_{tag}"] = not (y.min() <= np.log(target) <= y.max())
        # rate decreases with iml -> interpolate on reversed arrays (linear extrapolation if needed)
        xs, ys = x[::-1], y[::-1]
        i = np.clip(np.searchsorted(ys, np.log(target)), 1, len(ys) - 1)
        t = (np.log(target) - ys[i-1]) / (ys[i] - ys[i-1])
        rec[f"nshm_fault_M6p5_{tag}_g"] = float(np.exp(xs[i-1] + t * (xs[i] - xs[i-1])))
    rec["nshm_fault_all_g"] = float(g[g.factor == 1.0].iml_g.iloc[0])
    out.append(rec)
o = pd.DataFrame(out); o.to_csv(P.NSHM_DISAGG / "nshm_fault_M6p5_iml.csv", index=False)
print(o.groupby(["region", "rp", "im"]).agg(check=("check_fault_rate_x_rp_at_f1", "mean"),
      m65_share=("m65_share_of_fault_rate_at_f1", "mean"), extrap=("extrap_mid", "sum"),
      ratio_M65_to_all=("nshm_fault_M6p5_mid_g", lambda s: (s / o.loc[s.index, "nshm_fault_all_g"]).mean())).round(3).to_string())
