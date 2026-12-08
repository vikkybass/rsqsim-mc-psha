"""Every hazard number reported in Chapter 1 / the BSSA manuscript, from the new 300-km run
(analysis_results/) and the archived polygon run (_archive_2026-11-25_polygon_run/), side by side.
Run from rsqsim_mc/Results with base python:  ~/anaconda3/bin/python analysis_2026-11_300km/compare_runs.py"""
import os, pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {"polygon": "_archive_2026-11-25_polygon_run/analysis_results", "300km": "analysis_results"}
REG = {"LA": "los_angeles", "SF": "san_francisco"}; IMS = ["PGA", "SA0P2", "SA1P0"]; RPS = [475, 975, 2475]
CITIES = {"LA": [("San Bernardino", 34.115, -117.3), ("Pasadena", 34.115, -118.1), ("Downtown LA", 34.015, -118.2),
                 ("Long Beach", 33.815, -118.2), ("Victorville", 34.515, -117.3)],
          "SF": [("Hayward", 37.7, -122.1), ("Gilroy", 37.0, -121.6), ("Berkeley", 37.9, -122.3),
                 ("San Francisco", 37.8, -122.4), ("Stockton", 38.0, -121.3)]}
def load(run, reg, mode, im):
    return pd.read_csv(f"{RUNS[run]}/{REG[reg]}/{mode}/{im}/arcgis_data_{mode}_{im}.csv")
grid = pd.read_csv("post_exam_2026-09/A_offfault_contribution/hazard_level/gridded_share_by_site.csv")
IMMAP = {"PGA": "PGA", "SA0P2": "SA0P2", "SA1P0": "SA1P0"}
rows = []
for run in RUNS:
    for reg in REG:
        for im in IMS:
            s, r = load(run, reg, "sequential", im), load(run, reg, "random", im)
            for rp in RPS:
                m, u, sd = s[f"mean_{rp}yr"], s[f"usgs_{rp}yr"], s[f"std_{rp}yr"]
                ratio = m / u; z = (u - m).abs() / sd
                g = grid[(grid.region == REG[reg]) & (grid.im == IMMAP[im]) & (grid.rp == rp)]
                gg = s[["Longitude", "Latitude", f"mean_{rp}yr"]].merge(
                    g[["lon", "lat", "nshm_total", "nshm_no_grid"]].round(3),
                    left_on=[s.Longitude.round(3), s.Latitude.round(3)], right_on=["lon", "lat"])
                rows.append(dict(run=run, reg=reg, im=im, rp=rp,
                    rsq_mean=m.mean(), nshm_mean=u.mean(),
                    diff_pct=100*(ratio-1).mean(), median_diff_pct=100*(ratio-1).median(),
                    pct_below=100*(ratio < 1).mean(), mean_ratio=ratio.mean(),
                    within20=100*((ratio-1).abs() <= 0.2).mean(), within2s=100*(z <= 2).mean(),
                    cov_seq=100*(sd/m).mean(), cov_rand=100*(r[f"std_{rp}yr"]/r[f"mean_{rp}yr"]).mean(),
                    ratio_rand=(r[f"mean_{rp}yr"]/r[f"usgs_{rp}yr"]).mean(),
                    var_mean=(sd**2).mean(), var_median=(sd**2).median(), max_ratio=ratio.max(),
                    vs_faults_only=100*(gg[f"mean_{rp}yr"]/gg.nshm_no_grid-1).mean(),
                    pct_below_faults_only=100*(gg[f"mean_{rp}yr"] < gg.nshm_no_grid).mean(),
                    n_grid_matched=len(gg)))
T = pd.DataFrame(rows); T.to_csv(f"{HERE}/areawide_old_vs_new.csv", index=False)
pd.set_option("display.width", 250)
w = T.pivot_table(index=["reg", "im", "rp"], columns="run",
                  values=["diff_pct", "mean_ratio", "pct_below", "within20", "within2s", "cov_seq", "cov_rand", "vs_faults_only"])
print(w.round(2).to_string())
# named sites, PGA sequential
out = []
for run in RUNS:
    for reg in REG:
        d = load(run, reg, "sequential", "PGA")
        for name, la, lo in CITIES[reg]:
            i = ((d.Latitude-la)**2 + (d.Longitude-lo)**2).idxmin()
            for rp in RPS:
                m, u, sd = d.loc[i, f"mean_{rp}yr"], d.loc[i, f"usgs_{rp}yr"], d.loc[i, f"std_{rp}yr"]
                out.append(dict(run=run, site=name, rp=rp, rsq=m, sd=sd, nshm=u, diff_pct=100*(m/u-1), z=abs(m-u)/sd))
S = pd.DataFrame(out); S.to_csv(f"{HERE}/named_sites_old_vs_new.csv", index=False)
print("\nNamed sites, PGA (diff %, |diff|/sd)")
print(S.pivot_table(index=["site", "rp"], columns="run", values=["rsq", "sd", "nshm", "diff_pct", "z"], sort=False).round(3).to_string())
# Mojave 19 sites
for run in RUNS:
    d = load(run, "LA", "sequential", "PGA"); r = d.mean_2475yr/d.usgs_2475yr - 1
    box = d.Latitude.between(34.3, 34.6+1e-6) & d.Longitude.between(-118.1-1e-6, -117.5)
    print(f"\n{run}: Mojave box n={box.sum()} mean diff {100*r[box].mean():.1f}%  rest {100*r[~box].mean():.1f}%")
