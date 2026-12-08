"""Shaw et al. (2018)-style comparison: RSQSim-based hazard from M>=6.5 ruptures vs NSHM 2023 fault-system
hazard from M>=6.5 ruptures (USGS disaggregation). Site mean = mean over 14 sequential windows of the per-window
GM at 10%/2% in 50 yr (same as mean_variance_analysis.py). Writes M6p5_comparison.csv and per-site file."""
import numpy as np, pandas as pd, pathlib
R = pathlib.Path(__file__).resolve().parent.parent
COL = {475: "GM at 10.0% in 50yr (g)", 2475: "GM at 2.0% in 50yr (g)"}
IMS = {"pga": "PGA", "sa0p2": "SA0P2", "sa1p0": "SA1P0"}

def site_means(run, region, im):
    files = sorted((R / run / f"{region}_{im}" / "sequential" / "visualizations" / "gis").glob("hazard_results_for_gis_window_*.csv"))
    assert len(files) == 14, (run, region, im, len(files))
    d = pd.concat([pd.read_csv(f).assign(w=i) for i, f in enumerate(files)])
    g = d.groupby(["Longitude", "Latitude"])
    out = pd.DataFrame({f"m{rp}": g[c].mean() for rp, c in COL.items()})
    for rp, c in COL.items():
        out[f"cov{rp}"] = g[c].std(ddof=1) / g[c].mean()
    out = out.reset_index().rename(columns={"Longitude": "lon", "Latitude": "lat"})
    out["lon"], out["lat"] = out.lon.round(3), out.lat.round(3)
    return out

nshm = pd.read_csv(R / "window_rework_2026-12_M6p5/nshm_disagg/nshm_fault_M6p5_iml.csv")
nshm["lon"], nshm["lat"] = nshm.lon.round(3), nshm.lat.round(3)
gs = pd.read_csv(R / "post_exam_2026-09/A_offfault_contribution/hazard_level/gridded_share_by_site.csv")
gs["lon"], gs["lat"] = gs.lon.round(3), gs.lat.round(3)
rows, persite = [], []
for region in ("los_angeles", "san_francisco"):
    for im, IM in IMS.items():
        allm = site_means("cluster_run_2026-11_300km", region, im)
        m65 = site_means("cluster_run_2026-12_M6p5", region, im)
        for rp in (475, 2475):
            n = nshm[(nshm.region == region) & (nshm.im == IM) & (nshm.rp == rp)]
            t = gs[(gs.region == region) & (gs.im == IM) & (gs.rp == rp)][["lon", "lat", "nshm_total", "nshm_no_grid", "rsqsim"]]
            x = (t.merge(allm[["lon", "lat", f"m{rp}"]].rename(columns={f"m{rp}": "rsq_all"}), on=["lon", "lat"])
                  .merge(m65[["lon", "lat", f"m{rp}", f"cov{rp}"]].rename(columns={f"m{rp}": "rsq_m65", f"cov{rp}": "cov_m65"}), on=["lon", "lat"])
                  .merge(n[["lon", "lat", "nshm_fault_M6p5_lo_g", "nshm_fault_M6p5_mid_g", "nshm_fault_M6p5_hi_g"]], on=["lon", "lat"]))
            L = lambda a, b: np.log(x[a] / x[b])
            rec = dict(region=region, im=IM, rp=rp, n_sites=len(x),
                       check_prod_mean_vs_gridded_share_file=float((x.rsq_all / x.rsqsim - 1).abs().max()),
                       abs_ln_all_vs_fault=float(L("rsq_all", "nshm_no_grid").abs().mean()),
                       pct_all_vs_fault=float((x.rsq_all / x.nshm_no_grid - 1).mean() * 100),
                       abs_ln_m65_vs_fault_m65=float(L("rsq_m65", "nshm_fault_M6p5_mid_g").abs().mean()),
                       abs_ln_m65_vs_fault_m65_lo=float(L("rsq_m65", "nshm_fault_M6p5_lo_g").abs().mean()),
                       abs_ln_m65_vs_fault_m65_hi=float(L("rsq_m65", "nshm_fault_M6p5_hi_g").abs().mean()),
                       pct_m65_vs_fault_m65=float((x.rsq_m65 / x.nshm_fault_M6p5_mid_g - 1).mean() * 100),
                       rsq_m65_over_all=float((x.rsq_m65 / x.rsq_all).mean()),
                       nshm_m65_over_all=float((x.nshm_fault_M6p5_mid_g / x.nshm_no_grid).mean()),
                       mean_window_cov_m65_pct=float(x.cov_m65.mean() * 100))
            rows.append(rec)
            persite.append(x.assign(region=region, im=IM, rp=rp))
o = pd.DataFrame(rows)
o.to_csv(R / "analysis_2026-12_M6p5/M6p5_comparison.csv", index=False)
pd.concat(persite).to_csv(R / "analysis_2026-12_M6p5/M6p5_comparison_by_site.csv", index=False)
pd.set_option("display.width", 250)
print(o.round(3).to_string())
