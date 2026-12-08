"""Table 4 (BSSA): site-averaged mean |ln(RSQSim-based / NSHM 2023)| against the total NSHM 2023 hazard and
against the NSHM 2023 fault sources alone (total minus gridded), plus the signed mean percent differences.
RSQSim-based value = mean over the 14 sequential 300-km windows (analysis_results/<region>/sequential/<IM>/
arcgis_data_sequential_<IM>.csv). NSHM values from post_exam_2026-09/.../gridded_share_by_site.csv
(nshm_total, nshm_no_grid). Run from Results/:  python analysis_2026-11_300km/abs_ln_table4.py"""
import numpy as np, pandas as pd, pathlib
R = pathlib.Path(__file__).resolve().parent.parent
GS = pd.read_csv(R / "post_exam_2026-09/A_offfault_contribution/hazard_level/gridded_share_by_site.csv")
ROWS = [("los_angeles", "PGA", rp) for rp in (475, 975, 2475)] + [("los_angeles", "SA0P2", 2475), ("los_angeles", "SA1P0", 2475)]
ROWS += [("san_francisco", im, rp) for _, im, rp in ROWS]
out = []
for region, im, rp in ROWS:
    a = pd.read_csv(R / "analysis_results" / region / "sequential" / im / f"arcgis_data_sequential_{im}.csv")
    a = a.rename(columns={"Longitude": "lon", "Latitude": "lat"})[["lon", "lat", f"mean_{rp}yr"]]
    g = GS[(GS.region == region) & (GS.im == im) & (GS.rp == rp)][["lon", "lat", "nshm_total", "nshm_no_grid"]]
    for d in (a, g):
        d["lon"], d["lat"] = d.lon.round(3), d.lat.round(3)
    x = a.merge(g, on=["lon", "lat"]); r = x[f"mean_{rp}yr"]
    out.append(dict(region=region, im=im, rp=rp, n_sites=len(x),
                    abs_ln_vs_total=np.log(r / x.nshm_total).abs().mean(),
                    abs_ln_vs_fault_only=np.log(r / x.nshm_no_grid).abs().mean(),
                    pct_vs_total=((r / x.nshm_total - 1) * 100).mean(),
                    pct_vs_fault_only=((r / x.nshm_no_grid - 1) * 100).mean()))
o = pd.DataFrame(out)
o.to_csv(pathlib.Path(__file__).parent / "abs_ln_table4_regenerated.csv", index=False)
print(o.round(3).to_string(index=False))
