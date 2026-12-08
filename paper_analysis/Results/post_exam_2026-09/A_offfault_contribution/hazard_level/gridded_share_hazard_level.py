"""
Item A, hazard level: how much of NSHM 2023 hazard at each RSQSim site comes from gridded
(off-fault) seismicity, which RSQSim does not model.

Source: the per-site USGS nshmp web-service responses cached by
nshm2023_run/fetch_exact_site_nshm.py (conus-2023.R2, Vs30 760). Each response splits the
Total curve into FaultSystem, FaultCluster, Grid, Interface, Slab. Rates add, so
"NSHM without gridded" = Total - Grid. Ground motion at a return period = rate 1/RP,
log-log interpolation (same convention as data/{IM}/NSHM_{IM}.csv).
RSQSim values: analysis_results/{region}/sequential/{IM}/arcgis_data_sequential_{IM}.csv (mean_*yr).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / 'nshm2023_run' / 'exact_sites' / 'json_cache'
OUT = Path(__file__).resolve().parent
RPS = [475, 975, 2475]
IMTS = ['PGA', 'SA0P2', 'SA1P0']


def gm_at(xs, ys, rp):
    m = ys > 0
    lx, ly = np.log(xs[m]), np.log(ys[m])
    t = np.log(1.0 / rp)
    if len(ly) < 2 or t > ly[0] or t < ly[-1]:
        return np.nan
    return float(np.exp(np.interp(t, ly[::-1], lx[::-1])))


def curves(lon, lat):
    d = json.loads((CACHE / f"{lon:.3f}_{lat:.3f}.json").read_text())
    out = {}
    for c in d['response']['hazardCurves']:
        comps = {x['component']: np.array(x['values']['ys'], float) for x in c['data']}
        xs = np.array(c['data'][0]['values']['xs'], float)
        out[c['imt']['value']] = (xs, comps)
    return out


rows = []
for region in ['los_angeles', 'san_francisco']:
    for im in IMTS:
        rs = pd.read_csv(ROOT / 'Results' / 'analysis_results' / region / 'sequential' / im /
                         f'arcgis_data_sequential_{im}.csv')
        for _, s in rs.iterrows():
            lon, lat = round(s.Longitude, 3), round(s.Latitude, 3)
            xs, comps = curves(lon, lat)[im]
            total = comps['Total']
            grid = comps.get('Grid', np.zeros_like(total))
            nogrid = np.clip(total - grid, 0, None)
            for rp in RPS:
                rows.append(dict(region=region, im=im, rp=rp, lon=lon, lat=lat,
                                 nshm_total=gm_at(xs, total, rp),
                                 nshm_no_grid=gm_at(xs, nogrid, rp),
                                 rsqsim=float(s[f'mean_{rp}yr']),
                                 grid_rate_share=float(np.interp(np.log(1.0/rp),
                                     np.log(np.clip(total[::-1],1e-30,None)),
                                     (grid/np.where(total>0,total,np.nan))[::-1]))))
df = pd.DataFrame(rows)
df['gm_drop_without_grid_pct'] = 100 * (df.nshm_no_grid / df.nshm_total - 1)
df['rsq_vs_total_pct'] = 100 * (df.rsqsim / df.nshm_total - 1)
df['rsq_vs_no_grid_pct'] = 100 * (df.rsqsim / df.nshm_no_grid - 1)
df.to_csv(OUT / 'gridded_share_by_site.csv', index=False)

summ = (df.groupby(['region', 'im', 'rp'])
          .agg(n=('lon', 'size'),
               grid_rate_share_median=('grid_rate_share', 'median'),
               gm_drop_without_grid_mean=('gm_drop_without_grid_pct', 'mean'),
               gm_drop_without_grid_min=('gm_drop_without_grid_pct', 'min'),
               rsq_vs_total_mean=('rsq_vs_total_pct', 'mean'),
               rsq_vs_no_grid_mean=('rsq_vs_no_grid_pct', 'mean'),
               frac_sites_rsq_below_no_grid=('rsq_vs_no_grid_pct', lambda x: (x < 0).mean()))
          .reset_index())
summ.to_csv(OUT / 'gridded_share_summary.csv', index=False)
pd.set_option('display.width', 220)
print(summ.round(3).to_string(index=False))
