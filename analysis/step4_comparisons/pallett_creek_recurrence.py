"""
Step 4g. Recurrence of RSQSim ruptures of the San Andreas fault at Pallett Creek.
Elements: geometry.flt rows (1-based element number = row after the header), centroid from
the three vertex coordinates' lat/lon columns; near-surface = shallowest vertex above 2 km.
Events: catalog.eList / catalog.pList pairs (event ID, element number), int32 little-endian.
Catalog duration 714,033.8 yr (catalog.csv span, the pipeline's convention).
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P
D = P.RSQSIM
OUT = P.TABLES; OUT.mkdir(parents=True, exist_ok=True)
SITE = (34.4556, -117.8870)          # Pallett Creek
RADIUS_KM, TOP_M = 2.0, -2000.0
SPAN_YR, SPY = 714033.8, 31557600.0

g = pd.read_csv(D / 'geometry.flt', sep=r'\s+', comment='#', header=None)
zmax = g[[2, 5, 8]].max(axis=1)
lat, lon = g[13].astype(float), g[14].astype(float)
dx = (lon - SITE[1]) * 111.32 * np.cos(np.radians(SITE[0])); dy = (lat - SITE[0]) * 110.57
near = np.where((np.hypot(dx, dy) <= RADIUS_KM) & (zmax >= TOP_M))[0] + 1   # 1-based
print(f"elements within {RADIUS_KM} km and above {-TOP_M/1000:.0f} km depth: {len(near)}")

p = np.memmap(D / 'catalog.pList', dtype='<i4', mode='r')
e = np.memmap(D / 'catalog.eList', dtype='<i4', mode='r')
ev = set(); step = 20_000_000
for i in range(0, len(p), step):
    m = np.isin(p[i:i+step], near)
    if m.any(): ev.update(np.unique(e[i:i+step][m]).tolist())
print(f"events rupturing those elements: {len(ev):,}")

c = pd.read_csv(D / 'catalog.csv', usecols=['Event ID', 'Occurrence Time (s)', 'Magnitude'])
hit = c[c['Event ID'].isin(ev)].copy()
hit['t_yr'] = hit['Occurrence Time (s)'] / SPY
hit.to_csv(OUT / 'pallett_creek_rupturing_events.csv', index=False)
lines = []
for mmin in [0, 6.5, 7.0, 7.5]:
    h = hit[hit.Magnitude >= mmin].sort_values('t_yr')
    if len(h) < 2: continue
    iet = np.diff(h.t_yr.values)
    lines.append(f"M>={mmin:.1f}: N={len(h):,}  mean recurrence {SPAN_YR/len(h):7.1f} yr  "
                 f"median inter-event {np.median(iet):6.1f} yr  CoV {iet.std()/iet.mean():.2f}  "
                 f"median M {h.Magnitude.median():.2f}")
txt = "\n".join(lines); print(txt)
(OUT / 'pallett_creek_summary.txt').write_text(
    f"Site {SITE}, radius {RADIUS_KM} km, elements shallower than {-TOP_M/1000:.0f} km: {len(near)}\n" + txt + "\n")
