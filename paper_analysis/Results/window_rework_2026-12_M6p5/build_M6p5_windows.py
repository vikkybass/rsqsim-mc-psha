"""Filter the 300-km sequential windows (window_rework_2026-11_300km) to M >= 6.5.
Same files, same columns, same time edges; only rows with Magnitude >= 6.5 kept.
Purpose: Shaw et al. (2018)-style fault-only comparison (on-fault M>=6.5) - BSSA task 2."""
import pandas as pd, pathlib, csv
SRC = pathlib.Path(__file__).parent.parent / "window_rework_2026-11_300km/windows"
DST = pathlib.Path(__file__).parent / "windows"
MCUT = 6.5
rows = []
for region in ("los_angeles", "san_francisco"):
    out = DST / region / "sequential"; out.mkdir(parents=True, exist_ok=True)
    for f in sorted((SRC / region / "sequential").glob("*.csv")):
        d = pd.read_csv(f)
        k = d[d["Magnitude"] >= MCUT]
        k.to_csv(out / f.name, index=False)
        rows.append((region, f.name, len(d), len(k), d["Occurrence Time (s)"].min(), d["Occurrence Time (s)"].max()))
with open(pathlib.Path(__file__).parent / "build_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["region","file","n_all","n_M6p5","t_min_yr","t_max_yr"]); w.writerows(rows)
for r in rows: print(*r)
