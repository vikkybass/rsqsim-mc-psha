# Cluster rerun: every rupture within 300 km, per-rupture mechanism (2026-11-04)

## What changed and why
The old window catalogs held only ruptures whose **hypocenter** lies inside the WGCEP
study-area polygon. Ruptures that nucleate outside and propagate in were missing, for
example 3,241 of the 4,302 ruptures that break the San Andreas at Pallett Creek.

The new windows hold every M ≥ 5.0 rupture with **at least one slipped patch within
300 km of at least one hazard site**. The distance is computed from every slipped patch of
every rupture, using `catalog.eList`/`pList` and the patch centroids in `geometry.flt`.

| | Old polygon windows | New 300-km windows |
|---|---|---|
| LA ruptures, all 14 windows | 632,011 | 2,112,646 |
| SF ruptures, all 14 windows | 2,491,359 | 4,215,786 |
| LA M ≥ 7.5 per window | ~189 | ~996 |
| SF M ≥ 7.5 per window | ~127 | ~1,013 |

Every rupture in the old windows is also in the new ones. Window time edges and the random
seed are identical to `window_rework_2026-08/repartition_windows.py`. The CSV columns are
the old ones plus the three mechanism columns below, with the same conventions, including the old convention that `Occurrence Time (s)` holds **years**.

### Per-rupture faulting mechanism
The old runs gave every rupture a strike-slip mechanism in the ground motion models. The new
window CSVs carry three extra columns:

| Column | Meaning |
|---|---|
| `Mean Rake (deg)` | Moment-weighted circular mean of the UCERF3 rake of the patches that slipped, weighted by patch area × slip in that rupture (same formula as `src/focal_mechanism.py`) |
| `Rake Dispersion (deg)` | Moment-weighted circular standard deviation, high for mixed-mechanism ruptures |
| `GMM Mechanism` | `strike-slip` if the rake is within 30° of 0° or 180°, otherwise `reverse` (positive rake) or `normal` (negative rake), the NGA-West2 convention |

Statewide, 91.7% of ruptures are strike-slip, 7.6% reverse, and 0.7% normal. The vectorized
rake was checked against `focal_mechanism._weighted_circular_stats` on 309 ruptures: largest
difference 9e-7°, no class mismatches.

At PGA the NGA-West2 style-of-faulting terms are small for reverse ruptures. ASK14 and CB14
have a zero reverse term, BSSA14 gives 0.97, and CY14 about 1.08 relative to strike-slip.
Normal ruptures get 0.78–0.91. Expect modest hazard changes from this fix, largest near the
Transverse Ranges reverse faults for CY14.

## Files to upload
1. **Windows**: `windows/{los_angeles,san_francisco}/{sequential,random}/*.csv`
   (14 sequential + 100 random per study area, about 8.5 GB in total).
   Cluster destination (from the configs):
   `$RSQSIM_WORK_DIR/data/Catalog_4983/windows/{los_angeles,san_francisco}/{sequential,random}/`
2. **Code**, both in `Relevant file from cluster/src/`:
   - `gm_simulator_main.py`: per-rupture pre-filter buffer (below).
     Original kept as `gm_simulator_main.py.bak_2026-11-04_pre300km`.
   - `gmpe_adapter.py`: `RSQSimEvent` reads `GMM Mechanism` and `Mean Rake (deg)`, and the
     ground-motion call uses the rupture's own mechanism. If the column is absent it falls
     back to the config default, so old CSVs still run. Original kept as
     `gmpe_adapter.py.bak_2026-11-04_premechanism`.

### The code change
The per-site pre-filter skipped any rupture whose centroid was more than 300 + 50 km
from the site. A long rupture can have its centroid farther than that while its end is
inside 300 km, so the buffer is now each rupture's own horizontal extent (bounding-box
diagonal from the rupture cache), at least 50 km, plus 5 km. The exact test is unchanged:
a rupture contributes only if its closest distance R_rup ≤ 300 km.

## Before submitting
- Check one job log: the GMM call should now see reverse and normal ruptures. A quick
  check on the cluster before submitting everything:
  `python3 -c "import pandas as pd; print(pd.read_csv('<one window csv>', usecols=['GMM Mechanism']).value_counts())"`
- **Move the old window CSVs out of the cluster windows directories first.**
  `submit_parallel_windows.sh` submits one job per CSV it finds, so leftovers would run too.
  Keep the old ones (e.g. rename the folder to `windows_polygon_2026-09`).
- **Job size grows.** Events per window rise about 3.3× in LA and 1.7× in SF, and the new
  events include many long ruptures with thousands of patches, which dominate the R_rup
  cost. Expect LA jobs to take roughly 3–5× longer than in September and SF jobs 2–3×.
  Rupture-cache memory grows similarly. The defaults are 96 GB and 5 days per job.
  Run one LA PGA sequential window first and check its log for the pre-filter counts,
  runtime, and peak memory before submitting all of them.
- Submit all six combinations (2 study areas × 3 IMTs) for sequential and random.

## What stays on the old polygon windows
The earthquake-rate comparison with NSHM 2023 (Figure 4, Figures 5–6, Table 1) compares
**nucleation** rates inside the same WGCEP polygon, so it must keep using
`window_rework_2026-08/windows/`. Do not rerun those figures on the new windows.

## Rebuilding
```
cd rsqsim_mc/Results
python3 window_rework_2026-11_300km/build_300km_windows.py --dry-run   # counts only
python3 window_rework_2026-11_300km/build_300km_windows.py              # writes windows/
```
