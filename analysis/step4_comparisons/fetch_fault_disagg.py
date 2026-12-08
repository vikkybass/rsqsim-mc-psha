"""Step 4b. NSHM 2023 fault-system hazard split by magnitude, from the USGS nshmp disaggregation service
(conus-2023.R2, Vs30 = 760 m/s), at ground-motion levels that bracket each site's NSHM 2023
fault-only 475- and 2475-yr values. Percentages from the service are % of TOTAL hazard.
M bins are 0.2 wide with centres x.1, x.3, ...: the 6.4-6.6 bin straddles M 6.5, so it is stored
separately (fault_pct_bin6p5) and the M>=6.5 rate is bracketed by including 0 or 100% of it.
The levels come from step 4a ($RSQSIM_WORK/tables/gridded_share_by_site.csv, nshm_no_grid).
Writes $RSQSIM_WORK/nshm2023/disagg/nshm_fault_mag_split.csv.
Resumable: rows already in the output CSV are skipped. About 2,500 requests, several hours."""
import json, csv, sys, time, urllib.request, pathlib, concurrent.futures as cf
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths as P
SRC = P.TABLES / "gridded_share_by_site.csv"
OUT = P.NSHM_DISAGG / "nshm_fault_mag_split.csv"
URL = "https://earthquake.usgs.gov/ws/nshmp/conus-2023.R2/dynamic/disagg/{lon:.3f}/{lat:.3f}/760?{q}&out=DISAGG_DATA&out=SOURCE"
IMS = {"PGA": "PGA", "SA0P2": "SA0P2", "SA1P0": "SA1P0"}
FACTORS = (0.6, 0.8, 1.0)
RPS = (475, 2475)
g = pd.read_csv(SRC)
g = g[g.rp.isin(RPS)]
jobs = []
for (region, lon, lat, rp), sub in g.groupby(["region", "lon", "lat", "rp"]):
    iml = {r.im: r.nshm_no_grid for r in sub.itertuples()}
    for f in FACTORS:
        jobs.append((region, lon, lat, rp, f, {IMS[k]: v * f for k, v in iml.items() if k in IMS}))
done = set()
if OUT.exists():
    for r in csv.DictReader(open(OUT)):
        done.add((r["region"], float(r["lon"]), float(r["lat"]), int(r["rp"]), float(r["factor"])))
jobs = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]
print(f"{len(jobs)} requests to go", flush=True)
FIELDS = ["region", "lon", "lat", "rp", "factor", "im", "iml_g", "total_rate", "fault_pct",
          "fault_pct_gt6p6", "fault_pct_bin6p5", "grid_pct"]
def run(job):
    region, lon, lat, rp, f, imls = job
    q = "&".join(f"{k}={v:.6g}" for k, v in imls.items())
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL.format(lon=lon, lat=lat, q=q), timeout=600) as r:
                d = json.load(r)
            if d["status"] != "success":
                raise RuntimeError(str(d["response"])[:200])
            break
        except Exception as e:
            if attempt == 4: raise
            time.sleep(20 * (attempt + 1))
    rows = []
    inv = {v: k for k, v in IMS.items()}
    for dg in d["response"]["disaggs"]:
        im = inv[dg["imt"]["value"]]
        rec = dict(region=region, lon=lon, lat=lat, rp=rp, factor=f, im=im, iml_g=imls[IMS[im]],
                   fault_pct=0.0, fault_pct_gt6p6=0.0, fault_pct_bin6p5=0.0, grid_pct=0.0)
        for comp in dg["data"]:
            c = comp["component"]
            if c == "Total":
                rec["total_rate"] = comp["summary"][0]["data"][1]["value"]
                continue
            bins = comp["data"] or []
            pct = lambda cond: sum(e["value"] for b in bins if cond(b["m"]) for e in b["εdata"])
            if "Fault" in c:
                rec["fault_pct"] += pct(lambda m: True)
                rec["fault_pct_gt6p6"] += pct(lambda m: m > 6.55)
                rec["fault_pct_bin6p5"] += pct(lambda m: abs(m - 6.5) < 0.05)
            elif "Grid" in c:
                rec["grid_pct"] += pct(lambda m: True)
        rows.append(rec)
    return rows
OUT.parent.mkdir(parents=True, exist_ok=True)
new = not OUT.exists()
with open(OUT, "a", newline="") as fh, cf.ThreadPoolExecutor(max_workers=6) as ex:
    w = csv.DictWriter(fh, FIELDS)
    if new: w.writeheader()
    for i, rows in enumerate(ex.map(run, jobs)):
        w.writerows(rows); fh.flush()
        if i % 50 == 0: print(i, time.strftime("%H:%M:%S"), flush=True)
print("done", flush=True)
