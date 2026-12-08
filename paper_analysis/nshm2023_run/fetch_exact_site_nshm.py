"""
NSHM 2023 hazard at the exact RSQSim hazard sites (no nearest-0.2-degree-node matching).

Source: USGS nshmp web service, conus-2023.R2 dynamic hazard, Vs30 = 760 m/s.
Checked 2026-09-15: at the on-node site (37.8, -122.4) the service reproduces
Results/data/{IM}/NSHM_{IM}.csv to 4 decimals using rate = 1/RP, so these values are
the same model as the gridded CSVs the chapter used, just computed at the site.

Sites: Longitude/Latitude of analysis_results/{region}/sequential/PGA/arcgis_data_sequential_PGA.csv
(189 LA, 233 SF) plus the named cities used by plot_results_pub.py.

Outputs (nshm2023_run/exact_sites/):
  NSHM_exact_{region}_{IM}.csv       lon,lat,475,975,2475,10000   (same columns as data/{IM}/NSHM_{IM}.csv)
  curves_exact_{region}_{IM}.csv     lon,lat,<iml columns>        (Total annual exceedance rate)
  cities/nshm2023_{IM}_vs30760_{City}.csv  iml_g,annual_rate,site_lat,site_lon
  json_cache/                        one raw response per site (makes the run resumable)

Run from rsqsim_mc/:
    python nshm2023_run/fetch_exact_site_nshm.py [--workers 2]
"""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "exact_sites"
CACHE = OUT / "json_cache"
BASE_URL = "https://earthquake.usgs.gov/ws/nshmp/conus-2023.R2/dynamic/hazard"
VS30 = 760
IMTS = ["PGA", "SA0P2", "SA1P0"]
RETURN_PERIODS = [475, 975, 2475, 10000]
REGIONS = ["los_angeles", "san_francisco"]

# Same coordinates as nshm2023_run/fetch_nshm2023_curves.py (RSQSim site locations)
CITIES = {
    "los_angeles": [
        ("SanBernardino", 34.115, -117.300),
        ("Pasadena", 34.115, -118.100),
        ("DowntownLA", 34.015, -118.200),
        ("LongBeach", 33.815, -118.200),
        ("Victorville", 34.515, -117.300),
    ],
    "san_francisco": [
        ("Hayward", 37.700, -122.100),
        ("Gilroy", 37.000, -121.600),
        ("Berkeley", 37.900, -122.300),
        ("SanFrancisco", 37.800, -122.400),
        ("Stockton", 38.000, -121.300),
    ],
}

CHECK_SITE = (-122.4, 37.8)  # on a 0.2-degree node, so it must match the gridded CSV


def key(lon, lat):
    return f"{lon:.3f}_{lat:.3f}"


def fetch(lon, lat, retries=8):
    """Fetch one site, or return it from the cache. Retries ride out sleep/Wi-Fi drops:
    waits grow 15 s, 30 s, ... so a run survives a few minutes offline."""
    path = CACHE / f"{key(lon, lat)}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"{BASE_URL}/{lon:.3f}/{lat:.3f}/{VS30}?" + "&".join(f"imt={i}" for i in IMTS)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                d = json.loads(r.read())
            if d.get("status") != "success":
                raise RuntimeError(d.get("status"))
            path.write_text(json.dumps(d))
            return d
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(15 * (attempt + 1))


def total_curves(d):
    out = {}
    for c in d["response"]["hazardCurves"]:
        total = next(x for x in c["data"] if x["component"] == "Total")
        out[c["imt"]["value"]] = (np.array(total["values"]["xs"], float),
                                  np.array(total["values"]["ys"], float))
    return out


def gm_at_rp(xs, ys, rp):
    """Ground motion at annual rate 1/RP, log-log interpolation (convention of NSHM_{IM}.csv)."""
    m = ys > 0
    lx, ly = np.log(xs[m]), np.log(ys[m])
    target = np.log(1.0 / rp)
    if target > ly[0] or target < ly[-1]:
        return np.nan
    return float(np.exp(np.interp(target, ly[::-1], lx[::-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / "cities").mkdir(exist_ok=True)

    # 1. Check the service against the gridded CSV at an on-node site
    chk = total_curves(fetch(*CHECK_SITE))
    for im in IMTS:
        g = pd.read_csv(ROOT / "Results" / "data" / im / f"NSHM_{im}.csv")
        row = g[np.isclose(g.lon, CHECK_SITE[0]) & np.isclose(g.lat, CHECK_SITE[1])].iloc[0]
        for rp in RETURN_PERIODS:
            ws = gm_at_rp(*chk[im], rp)
            if abs(ws / row[str(rp)] - 1) > 0.002:
                sys.exit(f"Service does not match gridded CSV at {CHECK_SITE} {im} {rp}: "
                         f"{ws:.4f} vs {row[str(rp)]:.4f}")
    print("Check passed: service matches data/{IM}/NSHM_{IM}.csv at (37.8, -122.4)")

    # 2. Site lists
    sites = {}
    for region in REGIONS:
        f = ROOT / "Results" / "analysis_results" / region / "sequential" / "PGA" / "arcgis_data_sequential_PGA.csv"
        df = pd.read_csv(f, usecols=["Longitude", "Latitude"])
        pts = [(round(lo, 3), round(la, 3)) for lo, la in zip(df.Longitude, df.Latitude)]
        pts += [(round(lo, 3), round(la, 3)) for _, la, lo in CITIES[region]]
        sites[region] = list(dict.fromkeys(pts))
        print(f"{region}: {len(df)} grid sites + cities -> {len(sites[region])} unique")

    todo = sorted({p for pts in sites.values() for p in pts})
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, lo, la): (lo, la) for lo, la in todo}
        for fu in as_completed(futs):
            fu.result()
            done += 1
            if done % 20 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} sites  ({time.time() - t0:.0f} s)", flush=True)

    # 3. Write tables
    for region in REGIONS:
        for im in IMTS:
            rp_rows, curve_rows = [], []
            for lo, la in sites[region]:
                xs, ys = total_curves(fetch(lo, la))[im]
                rp_rows.append({"lon": lo, "lat": la,
                                **{str(rp): gm_at_rp(xs, ys, rp) for rp in RETURN_PERIODS}})
                curve_rows.append({"lon": lo, "lat": la, **dict(zip(map(str, xs), ys))})
            pd.DataFrame(rp_rows).to_csv(OUT / f"NSHM_exact_{region}_{im}.csv", index=False)
            pd.DataFrame(curve_rows).to_csv(OUT / f"curves_exact_{region}_{im}.csv", index=False)
            for city, la, lo in CITIES[region]:
                xs, ys = total_curves(fetch(round(lo, 3), round(la, 3)))[im]
                pd.DataFrame({"iml_g": xs, "annual_rate": ys, "site_lat": la, "site_lon": lo}).to_csv(
                    OUT / "cities" / f"nshm2023_{im}_vs30760_{city}.csv", index=False)
    print(f"Done. Tables in {OUT}")


if __name__ == "__main__":
    main()
