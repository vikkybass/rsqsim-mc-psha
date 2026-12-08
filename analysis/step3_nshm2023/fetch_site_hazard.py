"""
NSHM 2023 hazard at the exact RSQSim hazard sites (no nearest-0.2-degree-node matching).

Source: USGS nshmp web service, conus-2023.R2 dynamic hazard, Vs30 = 760 m/s.
At an on-node site, (37.8, -122.4), the service values match the published NSHM 2023
gridded hazard to 4 decimals with rate = 1/RP.

Sites: the hazard sites of each study area (189 LA, 233 SF, paths.hazard_sites) plus the
named cities used by plot_results_pub.py.

Outputs ($RSQSIM_WORK/nshm2023/sites/):
  NSHM_exact_{region}_{IM}.csv       lon,lat,475,975,2475,10000   ground motion (g) at each return period
  curves_exact_{region}_{IM}.csv     lon,lat,<iml columns>        (Total annual exceedance rate)
  cities/nshm2023_{IM}_vs30760_{City}.csv  iml_g,annual_rate,site_lat,site_lon
  json_cache/                        one raw response per site (makes the run resumable)

Step 3a. Usage:
    python analysis/step3_nshm2023/fetch_site_hazard.py [--workers 2]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P

OUT = P.NSHM_SITES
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


    # 2. Site lists
    sites = {}
    for region in REGIONS:
        lat, lon = P.hazard_sites(region)
        df = pd.DataFrame({"Longitude": lon, "Latitude": lat})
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
