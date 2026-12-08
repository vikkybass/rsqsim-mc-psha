#!/usr/bin/env python3
"""
RSQSim Fault Patch Statistics Aggregator
=========================================
Reads binary .list files and geometry.flt on the cluster and produces
a compact patch_stats.csv (~few MB) to download for local visualization.

Computes per-patch (triangular fault element):
  - rupture_count       : number of M≥6.5 events that ruptured this patch
  - cumulative_slip_m   : total slip accumulated over the simulation (m)
  - mean_slip_m         : mean slip per rupture (m)
  - avg_magnitude       : mean Mw of events that ruptured this patch
  - max_magnitude       : max Mw of events that ruptured this patch
  - slip_rate_mmyr      : long-term slip rate from geometry.flt (mm/yr)
  - lat, lon, depth_km  : patch centroid in geographic coordinates

Run on the BC cluster (after activating rsqsim-python-tools):
    cd ~/rsqsim_mc
    python src/aggregate_patch_stats.py

Or with explicit paths:
    python src/aggregate_patch_stats.py \\
        --geometry  /scratch/olawoyiv/rsqsim_data/data/Catalog_4983/geometry.flt \\
        --catalog   /scratch/olawoyiv/rsqsim_data/data/Catalog_4983 \\
        --csv       /scratch/olawoyiv/rsqsim_data/data/catalog_m6.5.csv \\
        --output    patch_stats.csv \\
        --utm-zone  11

Then download just patch_stats.csv for local plotting.
"""

import argparse
import logging
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Default paths (from configs/config.py) ────────────────────────────────────
_WORK = os.environ.get("RSQSIM_WORK_DIR", "/scratch/olawoyiv/rsqsim_data")
_CAT4983 = f"{_WORK}/data/Catalog_4983"

DEFAULTS = {
    "geometry": f"{_CAT4983}/geometry.flt",
    "catalog":  _CAT4983,                        # directory containing .eList etc.
    "csv":      f"{_WORK}/data/catalog_m6.5.csv",
    "output":   "patch_stats.csv",
    "utm_zone": 11,
}


# ── Binary readers (same format as rupture_geometry.py) ───────────────────────
def _read_int32(path: Path) -> np.ndarray:
    log.info(f"Reading int32 binary: {path}  ({path.stat().st_size / 1e9:.2f} GB)")
    data = path.read_bytes()
    n = len(data) // 4
    return np.frombuffer(data, dtype="<i4", count=n)


def _read_float64(path: Path) -> np.ndarray:
    log.info(f"Reading float64 binary: {path}  ({path.stat().st_size / 1e9:.2f} GB)")
    data = path.read_bytes()
    n = len(data) // 8
    return np.frombuffer(data, dtype="<f8", count=n)


# ── Geometry reader ────────────────────────────────────────────────────────────
def load_geometry(geometry_file: Path, utm_zone: int) -> pd.DataFrame:
    """
    Parse geometry.flt and return a DataFrame with one row per patch.
    Columns: patch_id (1-based), lat, lon, depth_km, slip_rate_mmyr
    """
    log.info(f"Loading geometry: {geometry_file}")
    utm_to_wgs84 = Transformer.from_crs(f"326{utm_zone:02d}", 4326, always_xy=True)

    rows = []
    with open(geometry_file) as fh:
        patch_id = 1
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 11:
                log.warning(f"Skipping short geometry line (patch {patch_id}): {line[:60]}")
                patch_id += 1
                continue

            coords = [float(v) for v in parts[:9]]
            verts = np.array(coords).reshape(3, 3)   # 3 vertices × (x, y, z)
            cx, cy, cz = verts.mean(axis=0)          # centroid in UTM metres

            lon, lat = utm_to_wgs84.transform(cx, cy)
            depth_km = cz / 1000.0                   # z is positive-down metres

            slip_rate_mmyr = float(parts[10]) * 1000.0  # m/yr → mm/yr

            rows.append({
                "patch_id":       patch_id,
                "lat":            lat,
                "lon":            lon,
                "depth_km":       depth_km,
                "slip_rate_mmyr": slip_rate_mmyr,
            })
            patch_id += 1

    df = pd.DataFrame(rows).set_index("patch_id")
    log.info(f"  {len(df):,} patches loaded  "
             f"(lat {df['lat'].min():.2f}–{df['lat'].max():.2f}, "
             f"lon {df['lon'].min():.2f}–{df['lon'].max():.2f})")
    return df


# ── Main aggregation ───────────────────────────────────────────────────────────
def aggregate(geometry_file: Path, catalog_dir: Path, csv_file: Path,
              output_file: Path, utm_zone: int) -> None:

    # 1. Event ID → magnitude map from the pre-filtered CSV
    log.info(f"Loading catalog CSV: {csv_file}")
    cat_csv = pd.read_csv(csv_file, usecols=["Event ID", "Magnitude"])
    event_mag = cat_csv.set_index("Event ID")["Magnitude"].to_dict()
    valid_eids = set(event_mag)
    log.info(f"  {len(valid_eids):,} M≥6.5 events from catalog CSV")

    # 2. Load binary list files
    elist = _read_int32(catalog_dir / "catalog.eList")
    plist = _read_int32(catalog_dir / "catalog.pList")
    dlist = _read_float64(catalog_dir / "catalog.dList")

    if not (len(elist) == len(plist) == len(dlist)):
        log.error(
            f"Record count mismatch: eList={len(elist):,}  "
            f"pList={len(plist):,}  dList={len(dlist):,}"
        )
        sys.exit(1)
    log.info(f"  {len(elist):,} total patch-event records in binary files")

    # 3. Filter to M≥6.5 events only
    log.info("Filtering to M≥6.5 events …")
    mask = np.isin(elist, list(valid_eids))
    elist = elist[mask]
    plist = plist[mask]
    dlist = dlist[mask]
    log.info(f"  {mask.sum():,} records kept  ({mask.sum()/len(mask)*100:.1f}% of total)")

    # 4. Per-patch aggregation using pandas groupby
    log.info("Aggregating per patch …")
    # Build magnitude array aligned with filtered records
    mag_arr = np.array([event_mag.get(int(e), np.nan) for e in elist])

    df_records = pd.DataFrame({
        "patch_id":  plist,
        "slip_m":    dlist,
        "magnitude": mag_arr,
    })

    stats = df_records.groupby("patch_id").agg(
        rupture_count    =("slip_m",    "count"),
        cumulative_slip_m=("slip_m",    "sum"),
        mean_slip_m      =("slip_m",    "mean"),
        avg_magnitude    =("magnitude", "mean"),
        max_magnitude    =("magnitude", "max"),
    )
    log.info(f"  {len(stats):,} unique patches ruptured at least once")

    # 5. Join with geometry (lat/lon/depth/slip_rate)
    geom = load_geometry(geometry_file, utm_zone)
    result = geom.join(stats, how="left")

    # Patches never ruptured by M≥6.5 events get 0 / NaN
    result["rupture_count"]     = result["rupture_count"].fillna(0).astype(int)
    result["cumulative_slip_m"] = result["cumulative_slip_m"].fillna(0.0)

    result = result.reset_index()   # patch_id back as column

    # 6. Save
    result.to_csv(output_file, index=False, float_format="%.6g")
    size_kb = output_file.stat().st_size / 1024
    log.info(
        f"\n✓  Saved: {output_file}  ({size_kb:.0f} KB, {len(result):,} patches)\n"
        f"   Columns: {list(result.columns)}\n"
        f"   Patches with ≥1 rupture : {(result['rupture_count']>0).sum():,}\n"
        f"   Max cumulative slip      : {result['cumulative_slip_m'].max():.2f} m\n"
        f"   Max rupture count        : {result['rupture_count'].max():,}\n"
        f"   Download this file for local plotting."
    )


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="Aggregate RSQSim binary list files into per-patch stats CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--geometry", default=DEFAULTS["geometry"],
                   help=f"Path to geometry.flt  (default: {DEFAULTS['geometry']})")
    p.add_argument("--catalog",  default=DEFAULTS["catalog"],
                   help=f"Dir containing catalog.{{eList,pList,dList}}  "
                        f"(default: {DEFAULTS['catalog']})")
    p.add_argument("--csv",      default=DEFAULTS["csv"],
                   help=f"catalog_m6.5.csv path  (default: {DEFAULTS['csv']})")
    p.add_argument("--output",   default=DEFAULTS["output"],
                   help=f"Output CSV path  (default: {DEFAULTS['output']})")
    p.add_argument("--utm-zone", default=DEFAULTS["utm_zone"], type=int,
                   help=f"UTM zone for geometry coordinates  (default: {DEFAULTS['utm_zone']})")
    args = p.parse_args()

    geometry_file = Path(args.geometry)
    catalog_dir   = Path(args.catalog)
    csv_file      = Path(args.csv)
    output_file   = Path(args.output)

    # Validate inputs
    missing = []
    for label, path in [("geometry.flt", geometry_file),
                         ("catalog dir",  catalog_dir),
                         ("catalog CSV",  csv_file)]:
        if not path.exists():
            missing.append(f"  {label}: {path}")
    if missing:
        log.error("Missing input files:\n" + "\n".join(missing))
        sys.exit(1)

    for ext in ("eList", "pList", "dList"):
        f = catalog_dir / f"catalog.{ext}"
        if not f.exists():
            log.error(f"Missing binary file: {f}")
            sys.exit(1)

    aggregate(geometry_file, catalog_dir, csv_file, output_file, args.utm_zone)


if __name__ == "__main__":
    main()
