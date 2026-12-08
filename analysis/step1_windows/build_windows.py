#!/usr/bin/env python3
"""
Step 1. Build the window catalogs from the RSQSim catalog.

The 714,034-yr catalog is cut into 14 sequential windows of 51,002.42 yr and 100 random
windows of the same length (seed 42). Three selections are written, each under
$RSQSIM_WORK/windows/<selection>/<region>/<mode>/:

  hazard       Every M >= 5.0 rupture with at least one slipped patch within 300 km of at
               least one hazard site of the study area. Input to the hazard calculation.
               Each rupture also gets its faulting mechanism (columns below).
  hazard_M6p5  The hazard windows with only the M >= 6.5 ruptures (sequential only).
  mfd          Every M >= 5.0 rupture whose hypocenter lies inside the study-area polygon
               (WGCEP polygons, paths.WGCEP_POLYGON). Input to the earthquake-rate
               (MFD) comparison with NSHM 2023, which counts earthquakes by where they nucleate.

Added columns (hazard selections):
  'Mean Rake (deg)'        moment-weighted circular mean of the rake of the slipped patches,
                           weight = patch area x slip in this rupture
  'Rake Dispersion (deg)'  moment-weighted circular standard deviation
  'GMM Mechanism'          strike-slip if the rake is within 30 deg of 0 or 180, otherwise
                           reverse (positive rake) or normal (negative rake), NGA-West2 convention

Window CSVs keep the column names of catalog.csv. The 'Occurrence Time (s)' column holds
YEARS in the window files, which is what the hazard code expects.

Inputs in $RSQSIM_WORK/rsqsim/: catalog.csv, geometry.flt, catalog.eList, catalog.pList,
catalog.dList.

The hazard selection also writes $RSQSIM_WORK/tables/mechanism_share_<region>.csv, the share of
each mechanism by magnitude range (with --dry-run as well).

Usage:
    python analysis/step1_windows/build_windows.py --selection hazard --dry-run
    python analysis/step1_windows/build_windows.py --selection hazard
    python analysis/step1_windows/build_windows.py --selection hazard_M6p5
    python analysis/step1_windows/build_windows.py --selection mfd
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P

MAX_DIST_KM = 300.0
MIN_MAG = 5.0
M6P5 = 6.5
TIME_COL = "Occurrence Time (s)"
R_EARTH = 6371.0


def patch_table():
    """Patch centroid lat/lon, rake (deg), and area (m^2), in patch-ID order (IDs are 1-based)."""
    lat, lon, rake, xyz = [], [], [], []
    with open(os.path.join(P.RSQSIM, "geometry.flt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t = line.split()
            xyz.append([float(v) for v in t[:9]]); rake.append(float(t[9]))
            lat.append(float(t[13])); lon.append(float(t[14]))
    v = np.array(xyz).reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    return np.array(lat), np.array(lon), np.array(rake), area


def gmm_mechanism(rake_deg, tol=30.0):
    r = ((np.asarray(rake_deg) + 180.0) % 360.0) - 180.0
    ss = np.minimum(np.abs(r), 180.0 - np.abs(r)) <= tol
    return np.where(ss, "strike-slip", np.where(r > 0, "reverse", "normal"))


def event_mechanisms(prake, parea):
    """Moment-weighted circular mean rake and dispersion for every event (eList sorted)."""
    e = np.memmap(os.path.join(P.RSQSIM, "catalog.eList"), dtype=np.int32, mode="r")
    p = np.memmap(os.path.join(P.RSQSIM, "catalog.pList"), dtype=np.int32, mode="r")
    d = np.memmap(os.path.join(P.RSQSIM, "catalog.dList"), dtype=np.float64, mode="r")
    rad = np.radians(prake)
    parts = []
    step = 20_000_000
    for i in range(0, len(e), step):
        ee = np.asarray(e[i:i+step]); pp = np.asarray(p[i:i+step]) - 1
        w = parea[pp] * np.asarray(d[i:i+step])
        st = np.flatnonzero(np.r_[True, ee[1:] != ee[:-1]])
        parts.append(pd.DataFrame({"id": ee[st], "w": np.add.reduceat(w, st),
                                   "ws": np.add.reduceat(w * np.sin(rad[pp]), st),
                                   "wc": np.add.reduceat(w * np.cos(rad[pp]), st)}))
    g = pd.concat(parts).groupby("id").sum()        # merges events split across chunks
    ms, mc = g.ws / g.w, g.wc / g.w
    R = np.minimum(np.hypot(ms, mc), 1.0)
    out = pd.DataFrame({"Mean Rake (deg)": np.degrees(np.arctan2(ms, mc)),
                        "Rake Dispersion (deg)": np.degrees(np.sqrt(-2 * np.log(np.maximum(R, 1e-12))))},
                       index=g.index)
    out["GMM Mechanism"] = gmm_mechanism(out["Mean Rake (deg)"])
    return out


def min_dist_to_sites(plat, plon, slat, slon, chunk=20000):
    """Great-circle distance (km) from each patch centroid to its nearest site."""
    out = np.empty(len(plat))
    s1, s2 = np.radians(slat)[None, :], np.radians(slon)[None, :]
    for i in range(0, len(plat), chunk):
        a1 = np.radians(plat[i:i+chunk])[:, None]; a2 = np.radians(plon[i:i+chunk])[:, None]
        h = np.sin((s1-a1)/2)**2 + np.cos(a1)*np.cos(s1)*np.sin((s2-a2)/2)**2
        out[i:i+chunk] = (2*R_EARTH*np.arcsin(np.sqrt(h))).min(axis=1)
    return out


def event_min_dist(patch_dist):
    """Per-event minimum over slipped patches. eList is sorted (checked), pList is 1-based."""
    e = np.memmap(os.path.join(P.RSQSIM, "catalog.eList"), dtype=np.int32, mode="r")
    p = np.memmap(os.path.join(P.RSQSIM, "catalog.pList"), dtype=np.int32, mode="r")
    ids, mins = [], []
    step = 20_000_000
    carry_id, carry_min = None, np.inf
    for i in range(0, len(e), step):
        ee = np.asarray(e[i:i+step]); dd = patch_dist[np.asarray(p[i:i+step]) - 1]
        starts = np.flatnonzero(np.r_[True, ee[1:] != ee[:-1]])
        u = ee[starts]; m = np.minimum.reduceat(dd, starts)
        if carry_id is not None and u[0] == carry_id:
            m[0] = min(m[0], carry_min)
        elif carry_id is not None:
            ids.append(np.array([carry_id])); mins.append(np.array([carry_min]))
        carry_id, carry_min = u[-1], m[-1]
        ids.append(u[:-1]); mins.append(m[:-1])
    ids.append(np.array([carry_id])); mins.append(np.array([carry_min]))
    return pd.Series(np.concatenate(mins), index=np.concatenate(ids))


def load_catalog():
    return pd.concat(ch[ch.Magnitude >= MIN_MAG] for ch in
                     pd.read_csv(P.RSQSIM / "catalog.csv", chunksize=2_000_000))


def select_hazard(cat, region, mech):
    plat, plon = PATCHES[0], PATCHES[1]
    slat, slon = P.hazard_sites(region)
    emin = event_min_dist(min_dist_to_sites(plat, plon, slat, slon))
    sel = cat[cat["Event ID"].map(emin).le(MAX_DIST_KM)].copy()
    sel = sel.join(mech, on="Event ID")
    assert sel["GMM Mechanism"].notna().all(), "events without mechanism"
    return sel


def select_mfd(cat, region):
    poly = MplPath([(q[1], q[0]) for q in P.WGCEP_POLYGON[region]])
    inside = poly.contains_points(np.c_[cat["Hypocenter Longitude"], cat["Hypocenter Latitude"]])
    return cat[inside].copy()


def write_windows(sel, out_dir, modes, dry_run):
    sel = sel.copy()
    sel[TIME_COL] = sel[TIME_COL] / P.SECONDS_PER_YEAR          # years in the window files
    sel = sel.sort_values(TIME_COL, kind="mergesort")
    region = out_dir.name
    t = sel[TIME_COL].to_numpy()
    e = P.T_START + np.arange(P.N_SEQUENTIAL + 1) * P.WINDOW_YR
    e[-1] = P.T_END
    e[0] = min(e[0], t.min()); e[-1] = max(e[-1], t.max())    # float round-off at both ends
    counts, assigned = [], 0
    for k in range(P.N_SEQUENTIAL):
        last = k == P.N_SEQUENTIAL - 1
        m = (t >= e[k]) & ((t <= e[k + 1]) if last else (t < e[k + 1]))
        assigned += m.sum(); counts.append(int(m.sum()))
        if not dry_run:
            d = out_dir / "sequential"; d.mkdir(parents=True, exist_ok=True)
            sel.loc[m].to_csv(d / f"{region}_seq_window_{k+1:04d}.csv", index=False)
    assert assigned == len(sel), "event conservation failed"
    if "random" in modes and not dry_run:
        starts = np.random.default_rng(P.RANDOM_SEED).uniform(P.T_START, P.T_END - P.WINDOW_YR,
                                                              size=P.N_RANDOM)
        d = out_dir / "random"; d.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(starts):
            m = (t >= s) & (t < s + P.WINDOW_YR)
            sel.loc[m].to_csv(d / f"{region}_rand_window_{i+1:04d}.csv", index=False)
    return counts


PATCHES = None


def main():
    global PATCHES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", choices=["hazard", "hazard_M6p5", "mfd"], required=True)
    ap.add_argument("--dry-run", action="store_true", help="count events, write nothing")
    args = ap.parse_args()
    t0 = time.time()
    cat = load_catalog()
    print(f"catalog M>={MIN_MAG}: {len(cat):,} events")
    if args.selection != "mfd":
        PATCHES = patch_table()
        mech = event_mechanisms(PATCHES[2], PATCHES[3])
        print(f"patches {len(PATCHES[0]):,}, mechanisms for {len(mech):,} events  ({time.time()-t0:.0f} s)")
    summary = []
    for region in P.REGIONS:
        if args.selection == "mfd":
            sel, modes = select_mfd(cat, region), ("sequential", "random")
        else:
            sel, modes = select_hazard(cat, region, mech), ("sequential", "random")
            if args.selection == "hazard":       # Table 1 of the paper
                tab = pd.crosstab(pd.cut(sel.Magnitude, [5, 6.5, 7.5, 9], right=False),
                                  sel["GMM Mechanism"], normalize="index").round(3)
                P.TABLES.mkdir(parents=True, exist_ok=True)
                tab.to_csv(P.TABLES / f"mechanism_share_{region}.csv")
            if args.selection == "hazard_M6p5":
                sel, modes = sel[sel.Magnitude >= M6P5], ("sequential",)
        out_dir = P.WINDOWS / args.selection / region
        counts = write_windows(sel, out_dir, modes, args.dry_run)
        print(f"{region}: {len(sel):,} ruptures, {np.mean(counts):,.0f} per sequential window"
              f"  ({time.time()-t0:.0f} s)")
        summary.append(dict(selection=args.selection, region=region, ruptures=len(sel),
                            per_window_min=min(counts), per_window_max=max(counts)))
    if not args.dry_run:
        pd.DataFrame(summary).to_csv(P.WINDOWS / args.selection / "build_summary.csv", index=False)
    print("dry run, nothing written" if args.dry_run else f"written to {P.WINDOWS / args.selection}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
