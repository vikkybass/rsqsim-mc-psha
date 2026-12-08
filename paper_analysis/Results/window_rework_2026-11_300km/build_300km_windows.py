#!/usr/bin/env python3
"""
Build window catalogs that contain EVERY RSQSim rupture (M >= 5.0) with at least one
slipped patch within 300 km of at least one hazard site of the study area.

Replaces the old selection (hypocenter inside the WGCEP study-area polygon,
notebooks/prepare_catalog.ipynb), which dropped ruptures that nucleate outside the
polygon and propagate into it (e.g. 3,241 of 4,302 Pallett Creek ruptures for LA).

Windows: identical time edges and random seed to window_rework_2026-08/repartition_windows.py
  14 sequential x 51,002.42 yr tiling 64,970.35 -> 779,004.19 yr, 100 random (seed 42).
Output format: identical columns to the old window CSVs, including the old convention that
the 'Occurrence Time (s)' column holds YEARS (the hazard code expects that).

Added columns (2026-11-04, per-event faulting mechanism):
  'Mean Rake (deg)'        moment-weighted circular mean of the UCERF3 rake of the slipped patches,
                           weight = patch area x slip in THIS rupture (same formula as
                           src/focal_mechanism.py, Chapter 2 Phase 1)
  'Rake Dispersion (deg)'  moment-weighted circular standard deviation (mixed-mechanism flag)
  'GMM Mechanism'          strike-slip / reverse / normal for the NGA-West2 models:
                           |rake| within 30 deg of 0 or 180 -> strike-slip, else sign of rake
                           (NGA-West2 convention; oblique-reverse -> reverse, oblique-normal -> normal)

The old polygon windows (window_rework_2026-08/windows/) are NOT touched: they remain the
correct input for the nucleation-rate (MFD) comparison with NSHM 2023 (Figs 4-6, Table 1).

Usage (from rsqsim_mc/Results):
    python3 window_rework_2026-11_300km/build_300km_windows.py --dry-run
    python3 window_rework_2026-11_300km/build_300km_windows.py
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
DATA = os.path.join(RES, "data", "RSQSim")
OUT_ROOT = os.path.join(HERE, "windows")

MAX_DIST_KM = 300.0
MIN_MAG = 5.0
SECONDS_PER_YEAR = 31557600.0
T_START = 2.0503082798829338e12 / SECONDS_PER_YEAR
T_END = 2.4583502521416797e13 / SECONDS_PER_YEAR
N_SEQ, N_RAND, SEED = 14, 100, 42
WLEN = (T_END - T_START) / N_SEQ
TIME_COL = "Occurrence Time (s)"
REGIONS = ["los_angeles", "san_francisco"]
R_EARTH = 6371.0


def sites(region):
    d = pd.read_csv(os.path.join(RES, "analysis_results", region, "sequential", "PGA",
                                 "arcgis_data_sequential_PGA.csv"), usecols=["Latitude", "Longitude"])
    return d.Latitude.to_numpy(), d.Longitude.to_numpy()


def patch_table():
    """Patch centroid lat/lon, rake (deg), and area (m^2), in patch-ID order (IDs are 1-based)."""
    lat, lon, rake, xyz = [], [], [], []
    with open(os.path.join(DATA, "geometry.flt")) as f:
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
    e = np.memmap(os.path.join(DATA, "catalog.eList"), dtype=np.int32, mode="r")
    p = np.memmap(os.path.join(DATA, "catalog.pList"), dtype=np.int32, mode="r")
    d = np.memmap(os.path.join(DATA, "catalog.dList"), dtype=np.float64, mode="r")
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
    e = np.memmap(os.path.join(DATA, "catalog.eList"), dtype=np.int32, mode="r")
    p = np.memmap(os.path.join(DATA, "catalog.pList"), dtype=np.int32, mode="r")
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    plat, plon, prake, parea = patch_table()
    print(f"patches: {len(plat):,}")
    mech = event_mechanisms(prake, parea)
    print(f"mechanisms computed for {len(mech):,} events  ({time.time()-t0:.0f} s)")
    cat = pd.concat(ch[ch.Magnitude >= MIN_MAG] for ch in
                    pd.read_csv(os.path.join(DATA, "catalog.csv"), chunksize=2_000_000))
    print(f"catalog M>={MIN_MAG}: {len(cat):,} events  ({time.time()-t0:.0f} s)")
    edges = T_START + np.arange(N_SEQ + 1) * WLEN; edges[-1] = T_END
    starts = np.random.default_rng(SEED).uniform(T_START, T_END - WLEN, size=N_RAND)
    summary = []
    for region in REGIONS:
        slat, slon = sites(region)
        pd_km = min_dist_to_sites(plat, plon, slat, slon)
        emin = event_min_dist(pd_km)
        sel = cat[cat["Event ID"].map(emin).le(MAX_DIST_KM)].copy()
        sel = sel.join(mech, on="Event ID")
        assert sel["GMM Mechanism"].notna().all(), "events without mechanism"
        sel[TIME_COL] = sel[TIME_COL] / SECONDS_PER_YEAR      # years, old window convention
        sel = sel.sort_values(TIME_COL, kind="mergesort")
        old = pd.concat(pd.read_csv(f, usecols=["Event ID"]) for f in sorted(
            __import__("glob").glob(os.path.join(RES, "window_rework_2026-08", "windows", region,
                                                 "sequential", "*_seq_window_*.csv"))))
        missing = (~old["Event ID"].isin(sel["Event ID"])).sum()
        print(f"\n=== {region} === sites {len(slat)}  selected {len(sel):,}  "
              f"(old polygon windows {len(old):,}, of which not in new set: {missing:,})")
        for lo, hi in [(5, 6.5), (6.5, 7.5), (7.5, 9)]:
            n_new = ((sel.Magnitude >= lo) & (sel.Magnitude < hi)).sum()
            print(f"   M{lo}-{hi}: {n_new:,} ruptures  ({n_new/N_SEQ:,.0f} per window)")
        tab = pd.crosstab(pd.cut(sel.Magnitude, [5, 6.5, 7.5, 9], right=False), sel["GMM Mechanism"],
                          normalize="index").round(3)
        print("   mechanism share by magnitude:\n" + tab.to_string().replace("\n", "\n      "))
        tab.to_csv(os.path.join(HERE, f"mechanism_share_{region}.csv"))
        t = sel[TIME_COL].to_numpy(); assigned = 0
        e = edges.copy()                      # float round-off: the first catalog event sits
        e[0] = min(e[0], t.min()); e[-1] = max(e[-1], t.max())   # ~1e-11 yr before T_START
        for k in range(N_SEQ):
            last = k == N_SEQ - 1
            m = (t >= e[k]) & ((t <= e[k+1]) if last else (t < e[k+1]))
            assigned += m.sum()
            if not args.dry_run:
                d = os.path.join(OUT_ROOT, region, "sequential"); os.makedirs(d, exist_ok=True)
                sel.loc[m].to_csv(os.path.join(d, f"{region}_seq_window_{k+1:04d}.csv"), index=False)
        assert assigned == len(sel), "event conservation failed"
        if not args.dry_run:
            d = os.path.join(OUT_ROOT, region, "random"); os.makedirs(d, exist_ok=True)
            for i, s in enumerate(starts):
                m = (t >= s) & (t < s + WLEN)
                sel.loc[m].to_csv(os.path.join(d, f"{region}_rand_window_{i+1:04d}.csv"), index=False)
        summary.append(dict(region=region, sites=len(slat), selected=len(sel), old=len(old),
                            old_missing=int(missing), per_window=len(sel)/N_SEQ))
        print(f"   event conservation OK ({assigned:,})  {time.time()-t0:.0f} s")
    pd.DataFrame(summary).to_csv(os.path.join(HERE, "build_summary.csv"), index=False)
    print("\n" + ("dry run, nothing written" if args.dry_run else f"written to {OUT_ROOT}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
