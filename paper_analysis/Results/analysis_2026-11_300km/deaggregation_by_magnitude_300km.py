"""
Deaggregation by magnitude at Downtown LA and San Francisco, 300-km run (2026-11-25).

Same as notebooks/deaggregation_by_magnitude.ipynb (sites, 14 sequential windows, return periods,
magnitude bins, top-N = duration / T_R exceeding set, one truncated-normal residual per event,
equal-weight ASK14/BSSA14/CB14/CY14 via pygmm, Vs30 760, M >= 5.5 runtime cut, seed 42), except:
  * distance = closest slipped patch to the site (3D, patch centroids from geometry.flt, per-event
    minimum over catalog.eList/pList), instead of hypocentral distance. The 300-km windows contain
    ruptures that nucleate far from the site and propagate past it, so a hypocentral point source
    would place them far too distant. dist_rup = dist_jb = dist_x = that distance, dip 90 (as before).
  * mechanism = the rupture's own 'GMM Mechanism' (window CSV column), instead of strike-slip for all.
  * the ensemble is tabulated on a magnitude x log-distance grid per mechanism and interpolated
    bilinearly (checked against direct pygmm calls below), for runtime.
Run from rsqsim_mc/Results:  ~/anaconda3/bin/python analysis_2026-11_300km/deaggregation_by_magnitude_300km.py
"""
import os, glob, time
import numpy as np, pandas as pd, pygmm
from scipy.stats import truncnorm
from scipy.interpolate import RegularGridInterpolator
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(RES, "data", "RSQSim")
OUT = os.path.join(RES, "analysis_results", "deaggregation_by_magnitude"); os.makedirs(OUT, exist_ok=True)
N_WINDOWS, WINDOW_YR = 14, 51002.42; TOTAL = N_WINDOWS * WINDOW_YR
MAX_D, MIN_M, VS30, SEED = 300.0, 5.5, 760.0, 42
RPS = [475, 975, 2475]
GMMS = [pygmm.AbrahamsonSilvaKamai2014, pygmm.BooreStewartSeyhanAtkinson2014,
        pygmm.CampbellBozorgnia2014, pygmm.ChiouYoungs2014]
MECH = {"strike-slip": "SS", "reverse": "RS", "normal": "NS"}
SITES = {"LA -- Downtown LA": (34.015, -118.200, "los_angeles"),
         "SF -- San Francisco": (37.800, -122.400, "san_francisco")}
MAG_BINS = [(5.0, 6.5), (6.5, 7.0), (7.0, 7.5), (7.5, 9.0)]
R_EARTH = 6371.0

def ensemble(m, r, mech):
    sc = pygmm.Scenario(mag=m, dist_rup=r, dist_jb=r, dist_x=r, v_s30=VS30, mechanism=mech, dip=90)
    mods = [c(sc) for c in GMMS]
    return np.mean([np.log(x.pga) for x in mods]), np.mean([x.ln_std_pga for x in mods])

def build_tables():
    Ms = np.round(np.arange(5.5, 8.3001, 0.02), 3); lnR = np.linspace(np.log(1.0), np.log(320.0), 140)
    tabs = {}
    for name, code in MECH.items():
        mu = np.empty((len(Ms), len(lnR))); sg = np.empty_like(mu)
        for i, m in enumerate(Ms):
            for j, lr in enumerate(lnR):
                mu[i, j], sg[i, j] = ensemble(m, float(np.exp(lr)), code)
        tabs[name] = (RegularGridInterpolator((Ms, lnR), mu), RegularGridInterpolator((Ms, lnR), sg))
    return tabs

def patch_table():
    lat, lon, z = [], [], []
    with open(os.path.join(DATA, "geometry.flt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip(): continue
            t = line.split(); lat.append(float(t[13])); lon.append(float(t[14]))
            z.append((float(t[2]) + float(t[5]) + float(t[8])) / 3.0)
    return np.array(lat), np.array(lon), np.abs(np.array(z)) / 1000.0

def closest_patch_distance(slat, slon, plat, plon, pdep):
    a1, a2, s1, s2 = map(np.radians, (plat, plon, slat, slon))
    h = np.sin((a1-s1)/2)**2 + np.cos(a1)*np.cos(s1)*np.sin((a2-s2)/2)**2
    pd3 = np.hypot(2*R_EARTH*np.arcsin(np.sqrt(h)), pdep)
    e = np.memmap(os.path.join(DATA, "catalog.eList"), dtype=np.int32, mode="r")
    p = np.memmap(os.path.join(DATA, "catalog.pList"), dtype=np.int32, mode="r")
    parts = []
    for i in range(0, len(e), 20_000_000):
        ee = np.asarray(e[i:i+20_000_000]); dd = pd3[np.asarray(p[i:i+20_000_000]) - 1]
        st = np.flatnonzero(np.r_[True, ee[1:] != ee[:-1]])
        parts.append(pd.Series(np.minimum.reduceat(dd, st), index=ee[st]))
    s = pd.concat(parts); return s.groupby(level=0).min()

def main():
    t0 = time.time()
    tabs = build_tables(); print(f"GMM tables built ({time.time()-t0:.0f} s)")
    rng = np.random.default_rng(0); err = []
    for _ in range(300):
        m, r = rng.uniform(5.5, 8.2), float(np.exp(rng.uniform(0, np.log(300)))); mech = rng.choice(list(MECH))
        mu, sg = ensemble(m, r, MECH[mech]); err.append(abs(tabs[mech][0]((m, np.log(r))) - mu))
    print(f"interpolation check, 300 random scenarios: max |d ln PGA| = {max(err):.4f}")
    plat, plon, pdep = patch_table()
    rows, sets = [], {}
    for site, (la, lo, reg) in SITES.items():
        files = sorted(glob.glob(os.path.join(RES, "window_rework_2026-11_300km", "windows", reg, "sequential", "*_seq_window_*.csv")))
        assert len(files) == N_WINDOWS
        cat = pd.concat(pd.read_csv(f, usecols=["Event ID", "Magnitude", "GMM Mechanism"]) for f in files)
        cat = cat[cat.Magnitude >= MIN_M].copy()
        cat["distance_km"] = cat["Event ID"].map(closest_patch_distance(la, lo, plat, plon, pdep)).clip(lower=1.0)
        cat = cat[cat.distance_km <= MAX_D].copy()
        mu = np.empty(len(cat)); sg = np.empty(len(cat))
        for mech in MECH:
            k = (cat["GMM Mechanism"] == mech).to_numpy()
            pts = np.column_stack([cat.Magnitude.to_numpy()[k].clip(5.5, 8.3), np.log(cat.distance_km.to_numpy()[k])])
            mu[k] = tabs[mech][0](pts); sg[k] = tabs[mech][1](pts)
        eps = truncnorm.rvs(-3, 3, size=len(cat), random_state=np.random.default_rng(SEED))
        cat["pga_g"] = np.exp(mu + eps * sg)
        print(f"{site}: {len(cat):,} events M>={MIN_M} within {MAX_D:.0f} km  ({time.time()-t0:.0f} s)")
        for rp in RPS:
            n = max(int(round(TOTAL / rp)), 1); ex = cat.nlargest(n, "pga_g"); sets[(site, rp)] = ex
            row = {"Site": site, "Return period (yr)": rp, "N exceeding": n,
                   "Threshold PGA (g)": round(ex.pga_g.min(), 3), "Median magnitude": round(ex.Magnitude.median(), 2),
                   "Median distance (km)": round(ex.distance_km.median(), 1)}
            for lo_, hi_ in MAG_BINS:
                row[f"M{lo_}-{hi_} (%)"] = round(100 * ex.Magnitude.between(lo_, hi_, inclusive="left").mean(), 1)
            for mech in MECH:
                row[f"{mech} (%)"] = round(100 * (ex["GMM Mechanism"] == mech).mean(), 1)
            rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "deaggregation_by_magnitude.csv"), index=False)
    pd.set_option("display.width", 250); print(R.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    cols = plt.cm.viridis(np.linspace(0.15, 0.9, len(MAG_BINS)))
    for ax, site in zip(axes, SITES):
        b = np.zeros(len(RPS))
        for (lo_, hi_), c in zip(MAG_BINS, cols):
            f = [R[(R.Site == site) & (R["Return period (yr)"] == rp)][f"M{lo_}-{hi_} (%)"].iloc[0] for rp in RPS]
            ax.bar([str(rp) for rp in RPS], f, bottom=b, color=c, label=f"M{lo_}-{hi_}"); b += np.array(f)
        ax.set_title(site, fontweight="bold"); ax.set_xlabel("Return period (yr)"); ax.set_ylim(0, 100)
    axes[0].set_ylabel("Share of exceeding events (%)")
    axes[-1].legend(title="Magnitude bin", bbox_to_anchor=(1.02, 1), loc="upper left"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "deaggregation_by_magnitude.png"), dpi=200, bbox_inches="tight")
    print("saved to", OUT)

if __name__ == "__main__":
    main()
