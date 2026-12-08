#!/usr/bin/env python3
"""
Figure 1 — RSQSim PSHA Study Area Map (California-wide overview)
Author: Victor Olawoyin  |  April 2026 (reworked July 2026)

Changes vs previous version
────────────────────────────
• Study-region boxes drawn at the TRUE 0.1° hazard-grid extents
  (LA −118.8→−116.6, 33.215→34.615; SF −123.0→−121.1, 36.7→38.9),
  matching REGIONS in plot_study_area.py and the chapter text
• Map extent tightened to [-124.6, -114.0, 31.9, 39.6] so the study
  boxes read larger on the page
• Fault traces clipped to California + offshore — Basin-and-Range
  clutter in NV/AZ/Mexico removed
• No in-figure title (BSSA art guidelines; caption carries it)
• Inset moved to top-right (old top-left spot now overlaps SF box);
  north arrow moved to top-left
"""

import json, argparse, logging, warnings, urllib.request
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from adjustText import adjust_text

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from cartopy.io import shapereader

import shapely.geometry as sgeom
from shapely.ops import unary_union
from shapely.prepared import prep

# ── Figure font scaling (Orig 1, 2026-09-24) ──────────────────────────────
# One knob for every text size in this script: the rcParams sizes and each
# hard-coded size, written as FS(<original size>). Set FONT_SCALE = 1.0 to
# restore the pre-2026-09-24 sizes exactly.
# Figures 1 and 1.3 already use larger base sizes (12 pt, 13-18 pt map furniture) because
# they are full-page statewide maps; at 1.3 the legend box covered Santa Barbara/Ventura and
# clipped a magnitude label, so this script stays at 1.0 while the others run at 1.3.
FONT_SCALE = 1.0


def FS(size):
    """Scale a font size by FONT_SCALE."""
    return size * FONT_SCALE


# ── Fault-name labels for the statewide patch-statistics figure (Figure 1.3) ──
# At the exam a trace on this figure was misidentified (it was the Maacama, running
# into Rodgers Creek), so the major traces are now named. Labels are placed along
# each fault's own trace by plot_study_area._label_faults (matched by name).
# (label, name to match in the fault cache, anchor lon, anchor lat). Each label snaps to the
# nearest point on that fault's trace and follows its local strike. Fixed anchors instead of
# automatic placement: at statewide scale the automatic choice dropped the San Andreas (its
# longest in-map piece sits on the north coast, inside the edge margin) and stacked labels.
STATEWIDE_FAULT_LABELS = [
    ("San Andreas",   "San Andreas",   -119.65, 35.15),   # Carrizo Plain
    ("Maacama",       "Maacama",       -123.35, 39.25),   # north of Santa Rosa
    ("Rodgers Creek", "Rodgers Creek", -122.62, 38.35),
    ("Hayward",       "Hayward",       -121.95, 37.55),   # south of the Oakland label
    ("Calaveras",     "Calaveras",     -121.45, 36.95),   # south of the San Jose label
    ("Garlock",       "Garlock",       -117.60, 35.45),   # east of the Bakersfield label
    ("San Jacinto",   "San Jacinto",   -116.45, 33.40),   # south-east of the Riverside label
    ("Elsinore",      "Elsinore",      -117.25, 33.50),
]
_NAMED_FAULT_SEGS = []   # filled in main() from --fault_cache: list of (lon, lat, name)


def _label_faults_at_anchors(ax, named_segs, labels, proj, fontsize=FS(9.5), zorder=15):
    """Place each label on its fault trace at the trace point nearest the anchor, rotated
    to the local strike, with a white halo so it reads over the patch colours."""
    halo = [pe.withStroke(linewidth=3.0, foreground="white")]
    for label, target, alon, alat in labels:
        best = None
        for lo, la, name in named_segs:
            if not name or target.lower() not in name.lower() or len(lo) < 2:
                continue
            d = np.hypot((lo - alon) * np.cos(np.radians(alat)), la - alat)
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                best = (d[i], lo, la, i)
        if best is None or best[0] > 0.5:          # no trace within ~50 km of the anchor
            logger.warning(f"  fault label skipped (no '{target}' trace near anchor): {label}")
            continue
        _, lo, la, i = best
        i0, i1 = max(0, i - 3), min(len(lo) - 1, i + 3)
        ang = np.degrees(np.arctan2(la[i1] - la[i0], (lo[i1] - lo[i0]) * np.cos(np.radians(alat))))
        if ang < -90: ang += 180
        if ang > 90:  ang -= 180
        ax.text(lo[i], la[i], label, fontsize=fontsize, fontweight="bold", color="#5A0A0A",
                rotation=ang, rotation_mode="anchor", ha="center", va="bottom",
                transform=proj, zorder=zorder, path_effects=halo)


def _load_named_fault_segs(cache_file):
    """(lon array, lat array, name) for every line in the fault GeoJSON cache."""
    segs = []
    for f in json.load(open(cache_file))["features"]:
        geom, name = f.get("geometry") or {}, (f.get("properties") or {}).get("name")
        parts = ([geom["coordinates"]] if geom.get("type") == "LineString"
                 else geom.get("coordinates", []) if geom.get("type") == "MultiLineString" else [])
        for part in parts:
            arr = np.asarray(part, float)
            if arr.ndim == 2 and len(arr) >= 2:
                segs.append((arr[:, 0], arr[:, 1], name))
    return segs

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.size": FS(12), "font.family": "sans-serif",
})

# ── Map extent (shared by plotting + fault loading) ──────────────────
MAP_EXTENT = [-124.6, -114.0, 31.9, 42.05]

# ── Study regions ─────────────────────────────────────────────────────
# True 0.1° hazard-grid extents — keep in sync with REGIONS in
# plot_study_area.py (the regional-figure script).
# search_radius_km matches max_distance_km in the LA/SF site configs
# (Results/Relevant file from cluster/configs/{los_angeles,san_francisco}_config.py)
# — the source-to-site distance cutoff used to decide which RSQSim
# ruptures are considered for each site's hazard curve. It is NOT part
# of the hazard grid itself, so it is drawn as a separate, dashed box.
REGIONS = {
    "Los Angeles (0.1° grid)": {
        "lon_range": (-118.8, -116.6),
        "lat_range": (33.215, 34.615),
        "color": "#2166AC",
        "search_radius_km": 300.0,
    },
    "San Francisco (0.1° grid)": {
        "lon_range": (-123.0, -121.1),
        "lat_range": (36.7, 38.9),
        "color": "#D6604D",
        "search_radius_km": 300.0,
    },
}

KM_PER_DEG_LAT = 111.32

def _radius_box(lon_range, lat_range, radius_km):
    """Expand a (lon_range, lat_range) box outward by radius_km on every
    side, converting km to degrees at the box's mean latitude."""
    x0, x1 = lon_range
    y0, y1 = lat_range
    mean_lat = (y0 + y1) / 2.0
    dlat = radius_km / KM_PER_DEG_LAT
    dlon = radius_km / (KM_PER_DEG_LAT * np.cos(np.radians(mean_lat)))
    return (x0 - dlon, x1 + dlon), (y0 - dlat, y1 + dlat)

# ── Historical earthquakes ─────────────────────────────────────────────
# DEPRECATED as of 2026-07 — this hand-curated list was built from SCEDC
# (southern CA) plus a handful of named northern-CA events, and it silently
# omitted the Mendocino Triple Junction cluster entirely (Cape Mendocino /
# Eureka / Petrolia — three M>=7.2 events and ~70 M>=5.5 events north of
# San Francisco). fetch_historical_eqs() below queries the real USGS ComCat
# catalog instead, which is complete over the map extent by construction.
# Kept only as an emergency offline fallback if the network is unavailable.
#
# Tuple: (name, lon, lat, Mw, year)
# M ≥ 7.0 → star marker + (Mw, Year) annotation
# 6.0 ≤ M < 7.0 → circle marker only
HISTORICAL_EQS = [
    # ── Pre-1900 ──────────────────────────────────────────────────────
    ("1812 Wrightwood",        -117.75, 34.20, 7.5, 1812),   # SCEDC
    ("1812 Santa Barbara",     -119.85, 34.40, 6.9, 1812),   # SCEDC
    ("1857 Fort Tejon",        -119.03, 34.90, 7.9, 1857),   # SCEDC / USGS
    ("1868 Hayward",           -122.13, 37.68, 6.8, 1868),   # USGS NorCal
    ("1872 Owens Valley",      -118.07, 36.73, 7.4, 1872),   # SCEDC / USGS
    ("1892 Imperial Valley",   -115.85, 32.80, 7.2, 1892),   # SCEDC
    ("1899 San Jacinto",       -116.68, 33.78, 6.7, 1899),   # SCEDC

    # ── 1900–1929 ──────────────────────────────────────────────────────
    ("1906 San Francisco",     -122.51, 37.79, 7.9, 1906),   # USGS NorCal
    ("1918 San Jacinto",       -116.88, 33.74, 6.8, 1918),   # SCEDC
    ("1925 Santa Barbara",     -119.82, 34.54, 6.8, 1925),   # SCEDC
    ("1927 Lompoc",            -120.60, 34.62, 7.1, 1927),   # SCEDC

    # ── 1930–1949 ──────────────────────────────────────────────────────
    ("1933 Long Beach",        -118.00, 33.62, 6.4, 1933),   # SCEDC
    ("1940 Imperial Valley",   -115.50, 32.73, 7.1, 1940),   # SCEDC

    # ── 1950–1969 ──────────────────────────────────────────────────────
    ("1952 Kern County",       -119.02, 34.99, 7.5, 1952),   # SCEDC
    ("1968 Borrego Mountain",  -116.13, 33.19, 6.5, 1968),   # SCEDC

    # ── 1970–1979 ──────────────────────────────────────────────────────
    ("1971 San Fernando",      -118.40, 34.40, 6.7, 1971),   # SCEDC
    ("1979 Imperial Valley",   -115.33, 32.64, 6.5, 1979),   # SCEDC

    # ── 1980–1989 ──────────────────────────────────────────────────────
    ("1983 Coalinga",          -120.38, 36.22, 6.5, 1983),   # USGS NorCal
    ("1984 Morgan Hill",       -121.68, 37.32, 6.2, 1984),   # USGS NorCal
    ("1987 Superstition Hills",-115.84, 33.02, 6.6, 1987),   # SCEDC (Elmore Ranch / Sup. Hills)
    ("1987 Whittier Narrows",  -118.08, 34.05, 6.0, 1987),   # SCEDC
    ("1989 Loma Prieta",       -121.88, 37.04, 6.9, 1989),   # USGS NorCal

    # ── 1990–1999 ──────────────────────────────────────────────────────
    ("1991 Sierra Madre",      -118.00, 34.26, 5.8, 1991),   # SCEDC (notable damage, kept)
    ("1992 Landers",           -116.44, 34.20, 7.3, 1992),   # SCEDC
    ("1992 Big Bear",          -116.83, 34.20, 6.5, 1992),   # SCEDC
    ("1994 Northridge",        -118.54, 34.21, 6.7, 1994),   # SCEDC
    ("1999 Hector Mine",       -116.27, 34.59, 7.1, 1999),   # SCEDC

    # ── 2000–Present ───────────────────────────────────────────────────
    ("2003 San Simeon",        -120.99, 35.70, 6.5, 2003),   # USGS NorCal
    ("2010 El Mayor-Cucapah",  -115.30, 32.29, 7.2, 2010),   # SCEDC (Sierra El Mayor)
    ("2014 South Napa",        -122.31, 38.22, 6.0, 2014),   # USGS NorCal
    ("2019 Ridgecrest M6.4",   -117.50, 35.71, 6.4, 2019),   # SCEDC
    ("2019 Ridgecrest M7.1",   -117.60, 35.77, 7.1, 2019),   # SCEDC
    ("2020 Lone Pine",         -117.93, 36.46, 5.8, 2020),   # SCEDC (notable, kept)
    ("2021 Antelope Valley",   -117.98, 34.56, 6.0, 2021),   # USGS
]

# ── Magnitude bins (circles, M 6.0–6.9) ──────────────────────────────
MAG_BINS = [
    (5.5, 6.0, "#FDDCB5", "5.5 \u2264 M < 6.0"),   # very light orange — for notable <6
    (6.0, 6.5, "#FDD0A2", "6.0 \u2264 M < 6.5"),
    (6.5, 7.0, "#FDAE6B", "6.5 \u2264 M < 7.0"),
    (7.0, 7.5, "#E6550D", "7.0 \u2264 M < 7.5"),   # stars
    (7.5, 9.9, "#7F2704", "M \u2265 7.5"),           # stars
]

def mw_bin(mw):
    for lo, hi, col, lbl in MAG_BINS:
        if lo <= mw < hi:
            return col, lbl
    return MAG_BINS[-1][2], MAG_BINS[-1][3]

def mw_size_circle(mw):
    """Scatter size for circle markers (M < 7.0)."""
    return ((mw - 5.0) ** 2.6) * 55

def mw_size_star(mw):
    """Scatter size for star markers (M ≥ 7.0) — larger to stand out."""
    return ((mw - 5.0) ** 2.8) * 90

# ── Patch-stats colormaps (same bins/ranges as plot_study_area.py) ────
def _make_count_cmap_norm_discrete(bin_edges=(1, 35, 75, 190, 500, 1600, 8500)):
    """Discrete (binned) plasma colormap for rupture count — adjacent
    patches in the same bin merge into solid colour bands along a trace.
    Edges follow the statewide 10/25/50/75/90th percentiles of active-patch
    rupture_count (35, 77, 192, 509, 1617) so each bin covers a comparable
    share of patches; the old round-number edges (50/150/400/1000/3000)
    over-weighted the [50,150) bin, making most of the state read as one
    flat purple with only the San Andreas/Hayward corridors breaking out
    in yellow."""
    bin_edges = np.asarray(bin_edges)
    n_bins = len(bin_edges) - 1
    cmap = mcolors.ListedColormap(plt.cm.plasma(np.linspace(0.05, 0.95, n_bins)))
    norm = mcolors.BoundaryNorm(bin_edges, cmap.N)
    return cmap, norm

def _make_avgmag_cmap_norm(vmin=6.5, vmax=8.0):
    """Linear viridis colormap for average rupture magnitude."""
    return plt.cm.viridis, mcolors.Normalize(vmin=vmin, vmax=vmax)

# ── Cities ────────────────────────────────────────────────────────────
CITIES = [
    ("Los Angeles",   -118.24, 34.05,  0.15, -0.12, "left"),
    ("San Francisco", -122.42, 37.77, -0.15,  0.12, "right"),
    ("San Diego",     -117.16, 32.72,  0.15, -0.12, "left"),
    ("Sacramento",    -121.49, 38.58,  0.15,  0.10, "left"),
    ("Fresno",        -119.79, 36.74,  0.15,  0.10, "left"),
    ("San Jose",      -121.89, 37.34,  0.15, -0.12, "left"),
    ("Oakland",       -122.27, 37.80, -0.15,  0.12, "right"),
    ("Bakersfield",   -119.02, 35.37,  0.15,  0.10, "left"),
    ("Santa Barbara", -119.70, 34.42, -0.15,  0.12, "right"),
    ("Ventura",       -119.29, 34.27, -0.15,  0.12, "right"),
    ("Riverside",     -117.40, 33.95,  0.15, -0.12, "left"),
]

# ── Fault loader ──────────────────────────────────────────────────────
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RSQSim-PSHA/1.0)"}
CGS_BASE = "https://gis.conservation.ca.gov/server/rest/services/CGS/MS48_UCERF3Faults/MapServer"

def _parse_geojson_segments(gj):
    segs = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates", [])
        gt = geom.get("type", "")
        if gt == "LineString":
            arr = np.array(coords)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                segs.append((arr[:,0], arr[:,1]))
        elif gt == "MultiLineString":
            for p in coords:
                arr = np.array(p)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    segs.append((arr[:,0], arr[:,1]))
    return segs

def fetch_fault_lines(bbox=(-125, 32, -113, 43), cache_file=None):
    if cache_file and Path(cache_file).exists():
        try:
            with open(cache_file) as fh: gj = json.load(fh)
            segs = [(lo,la) for lo,la in _parse_geojson_segments(gj)
                    if np.any((lo>=bbox[0])&(lo<=bbox[2])&(la>=bbox[1])&(la<=bbox[3]))]
            logger.info(f"   {len(segs)} fault segments from cache")
            return segs
        except Exception as e: logger.warning(f"   Cache: {e}")
    gj = None
    for lid in range(4):
        try:
            xmin,ymin,xmax,ymax = bbox
            g = (f"%7B%22xmin%22%3A{xmin}%2C%22ymin%22%3A{ymin}%2C"
                 f"%22xmax%22%3A{xmax}%2C%22ymax%22%3A{ymax}%7D")
            url = (f"{CGS_BASE}/{lid}/query?where=1%3D1&outFields=*&f=geojson"
                   f"&geometry={g}&geometryType=esriGeometryEnvelope"
                   f"&inSR=4326&outSR=4326&resultRecordCount=2000")
            with urllib.request.urlopen(
                    urllib.request.Request(url,headers=_HEADERS),timeout=20) as r:
                c = json.loads(r.read())
            segs = _parse_geojson_segments(c)
            if segs: gj=c; break
        except Exception: pass
    if gj is None: return []
    segs = [(lo,la) for lo,la in _parse_geojson_segments(gj)
            if np.any((lo>=bbox[0])&(lo<=bbox[2])&(la>=bbox[1])&(la<=bbox[3]))]
    if cache_file:
        try:
            with open(cache_file,"w") as fh: json.dump(gj,fh)
        except Exception: pass
    return segs

# ── Historical earthquake catalog (USGS ComCat / ANSS) ─────────────────
USGS_FDSN_BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"

def fetch_historical_eqs(bbox, min_mag=5.5, start="1800-01-01", end="2024-12-31",
                         cache_file=None):
    """Query the USGS ComCat (ANSS Comprehensive Catalog) event webservice
    for M >= min_mag earthquakes within bbox = (xmin, ymin, xmax, ymax),
    returning (name, lon, lat, mag, year) tuples sorted by time.

    Replaces a hand-curated list that silently omitted the Mendocino Triple
    Junction cluster (Cape Mendocino/Eureka/Petrolia — three M>=7.2 events
    and ~70 M>=5.5 events north of San Francisco). ComCat is the standard
    authoritative earthquake catalog and is complete-by-construction over
    any queried bbox/magnitude/time range, so it can't silently drop a
    whole seismic province the way a manually typed list can."""
    if cache_file and Path(cache_file).exists():
        try:
            with open(cache_file) as fh: gj = json.load(fh)
            eqs = _parse_usgs_geojson(gj)
            logger.info(f"   {len(eqs)} historical earthquakes from cache")
            return eqs
        except Exception as e:
            logger.warning(f"   Cache: {e}")
    xmin, ymin, xmax, ymax = bbox
    url = (f"{USGS_FDSN_BASE}?format=geojson&starttime={start}&endtime={end}"
           f"&minmagnitude={min_mag}&minlatitude={ymin}&maxlatitude={ymax}"
           f"&minlongitude={xmin}&maxlongitude={xmax}&orderby=time")
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, headers=_HEADERS), timeout=60) as r:
            gj = json.loads(r.read())
    except Exception as e:
        logger.error(f"   USGS ComCat query failed: {e} — "
                      f"falling back to hand-curated HISTORICAL_EQS list")
        return HISTORICAL_EQS
    if cache_file:
        try:
            with open(cache_file, "w") as fh: json.dump(gj, fh)
        except Exception: pass
    return _parse_usgs_geojson(gj)

def _parse_usgs_geojson(gj):
    eqs = []
    for feat in gj.get("features", []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        mag = props.get("mag")
        t_ms = props.get("time")
        if coords is None or mag is None or t_ms is None:
            continue
        lon, lat = coords[0], coords[1]
        # Calendar year, not round(1970 + t_ms/year_ms) — that fractional
        # approximation rounds any event after ~July to the *next* year
        # (e.g. the Nov 1980 Eureka M7.2 showed as "1981", Dec 1812
        # Wrightwood as "1813"). datetime.fromtimestamp gives the actual
        # calendar year an earthquake occurred in.
        year = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).year
        name = props.get("place") or props.get("title") or "Unnamed event"
        eqs.append((name, lon, lat, round(mag, 2), year))
    return eqs

# ── California clip ───────────────────────────────────────────────────
def _load_california_polygon():
    shp = shapereader.natural_earth("50m", "cultural", "admin_1_states_provinces")
    for rec in shapereader.Reader(shp).records():
        if rec.attributes.get("name") == "California":
            return sgeom.shape(rec.geometry)
    return None

def filter_eqs_near_california(eqs, buffer_km=75):
    """Keep only earthquakes within buffer_km of the California state
    polygon (degrees converted at ~111.32 km/deg — same simple
    approximation as the fault clip's buffer below).

    A plain lon/lat bbox filter (the previous behavior) pulls in whatever
    happens to fall inside the rectangle, including events with no
    connection to the modeled fault network — e.g. the 1954 Fairview Peak,
    NV M7.1 (~112 km from the CA border, a Basin-and-Range event unrelated
    to UCERF3/RSQSim). A 75 km buffer around the actual state polygon
    excludes that, while keeping historically California-relevant
    border-straddling ruptures already in seismology convention: the 2010
    El Mayor-Cucapah M7.2 (~42 km, Baja) and the 1892 Imperial Valley M7.3
    (at the border)."""
    ca = _load_california_polygon()
    if ca is None:
        logger.warning("   California polygon not found — earthquake catalog left unfiltered")
        return eqs
    keep = ca.buffer(buffer_km / 111.32)
    kept = [(name, lon, lat, mw, yr) for name, lon, lat, mw, yr in eqs
            if keep.contains(sgeom.Point(lon, lat))]
    logger.info(f"   {len(kept)} events within {buffer_km} km of California "
                f"(from {len(eqs)})")
    return kept

def clip_faults_to_california(fault_segs, extent):
    """Keep fault traces on California land or offshore; cut away traces
    on land outside CA (NV / AZ / Baja clutter). Traces crossing the state
    line are geometrically clipped at the border, not dropped whole."""
    xmin, xmax, ymin, ymax = extent
    box = sgeom.box(xmin, ymin, xmax, ymax)

    ca = _load_california_polygon()
    if ca is None:
        logger.warning("California polygon not found — faults left unclipped")
        return fault_segs

    land_shp = shapereader.natural_earth("50m", "physical", "land")
    land_parts = [g.intersection(box)
                  for g in shapereader.Reader(land_shp).geometries()
                  if g.intersects(box)]
    ocean = box.difference(unary_union(land_parts))

    # small buffer so coastal traces straddling the shoreline survive
    keep = unary_union([ca.buffer(0.03), ocean.buffer(0.03)])
    keep_prep = prep(keep)

    clipped = []
    for lo, la in fault_segs:
        if len(lo) < 2:
            continue
        ls = sgeom.LineString(np.column_stack([lo, la]))
        if keep_prep.covers(ls):
            clipped.append((lo, la))
            continue
        if not keep_prep.intersects(ls):
            continue
        inter = ls.intersection(keep)
        for g in getattr(inter, "geoms", [inter]):
            if isinstance(g, sgeom.LineString) and len(g.coords) >= 2:
                arr = np.asarray(g.coords)
                clipped.append((arr[:, 0], arr[:, 1]))
    logger.info(f"   {len(clipped)} segments after California clip "
                f"(from {len(fault_segs)})")
    return clipped

# ── GMT fancy frame ───────────────────────────────────────────────────
def _add_fancy_frame(ax, extent, proj, lon_step=2.0, lat_step=1.0, band_frac=0.014):
    """GMT 'fancy' frame: alternating black/white segments on all 4 borders."""
    xmin, xmax, ymin, ymax = extent
    fw_x = (xmax - xmin) * band_frac   # band width in lon degrees
    fw_y = (ymax - ymin) * band_frac   # band width in lat degrees

    lon_edges = np.concatenate([
        [xmin],
        np.arange(np.ceil(xmin / lon_step) * lon_step, xmax + 1e-6, lon_step),
        [xmax]])
    lat_edges = np.concatenate([
        [ymin],
        np.arange(np.ceil(ymin / lat_step) * lat_step, ymax + 1e-6, lat_step),
        [ymax]])

    kw = dict(transform=proj, zorder=35, clip_on=False, linewidth=0)

    # Bottom and top bands (segmented by longitude)
    for i in range(len(lon_edges) - 1):
        col = "black" if i % 2 == 0 else "white"
        x0, x1 = lon_edges[i], lon_edges[i + 1]
        ax.fill([x0,x1,x1,x0], [ymin-fw_y, ymin-fw_y, ymin,    ymin   ], color=col, **kw)
        ax.fill([x0,x1,x1,x0], [ymax,      ymax,      ymax+fw_y,ymax+fw_y], color=col, **kw)

    # Left and right bands (segmented by latitude)
    for i in range(len(lat_edges) - 1):
        col = "black" if i % 2 == 0 else "white"
        y0, y1 = lat_edges[i], lat_edges[i + 1]
        ax.fill([xmin-fw_x, xmin,    xmin,    xmin-fw_x], [y0,y0,y1,y1], color=col, **kw)
        ax.fill([xmax,      xmax+fw_x,xmax+fw_x,xmax   ], [y0,y0,y1,y1], color=col, **kw)

    # Black corner squares
    for cx, cy in [(xmin-fw_x, ymin-fw_y), (xmax, ymin-fw_y),
                   (xmin-fw_x, ymax),       (xmax, ymax)]:
        ax.fill([cx,cx+fw_x,cx+fw_x,cx], [cy,cy,cy+fw_y,cy+fw_y], color="black", **kw)

    # Outer border line
    ax.add_patch(mpatches.Rectangle(
        (xmin-fw_x, ymin-fw_y), (xmax-xmin)+2*fw_x, (ymax-ymin)+2*fw_y,
        linewidth=1.5, edgecolor="black", facecolor="none",
        transform=proj, zorder=36, clip_on=False))
    # Inner border line
    ax.add_patch(mpatches.Rectangle(
        (xmin, ymin), xmax-xmin, ymax-ymin,
        linewidth=1.5, edgecolor="black", facecolor="none",
        transform=proj, zorder=36, clip_on=False))

    # Hide default spines
    for spine in ax.spines.values():
        spine.set_visible(False)


# ── North arrow ───────────────────────────────────────────────────────
def _add_north_arrow(ax, extent, proj, x_frac=0.955):
    """Draw a bold north arrow using axes-fraction coords."""
    x_ax   = x_frac  # horizontal position in axes fraction
    y_tip  = 0.945   # arrowhead top
    y_tail = 0.855   # arrow tail

    stroke = [pe.withStroke(linewidth=4, foreground="white")]

    ax.annotate(
        "", xy=(x_ax, y_tip), xytext=(x_ax, y_tail),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            lw=2.5,
            mutation_scale=26,
        ),
        zorder=35,
        annotation_clip=False,
    )
    ax.text(x_ax, y_tip + 0.025, "N",
            fontsize=FS(18), fontweight="bold", ha="center", va="bottom",
            color="black", transform=ax.transAxes, zorder=36,
            path_effects=stroke)

# ── Scale bar ─────────────────────────────────────────────────────────
def _add_scale_bar(ax, extent, proj, bar_km=200):
    xmin,xmax,ymin,ymax = extent
    km_per_deg = 111.32*np.cos(np.radians((ymin+ymax)/2))
    bar_deg = bar_km/km_per_deg
    seg_deg = bar_deg/4
    bar_h   = 0.007*(ymax-ymin)
    xc = (xmin+xmax)/2
    x0,x1 = xc-bar_deg/2, xc+bar_deg/2
    y0 = ymin + 0.045*(ymax-ymin)
    stroke = [pe.withStroke(linewidth=3, foreground="white")]
    for k,col in enumerate(["black","white","black","white"]):
        sx0=x0+k*seg_deg; sx1=sx0+seg_deg
        ax.fill([sx0,sx1,sx1,sx0,sx0],[y0,y0,y0+bar_h,y0+bar_h,y0],
                color=col,transform=proj,zorder=30,linewidth=0)
    ax.plot([x0,x1,x1,x0,x0],[y0,y0,y0+bar_h,y0+bar_h,y0],
            color="black",linewidth=0.8,transform=proj,zorder=31)
    for xp,lbl in [(x0,"0"),(x1,f"{bar_km}")]:
        ax.text(xp,y0+bar_h*2.0,lbl,fontsize=FS(13),ha="center",va="bottom",
                color="black",transform=proj,zorder=32,path_effects=stroke)
    ax.text(xc,y0-bar_h*1.0,"Kilometers",fontsize=FS(13),ha="center",va="top",
            color="black",transform=proj,zorder=32,path_effects=stroke)

# ── Inset ─────────────────────────────────────────────────────────────
def _add_inset(fig, main_extent, ax_parent=None, right_frac=0.99, top_gap=0.008,
               size_in=(1.6, 1.85)):
    """Top-right inset, hugging the map frame. When ax_parent is given the
    inset is positioned relative to that axes' actual rendered bbox (needed
    whenever the panel isn't the fixed single-figure [.06,.06,.88,.88] rect
    this module was first built around — e.g. the stacked 2-panel figure)."""
    if ax_parent is not None:
        p = ax_parent.get_position()
        fig_w_in, fig_h_in = fig.get_size_inches()
        iw = size_in[0] / fig_w_in
        ih = size_in[1] / fig_h_in
        iy = p.y1 - ih - p.height * top_gap
        ix = p.x0 + p.width * right_frac - iw
        bounds = [ix, iy, iw, ih]
    else:
        bounds = [0.782, 0.755, 0.150, 0.175]
    ax_in = fig.add_axes(bounds, projection=ccrs.PlateCarree())
    ax_in.set_extent([-130, -100, 25, 50], crs=ccrs.PlateCarree())

    # ── Background ───────────────────────────────────────────────
    ax_in.add_feature(cfeature.OCEAN.with_scale("50m"),
                      facecolor="#C8DFF0", zorder=0)
    ax_in.add_feature(cfeature.LAND.with_scale("50m"),
                      facecolor="#F0EFE6", zorder=1)

    # ── Minimal boundaries ───────────────────────────────────────
    ax_in.add_feature(cfeature.STATES.with_scale("50m"),
                      edgecolor="#BBBBBB", linewidth=0.3, zorder=2)
    ax_in.add_feature(cfeature.COASTLINE.with_scale("50m"),
                      edgecolor="#444444", linewidth=0.5, zorder=3)

    # ── Study area box (clean outline only) ──────────────────────
    xmin, xmax, ymin, ymax = main_extent
    ax_in.add_patch(mpatches.Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        linewidth=1.0,
        edgecolor="#8C2D04",   # softer red
        facecolor="none",
        transform=ccrs.PlateCarree(),
        zorder=4
    ))


    # ── Frame styling ────────────────────────────────────────────
    for spine in ax_in.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#666666")


# ── Label offset helper ────────────────────────────────────────────────
# Per-event manual offsets to avoid overlaps.
# Format: name-fragment → (dlon, dlat, ha)
_LABEL_OFFSETS = {
    "1812 Wrightwood":       ( 0.25, -0.25, "left"),
    "1812 Santa Barbara":    (-0.25,  0.20, "right"),
    "1857 Fort Tejon":       (-0.25,  0.20, "right"),
    "1872 Owens Valley":     ( 0.25,  0.15, "left"),
    "1892 Imperial Valley":  ( 0.25, -0.25, "left"),
    "1906 San Francisco":    (-0.25,  0.20, "right"),
    "1927 Lompoc":           (-0.25,  0.20, "right"),
    "1940 Imperial Valley":  (-0.25, -0.30, "right"),
    "1952 Kern County":      ( 0.25,  0.18, "left"),
    "1992 Landers":          ( 0.25,  0.18, "left"),
    "1999 Hector Mine":      ( 0.25, -0.25, "left"),
    "2010 El Mayor-Cucapah": (-0.25, -0.40, "right"),
    "2019 Ridgecrest M7.1":  ( 0.25,  0.18, "left"),
}

def _label_offset(name):
    for key, val in _LABEL_OFFSETS.items():
        if key in name:
            return val
    return (0.25, 0.18, "left")  # default

# ── Main map ──────────────────────────────────────────────────────────
def plot_study_area(fault_segs, output_path, historical_eqs=None):
    if historical_eqs is None:
        historical_eqs = HISTORICAL_EQS
    extent = MAP_EXTENT
    proj   = ccrs.PlateCarree()
    xmin, xmax, ymin, ymax = extent
    # figsize chosen so the [0.06,0.06,0.88,0.88] axes rect matches the
    # extent aspect exactly — the inset placement in figure coordinates
    # then lines up with the drawn map frame. Derived from MAP_EXTENT
    # rather than hardcoded, so widening the extent doesn't silently
    # distort the map.
    fig_w = 15.15
    fig_h = fig_w * (ymax - ymin) / (xmax - xmin)
    fig    = plt.figure(figsize=(fig_w, fig_h))
    ax     = fig.add_axes([0.06, 0.06, 0.88, 0.88], projection=proj)
    ax.set_extent(extent, crs=proj)

    # ── Geography ────────────────────────────────────────────────────
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),  facecolor="#C8DFF0", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),   facecolor="#F0EFE6", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"),  facecolor="#C8DFF0",
                   edgecolor="#6BAED6", linewidth=0.3, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#AAAAAA", linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#666",
                   linewidth=0.8, linestyle="--", zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#333", linewidth=0.9, zorder=9)

    # ── Study region boxes ───────────────────────────────────────────
    region_handles = []
    for rname, rinfo in REGIONS.items():
        x0,x1 = rinfo["lon_range"]; y0,y1 = rinfo["lat_range"]; col = rinfo["color"]

        # Rupture search-radius box (drawn first, so it sits underneath
        # the solid hazard-grid box) — the source-to-site distance cutoff,
        # not the computed hazard-grid area itself.
        radius_km = rinfo.get("search_radius_km")
        if radius_km:
            (rx0, rx1), (ry0, ry1) = _radius_box((x0, x1), (y0, y1), radius_km)
            ax.plot([rx0,rx1,rx1,rx0,rx0], [ry0,ry0,ry1,ry1,ry0],
                    color=col, linewidth=3.0, linestyle=(0, (7, 4)), alpha=0.95,
                    transform=proj, zorder=7)

        ax.add_patch(mpatches.Rectangle((x0,y0), x1-x0, y1-y0,
            linewidth=2.2, edgecolor=col, facecolor=col, alpha=0.14,
            transform=proj, zorder=4))
        ax.plot([x0,x1,x1,x0,x0], [y0,y0,y1,y1,y0],
                color=col, linewidth=2.2, transform=proj, zorder=5)
        region_handles.append(mpatches.Patch(
            facecolor=col, alpha=0.5, edgecolor=col, linewidth=1.5, label=rname))

    if any(rinfo.get("search_radius_km") for rinfo in REGIONS.values()):
        region_handles.append(Line2D([0], [0], color="#555555", linewidth=3.0,
            linestyle=(0, (7, 4)), label="300 km source–site search radius"))

    # ── On-map callouts for the 300 km radius boxes ───────────────────
    # One callout per region, each pointing at a stretch of its own
    # dashed box that's clear of the legend, seismicity, and fault
    # clutter — so the box is identified without a legend lookup.
    sf_rinfo = REGIONS.get("San Francisco (0.1° grid)")
    if sf_rinfo and sf_rinfo.get("search_radius_km"):
        # Top edge, in the empty inland gap between the coastal and
        # Sierra fault zones.
        _, (_, sf_ry1) = _radius_box(sf_rinfo["lon_range"], sf_rinfo["lat_range"],
                                      sf_rinfo["search_radius_km"])
        ax.annotate(
            "300 km rupture\nsearch radius (SF)",
            xy=(-120.0, sf_ry1), xycoords=proj._as_mpl_transform(ax),
            xytext=(-120.0, 40.55), textcoords=proj._as_mpl_transform(ax),
            ha="center", va="top", fontsize=FS(12), fontweight="bold",
            color="#D6604D",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      alpha=0.92, edgecolor="#D6604D", linewidth=1.2),
            arrowprops=dict(arrowstyle="-|>", color="#D6604D", lw=2.0,
                             shrinkA=2, shrinkB=2),
            zorder=19)

    la_rinfo = REGIONS.get("Los Angeles (0.1° grid)")
    if la_rinfo and la_rinfo.get("search_radius_km"):
        # Top edge, out in the sparsely faulted desert east of the
        # Garlock/San Andreas junction and clear of the Nevada-border
        # line and the 2019 Ridgecrest label.
        _, (_, la_ry1) = _radius_box(la_rinfo["lon_range"], la_rinfo["lat_range"],
                                      la_rinfo["search_radius_km"])
        ax.annotate(
            "300 km rupture\nsearch radius (LA)",
            xy=(-115.8, la_ry1), xycoords=proj._as_mpl_transform(ax),
            xytext=(-115.8, 38.75), textcoords=proj._as_mpl_transform(ax),
            ha="center", va="top", fontsize=FS(12), fontweight="bold",
            color="#2166AC",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      alpha=0.92, edgecolor="#2166AC", linewidth=1.2),
            arrowprops=dict(arrowstyle="-|>", color="#2166AC", lw=2.0,
                             shrinkA=2, shrinkB=2),
            zorder=19)

    # ── Fault traces ─────────────────────────────────────────────────
    # rasterized: ~57k vector line paths would otherwise bloat the PDF
    # export to several MB (as seen with the hazard-map figures' fault
    # overlays); text/frame/legend stay true vector.
    for lo,la in fault_segs:
        ax.plot(lo, la, color="#8B1A1A", linewidth=0.5, alpha=0.70,
                transform=proj, zorder=6, rasterized=True)

    # ── Earthquakes ─────────────────────────────────────────────────
    stroke = [pe.withStroke(linewidth=3.0, foreground="white")]

    # Pass 1: circles for M < 7.0
    for name, lon, lat, mw, yr in historical_eqs:
        if mw < 7.0:
            col, _ = mw_bin(mw)
            ax.scatter(lon, lat, s=mw_size_circle(mw), c=col, marker="o",
                       edgecolors="#333", linewidths=0.7, alpha=0.90,
                       transform=proj, zorder=14)

    # Pass 2: stars for M ≥ 7.0 (drawn on top)
    for name, lon, lat, mw, yr in historical_eqs:
        if mw >= 7.0:
            col, _ = mw_bin(mw)
            ax.scatter(lon, lat, s=mw_size_star(mw), c=col, marker="*",
                       edgecolors="#111", linewidths=0.7, alpha=0.95,
                       transform=proj, zorder=15)

    # Pass 3: annotations for M ≥ 7.0 — NZ-paper style "(Mw, Year)"
    texts = []

    for name, lon, lat, mw, yr in historical_eqs:
        if mw >= 7.0:
            dlon, dlat, ha = _label_offset(name)
            label = f"({mw:.1f}, {yr})"

            t = ax.text(
                lon + dlon, lat + dlat, label,
                fontsize=FS(9.5), fontweight="bold",
                color="#1A0000",
                ha=ha, va="bottom",
                transform=proj, zorder=16,
                path_effects=stroke
            )
            texts.append(t)

    # ── Cities ───────────────────────────────────────────────────────
    for name, lon, lat, dlon, dlat, ha in CITIES:
        ax.plot(lon, lat, marker="o", markersize=6.0,
                color="white", markeredgecolor="black", markeredgewidth=1.1,
                transform=proj, zorder=20)

        t = ax.text(
            lon + dlon, lat + dlat, name,
            fontsize=FS(10), fontweight="bold", fontstyle="italic",
            color="#003366",
            ha=ha, va="center",
            transform=proj, zorder=21,
            path_effects=stroke
        )
        texts.append(t)
    
    # --- Adjust all labels together
    adjust_text(
        texts,
        ax=ax,
        expand_points=(1.2, 1.4),
        expand_text=(1.2, 1.4),
        force_text=0.8,
        force_points=0.6,
        lim=200,
    )

    # ── Dotted grid lines (no labels — labels come from native ticks) ──
    gl = ax.gridlines(draw_labels=False, linewidth=0.5, color="gray",
                      alpha=0.5, linestyle=":", zorder=10)
    gl.xlocator = mticker.MultipleLocator(2.0)
    gl.ylocator = mticker.MultipleLocator(1.0)

    # ── GMT-style frame: inward ticks + labels on all 4 sides ─────────
    xmin, xmax, ymin, ymax = extent
    lon_ticks = np.arange(np.ceil(xmin / 2.0) * 2.0, xmax + 0.01, 2.0)
    lat_ticks = np.arange(np.ceil(ymin), ymax + 0.01, 1.0)
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="x", which="major", direction="in",
                   length=0, width=0, color="black", labelsize=FS(12),
                   top=True, bottom=True, labeltop=True, labelbottom=True, pad=10)
    ax.tick_params(axis="y", which="major", direction="in",
                   length=0, width=0, color="black", labelsize=FS(12),
                   left=True, right=True, labelleft=True, labelright=True, pad=10)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")

    # ── Decorations ──────────────────────────────────────────────────
    _add_fancy_frame(ax, extent, proj, lon_step=2.0, lat_step=1.0, band_frac=0.007)
    _add_scale_bar(ax, extent, proj, bar_km=200)
    _add_inset(fig, extent, ax_parent=ax)
    # North arrow sits just left of the inset (axes-fraction x~0.87-0.99,
    # y~0.85-0.99) rather than top-left, which used to land it right on
    # top of the Mendocino earthquake cluster (~lon -124, lat 41). This
    # NE-corner spot (lon ~-116, lat ~41) is empty desert/high-desert
    # terrain with no plotted seismicity.
    _add_north_arrow(ax, extent, proj, x_frac=0.80)

    # ── Legend ───────────────────────────────────────────────────────
    def _hdr(txt):
        """Invisible spacer / bold section header in the legend."""
        return Line2D([], [], linestyle="none", label=txt)

    # --- Circle entries (M < 7.0): fixed marker size in legend,
    #     colour matches the actual map colour for that bin centre ---
    circle_entries = [
        (5.75, "5.5 \u2264 M < 6.0"),
        (6.25, "6.0 \u2264 M < 6.5"),
        (6.75, "6.5 \u2264 M < 7.0"),
    ]
    circle_handles = []
    for mw, lbl in circle_entries:
        col, _ = mw_bin(mw)
        ms = np.sqrt(mw_size_circle(mw))
        circle_handles.append(
            Line2D([0], [0], marker="o", markersize=ms,
                   color="none", markerfacecolor=col,
                   markeredgecolor="#333", markeredgewidth=0.7,
                   linewidth=0, label=lbl))

    # --- Star entries (M ≥ 7.0): same colour logic, star marker ---
    star_entries = [
        (7.25, "7.0 \u2264 M < 7.5"),
        (7.75, "M \u2265 7.5"),
    ]
    star_handles = []
    for mw, lbl in star_entries:
        col, _ = mw_bin(mw)
        ms = np.sqrt(mw_size_star(mw))
        star_handles.append(
            Line2D([0], [0], marker="*", markersize=ms,
                   color="none", markerfacecolor=col,
                   markeredgecolor="#111", markeredgewidth=0.7,
                   linewidth=0, label=lbl))

    other_handles = [
        Line2D([0], [0], color="#8B1A1A", linewidth=2.0,
               label="Quaternary Faults (UCERF3)"),
        Line2D([0], [0], marker="o", markersize=7, color="none",
               markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=1.1, linewidth=0,
               label="$\\bf{\\it{Major\\ city}}$"),
    ]

    all_handles = (
        [_hdr("Seismicity (M \u2265 5.5, 1800\u20132024)")]   # ← shorter section header
        + circle_handles
        + star_handles
        + [_hdr("")]
        + [_hdr("Study Regions & Features")]
        + region_handles
        + other_handles
    )

    leg = ax.legend(
        handles=all_handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.03),
        framealpha=0.94,
        fontsize=FS(12),                          # slightly smaller font
        title="Map Legend",
        title_fontproperties={"weight": "bold", "size": 12},
        borderpad=1.2,
        labelspacing=0.9,
        handlelength=1.4,
        handletextpad=1.8,
    )
    leg.set_zorder(40)   # opaque box must sit above the dashed radius lines (zorder=7)
    ax.add_artist(leg)

    # No in-figure title — BSSA art guidelines put that text in the caption.

    fig.savefig(str(output_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"\u2713 Saved: {output_path}")


# \u2500\u2500 Statewide patch-stats map (Figure 1 basemap style) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
def _region_legend_handles(fault_line=True):
    """LA/SF study-box color key, so a patch-stats map is self-contained
    without requiring a cross-reference back to Figure 1."""
    handles = [Line2D([0], [0], color=rinfo["color"], linewidth=2.2, label=rname)
               for rname, rinfo in REGIONS.items()]
    if any(rinfo.get("search_radius_km") for rinfo in REGIONS.values()):
        handles.append(Line2D([0], [0], color="#555555", linewidth=3.0,
            linestyle=(0, (7, 4)), label="300 km source–site search radius"))
    if fault_line:
        handles.append(Line2D([0], [0], color="#999999", linewidth=1.2,
                               label="UCERF3 fault traces"))
    return handles


def _draw_patch_stats_panel(ax, fig, fault_segs, patch_df, stat_col, cmap, norm,
                            marker_size=1.6, north_arrow_x_frac=0.045,
                            show_region_legend=False, show_right_ticks=False):
    """Draw one California-wide patch-statistics panel (geography, faults,
    study boxes, patch scatter, cities, grid/frame/scale-bar/inset/north
    arrow) onto an existing GeoAxes. Mirrors the Figure-1 study-area map's
    decorations so single- and multi-panel outputs share one visual style.
    Returns (sc, pdata) \u2014 sc for the colorbar, pdata for the stats box."""
    extent = MAP_EXTENT
    proj   = ccrs.PlateCarree()
    xmin, xmax, ymin, ymax = extent

    ax.set_extent(extent, crs=proj)

    ax.add_feature(cfeature.OCEAN.with_scale("50m"),  facecolor="#C8DFF0", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),   facecolor="#F0EFE6", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"),  facecolor="#C8DFF0",
                   edgecolor="#6BAED6", linewidth=0.3, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#AAAAAA", linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#666",
                   linewidth=0.8, linestyle="--", zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#333", linewidth=0.9, zorder=9)

    # rasterized: same reasoning as plot_study_area()'s fault loop above.
    for lo, la in fault_segs:
        ax.plot(lo, la, color="#999999", linewidth=0.35, alpha=0.35,
                transform=proj, zorder=4, rasterized=True)

    if _NAMED_FAULT_SEGS:
        _label_faults_at_anchors(ax, _NAMED_FAULT_SEGS, STATEWIDE_FAULT_LABELS, proj)

    for rname, rinfo in REGIONS.items():
        x0, x1 = rinfo["lon_range"]; y0, y1 = rinfo["lat_range"]
        radius_km = rinfo.get("search_radius_km")
        if radius_km:
            (rx0, rx1), (ry0, ry1) = _radius_box((x0, x1), (y0, y1), radius_km)
            ax.plot([rx0,rx1,rx1,rx0,rx0], [ry0,ry0,ry1,ry1,ry0],
                    color=rinfo["color"], linewidth=3.0, linestyle=(0, (7, 4)),
                    alpha=0.95, transform=proj, zorder=17)
        ax.plot([x0,x1,x1,x0,x0], [y0,y0,y1,y1,y0],
                color=rinfo["color"], linewidth=2.2, transform=proj, zorder=18)

    mask = (
        (patch_df["lon"] >= xmin) & (patch_df["lon"] <= xmax) &
        (patch_df["lat"] >= ymin) & (patch_df["lat"] <= ymax) &
        (patch_df[stat_col].notna()) & (patch_df[stat_col] > 0)
    )
    pdata = patch_df[mask].sort_values(stat_col)   # low first -> high on top
    sc = ax.scatter(
        pdata["lon"].values, pdata["lat"].values,
        c=pdata[stat_col].values, s=marker_size,
        cmap=cmap, norm=norm,
        alpha=0.90, linewidths=0,
        transform=proj, zorder=8, rasterized=True,
    )

    stroke = [pe.withStroke(linewidth=3.0, foreground="white")]
    texts = []
    for name, lon, lat, dlon, dlat, ha in CITIES:
        ax.plot(lon, lat, marker="o", markersize=6.0,
                color="white", markeredgecolor="black", markeredgewidth=1.1,
                transform=proj, zorder=20)
        t = ax.text(lon + dlon, lat + dlat, name,
                    fontsize=FS(10), fontweight="bold", fontstyle="italic",
                    color="#003366", ha=ha, va="center",
                    transform=proj, zorder=21, path_effects=stroke)
        texts.append(t)
    adjust_text(texts, ax=ax,
                expand_points=(1.2, 1.4), expand_text=(1.2, 1.4),
                force_text=0.8, force_points=0.6, lim=200)

    gl = ax.gridlines(draw_labels=False, linewidth=0.5, color="gray",
                      alpha=0.5, linestyle=":", zorder=10)
    gl.xlocator = mticker.MultipleLocator(2.0)
    gl.ylocator = mticker.MultipleLocator(1.0)

    lon_ticks = np.arange(np.ceil(xmin / 2.0) * 2.0, xmax + 0.01, 2.0)
    lat_ticks = np.arange(np.ceil(ymin), ymax + 0.01, 1.0)
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="x", which="major", direction="in",
                   length=0, width=0, color="black", labelsize=FS(12),
                   top=True, bottom=True, labeltop=True, labelbottom=True, pad=10)
    ax.tick_params(axis="y", which="major", direction="in",
                   length=0, width=0, color="black", labelsize=FS(12),
                   left=True, right=show_right_ticks, labelleft=True,
                   labelright=show_right_ticks, pad=10)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")

    _add_fancy_frame(ax, extent, proj, lon_step=2.0, lat_step=1.0, band_frac=0.007)
    _add_scale_bar(ax, extent, proj, bar_km=200)
    _add_inset(fig, extent, ax_parent=ax)
    _add_north_arrow(ax, extent, proj, x_frac=north_arrow_x_frac)

    if show_region_legend:
        # Stacked directly above the stats box in the same bottom-left
        # corner (both left-aligned at x=0.015) so the two read as one
        # info column instead of competing corners.
        leg = ax.legend(handles=_region_legend_handles(), loc="lower left",
                        bbox_to_anchor=(0.015, 0.185), framealpha=0.90,
                        fontsize=FS(10.5), title="Study Regions",
                        title_fontproperties={"weight": "bold", "size": 11},
                        borderpad=0.7, labelspacing=0.6,
                        handlelength=1.6, handletextpad=1.0)
        leg.set_zorder(40)   # opaque box must sit above the dashed radius boxes (zorder=17)
        ax.add_artist(leg)

    return sc, pdata


def _add_stats_box(ax, pdata, stat_col, stat_fmt, sim_kyr=None):
    val_med = stat_fmt.format(pdata[stat_col].median())
    val_max = stat_fmt.format(pdata[stat_col].max())
    sim_line = f"Sim. \u2248 {sim_kyr:.0f} kyr\n" if sim_kyr else ""
    ax.text(0.015, 0.03,
            f"{sim_line}Active patches: {len(pdata):,}\n"
            f"Median: {val_med}\nMax: {val_max}",
            transform=ax.transAxes, fontsize=FS(11), verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      alpha=0.90, edgecolor="#888888", linewidth=0.8),
            zorder=25)


def _add_panel_letter_below(fig, ax, fig_w, fig_h, letter, dy=0.22, dx=0.05, fontsize=FS(15)):
    """Bold '(a)'/'(b)' just outside an axes' bottom-left corner, matching
    the convention already used by the LA/SF 2-panel figures in this
    chapter (plot_study_area.py's _add_panel_letter)."""
    p = ax.get_position()
    label_y = max(p.y0 - dy / fig_h, 0.005)
    fig.text(p.x0 - dx / fig_w, label_y, letter,
             fontsize=fontsize, fontweight="bold", ha="left", va="top")


def plot_patch_stats_statewide(fault_segs, patch_df, output_path,
                               stat_col, cmap, norm, cbar_label,
                               sim_kyr=None, marker_size=1.6,
                               stat_fmt="{:.0f}"):
    """Single California-wide map of per-patch RSQSim statistics (standalone,
    one-off use \u2014 the chapter now uses plot_patch_stats_2panel_statewide)."""
    xmin, xmax, ymin, ymax = MAP_EXTENT
    fig_w = 15.15
    fig_h = fig_w * (ymax - ymin) / (xmax - xmin)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax  = fig.add_axes([0.06, 0.06, 0.88, 0.88], projection=ccrs.PlateCarree())
    sc, pdata = _draw_patch_stats_panel(ax, fig, fault_segs, patch_df, stat_col,
                                        cmap, norm, marker_size=marker_size,
                                        show_region_legend=True)
    _add_stats_box(ax, pdata, stat_col, stat_fmt, sim_kyr)

    cbar_ax = fig.add_axes([0.975, 0.22, 0.014, 0.52])
    cb = fig.colorbar(sc, cax=cbar_ax)
    cb.set_label(cbar_label, fontsize=FS(12), fontweight="bold", labelpad=8)
    cb.ax.tick_params(labelsize=FS(11))
    if isinstance(norm, mcolors.BoundaryNorm):
        cb.set_ticks(norm.boundaries)
        cb.set_ticklabels([f"{int(b):,}" for b in norm.boundaries])

    fig.savefig(str(output_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"\u2713 Saved: {output_path}")


def plot_patch_stats_2panel_statewide(fault_segs, patch_df, output_path,
                                      sim_kyr=None, orientation="stacked"):
    """Combined Figure 3: (a) rupture count, (b) mean rupture magnitude \u2014
    both California-wide. orientation="stacked" (default) keeps each panel
    at the full Figure-1 map width (and its font sizes); orientation=
    "side_by_side" halves each panel's width to fit two across the page,
    trading legibility of small labels for a shorter overall figure \u2014
    kept only for side-by-side comparison against the stacked version.
    Each panel carries its own north arrow/inset/scale bar, since either
    could be lifted out and used standalone; only the first panel carries
    the study-region color key (redundant on both)."""
    xmin, xmax, ymin, ymax = MAP_EXTENT
    lon_span, lat_span = xmax - xmin, ymax - ymin
    aspect = lon_span / lat_span

    # duration spelled out in the colorbar title itself (not just the stats
    # box) so a reader glancing at the legend alone knows what's being
    # counted, per John's review comment.
    if sim_kyr:
        count_label = f"Rupture Count in {sim_kyr*1000:,.0f} Years (M \u2265 6.5)"
    else:
        count_label = "Rupture Count (M \u2265 6.5)"

    specs = [
        ("rupture_count", *_make_count_cmap_norm_discrete(),
         count_label, "{:,.0f}", "(a)"),
        ("avg_magnitude", *_make_avgmag_cmap_norm(),
         "Mean Rupture Magnitude (Mw)", "{:.1f}", "(b)"),
    ]

    if orientation == "side_by_side":
        panel_h_in    = 9.0
        panel_w_in    = panel_h_in * aspect
        left_margin   = 0.85
        right_margin  = 1.15
        bottom_margin = 0.55
        top_margin    = 0.10
        gap           = 2.3   # room for two colorbars + facing tick labels, plus clearance

        fig_w = left_margin + 2 * panel_w_in + gap + right_margin
        fig_h = bottom_margin + panel_h_in + top_margin
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
        proj = ccrs.PlateCarree()

        x_cursor = left_margin
        for i, (stat_col, cmap, norm, cbar_label, stat_fmt, letter) in enumerate(specs):
            rect = [x_cursor / fig_w, bottom_margin / fig_h,
                    panel_w_in / fig_w, panel_h_in / fig_h]
            ax = fig.add_axes(rect, projection=proj)
            sc, pdata = _draw_patch_stats_panel(
                ax, fig, fault_segs, patch_df, stat_col, cmap, norm,
                north_arrow_x_frac=0.06, show_region_legend=(i == 0))
            _add_stats_box(ax, pdata, stat_col, stat_fmt, sim_kyr)
            _add_panel_letter_below(fig, ax, fig_w, fig_h, letter)

            p = ax.get_position()
            cbar_ax = fig.add_axes([p.x1 + 0.012, p.y0 + p.height * 0.22,
                                    0.012, p.height * 0.56])
            cb = fig.colorbar(sc, cax=cbar_ax)
            cb.set_label(cbar_label, fontsize=FS(10), fontweight="bold", labelpad=6)
            cb.ax.tick_params(labelsize=FS(9))
            if isinstance(norm, mcolors.BoundaryNorm):
                cb.set_ticks(norm.boundaries)
                cb.set_ticklabels([f"{int(b):,}" for b in norm.boundaries])
            x_cursor += panel_w_in + gap

    else:  # "stacked"
        panel_w_in    = 13.0
        panel_h_in    = panel_w_in / aspect
        left_margin   = 0.85
        right_margin  = 1.15   # colorbar + label
        bottom_margin = 0.55
        top_margin    = 0.10
        gap           = 0.85   # room for top panel's bottom tick labels + panel-letter clearance

        fig_w = left_margin + panel_w_in + right_margin
        fig_h = bottom_margin + 2 * panel_h_in + gap + top_margin
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
        proj = ccrs.PlateCarree()

        for i, (stat_col, cmap, norm, cbar_label, stat_fmt, letter) in enumerate(specs):
            # i=0 -> top panel (a), i=1 -> bottom panel (b)
            bottom = bottom_margin + (panel_h_in + gap) if i == 0 else bottom_margin
            rect = [left_margin / fig_w, bottom / fig_h,
                    panel_w_in / fig_w, panel_h_in / fig_h]
            ax = fig.add_axes(rect, projection=proj)
            sc, pdata = _draw_patch_stats_panel(
                ax, fig, fault_segs, patch_df, stat_col, cmap, norm,
                show_region_legend=(i == 0))
            _add_stats_box(ax, pdata, stat_col, stat_fmt, sim_kyr)
            _add_panel_letter_below(fig, ax, fig_w, fig_h, letter)

            p = ax.get_position()
            cbar_ax = fig.add_axes([p.x1 + 0.012, p.y0 + p.height * 0.22,
                                    0.016, p.height * 0.56])
            cb = fig.colorbar(sc, cax=cbar_ax)
            cb.set_label(cbar_label, fontsize=FS(12), fontweight="bold", labelpad=8)
            cb.ax.tick_params(labelsize=FS(11))
            if isinstance(norm, mcolors.BoundaryNorm):
                cb.set_ticks(norm.boundaries)
                cb.set_ticklabels([f"{int(b):,}" for b in norm.boundaries])

    fig.savefig(str(output_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"\u2713 Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Figure 1 — Study area map (+ statewide patch-stats maps)")
    parser.add_argument("--fault_cache", default=None,
                        help="Path to cached fault GeoJSON file")
    parser.add_argument("--eq_cache", default=None,
                        help="Path to cached USGS ComCat earthquake GeoJSON "
                             "file — avoids re-querying earthquake.usgs.gov "
                             "on every run")
    parser.add_argument("--patch_stats", default=None,
                        help="Path to patch_stats.csv — enables the statewide "
                             "rupture-count and mean-magnitude maps")
    parser.add_argument("--catalog", default=None,
                        help="Path to RSQSim catalog CSV (only used to compute "
                             "the simulation duration for the stats box)")
    parser.add_argument("--output", default=None,
                        help="Output directory for the figure")
    parser.add_argument("--pubs_dir", default=None,
                        help="If given, also save publication-ready PDF "
                             "versions of the study-area and patch-stats "
                             "figures here (fault traces rasterized to keep "
                             "file size reasonable; text/frame/legend stay "
                             "vector)")
    args = parser.parse_args()
    output_dir = Path(args.output) if args.output else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading fault traces …")
    xmin, xmax, ymin, ymax = MAP_EXTENT
    fault_segs = fetch_fault_lines(
        bbox=(xmin, ymin, xmax, ymax),
        cache_file=args.fault_cache)
    logger.info(f"  {len(fault_segs)} segments")
    logger.info("Clipping faults to California + offshore …")
    fault_segs = clip_faults_to_california(fault_segs, MAP_EXTENT)
    global _NAMED_FAULT_SEGS
    if args.fault_cache and Path(args.fault_cache).exists():
        _NAMED_FAULT_SEGS = _load_named_fault_segs(args.fault_cache)
        logger.info(f"Loaded {len(_NAMED_FAULT_SEGS):,} named fault lines for labels")

    logger.info("Loading historical earthquake catalog (USGS ComCat) …")
    historical_eqs = fetch_historical_eqs(
        bbox=(xmin, ymin, xmax, ymax), min_mag=5.5,
        cache_file=args.eq_cache)
    logger.info(f"  {len(historical_eqs)} events M>=5.5, 1800-2024 (raw bbox query)")
    logger.info("Filtering to events near California …")
    historical_eqs = filter_eqs_near_california(historical_eqs, buffer_km=75)
    n_m7 = sum(1 for _, _, _, mw, _ in historical_eqs if mw >= 7.0)
    logger.info(f"  {n_m7} events M>=7.0 (labeled)")

    logger.info("Plotting …")
    plot_study_area(fault_segs, output_dir / "figure2_study_area.png",
                    historical_eqs=historical_eqs)

    pubs_dir = Path(args.pubs_dir) if args.pubs_dir else None
    if pubs_dir:
        pubs_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Exporting publication PDF: study-area map …")
        plot_study_area(fault_segs, pubs_dir / "Figure1_study_area_2panel.pdf",
                        historical_eqs=historical_eqs)

    if args.patch_stats:
        import pandas as pd
        ps_path = Path(args.patch_stats)
        if not ps_path.exists():
            logger.error(f"patch_stats.csv not found: {ps_path}")
        else:
            logger.info(f"Loading patch stats: {ps_path} …")
            patch_df = pd.read_csv(ps_path)
            logger.info(f"  {len(patch_df):,} patches  "
                        f"({(patch_df['rupture_count'] > 0).sum():,} active)")

            sim_kyr = None
            if args.catalog and Path(args.catalog).exists():
                cat = pd.read_csv(args.catalog,
                                  usecols=["Occurrence Time (s)"])
                t_range = (cat["Occurrence Time (s)"].max()
                           - cat["Occurrence Time (s)"].min())
                sim_kyr = t_range / (365.25 * 24 * 3600 * 1000)

            logger.info("Plotting combined statewide patch-stats figure "
                        "(a) rupture count / (b) mean magnitude — stacked …")
            plot_patch_stats_2panel_statewide(
                fault_segs, patch_df,
                output_dir / "figure3_patch_stats_statewide_2panel.png",
                sim_kyr=sim_kyr, orientation="stacked",
            )

            if pubs_dir:
                logger.info("Exporting publication PDF: patch-stats figure …")
                plot_patch_stats_2panel_statewide(
                    fault_segs, patch_df,
                    pubs_dir / "Figure3_patch_stats_statewide_2panel.pdf",
                    sim_kyr=sim_kyr, orientation="stacked",
                )

            logger.info("Plotting side-by-side variant for comparison …")
            plot_patch_stats_2panel_statewide(
                fault_segs, patch_df,
                output_dir / "figure3_patch_stats_statewide_2panel_sidebyside.png",
                sim_kyr=sim_kyr, orientation="side_by_side",
            )

    logger.info("Done.")

if __name__ == "__main__":
    main()