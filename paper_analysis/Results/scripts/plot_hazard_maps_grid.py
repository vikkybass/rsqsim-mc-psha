#!/usr/bin/env python3
"""
Cartopy Hazard Maps for RSQSim PSHA — USGS-STYLE GRID VERSION
Based on the working doc-5 version with additions:
  - Scale bar (USGS-style, bottom-left, 100 km)
  - City labels (tight to point, white stroke halo)
  - Fault name labels (short leader lines, close to trace)
  - Gridlines with explicit 0.5°/0.25° spacing
  - All four panels show lat labels

Usage:
    python plot_hazard_maps_grid.py --data arcgis_data_sequential_PGA.csv --im PGA
    python plot_hazard_maps_grid.py --data arcgis_data_sequential_SA0P2.csv --im "SA(0.2)"

Author: Victor Olawoyin  |  April 2026
"""

import os, sys, json, argparse, logging, warnings, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

try:
    from scipy.interpolate import griddata as _scipy_griddata
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))
try:
    from im_utils import resolve_im_labels
except ImportError:
    def resolve_im_labels(token):
        _IM = {
            'pga':   ('PGA',     'Peak Ground Acceleration (PGA)'),
            'sa0p2': ('SA(0.2)', 'Spectral Acceleration SA(0.2s)'),
            'sa02':  ('SA(0.2)', 'Spectral Acceleration SA(0.2s)'),
            'sa0p3': ('SA(0.3)', 'Spectral Acceleration SA(0.3s)'),
            'sa0p5': ('SA(0.5)', 'Spectral Acceleration SA(0.5s)'),
            'sa1p0': ('SA(1.0)', 'Spectral Acceleration SA(1.0s)'),
            'sa10':  ('SA(1.0)', 'Spectral Acceleration SA(1.0s)'),
            'sa2p0': ('SA(2.0)', 'Spectral Acceleration SA(2.0s)'),
            'sa3p0': ('SA(3.0)', 'Spectral Acceleration SA(3.0s)'),
        }
        key = (token or '').lower().replace('(','').replace(')','').replace('.','p')
        for k, v in _IM.items():
            if k in key: return v
        return (token, token)

# ── Figure font scaling (Orig 1, 2026-09-24) ──────────────────────────────
# One knob for every text size in this script: the rcParams sizes and each
# hard-coded size, written as FS(<original size>). Set FONT_SCALE = 1.0 to
# restore the pre-2026-09-24 sizes exactly.
FONT_SCALE = 1.3


def FS(size):
    """Scale a font size by FONT_SCALE."""
    return size * FONT_SCALE


plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.size": FS(11), "font.family": "sans-serif",
    "axes.labelsize": FS(12), "axes.titlesize": FS(13),
    "xtick.labelsize": FS(9), "ytick.labelsize": FS(9), "legend.fontsize": FS(9),
})

RETURN_PERIODS = ["475yr", "975yr", "2475yr"]
RP_LABELS = {
    "475yr":  "10% PoE in 50 yr  (475-yr RP)",
    "975yr":  "5% PoE in 50 yr  (975-yr RP)",
    "2475yr": "2% PoE in 50 yr  (2475-yr RP)",
}

# ── USGS 2023 NSHM official discrete colormap ─────────────────────────
USGS_LEVELS = [
    0.02, 0.04, 0.06, 0.08, 0.10,
    0.12, 0.14, 0.16, 0.18, 0.20,
    0.30, 0.40, 0.50, 0.60, 0.80,
    1.20, 1.60, 2.00,
]
_USGS_INTERVAL_COLORS = [
    "#C8C8C8","#AAAAAA","#E0F4FF","#A8E6FF","#70D0FF",
    "#38BCFF","#00A8E8","#00C8A0","#00DC60","#80E000",
    "#FFFF00","#FFD000","#FF9000","#FF5000","#E00000",
    "#A00000","#600000",
]

def make_pga_norm(vmax=2.0):
    levels = [lv for lv in USGS_LEVELS if lv <= vmax * 1.05]
    if not levels or levels[-1] < vmax:
        levels.append(float(np.ceil(vmax * 10) / 10))
    if len(levels) < 2:
        levels = [0.02, max(0.04, vmax)]
    n_intervals = len(levels) - 1
    colors_trimmed = _USGS_INTERVAL_COLORS[:n_intervals]
    cmap = mcolors.ListedColormap(colors_trimmed, name="usgs_nshm_trimmed")
    cmap.set_under("#EBEBEB")
    cmap.set_over("#300000")
    norm = mcolors.BoundaryNorm(boundaries=levels, ncolors=n_intervals, clip=False)
    return norm, levels, cmap

DIFF_ABS_CMAP = "RdBu_r"
DIFF_PCT_CMAP = "RdBu_r"
LAND_COLOR    = "#F2F2EE"
OCEAN_COLOR   = "#D0E8F5"

# ── Fault fetching ─────────────────────────────────────────────────────
CGS_UCERF3_BASE     = "https://gis.conservation.ca.gov/server/rest/services/CGS/MS48_UCERF3Faults/MapServer"
SCIENCEBASE_FAULTS_URL = "https://www.sciencebase.gov/catalog/item/61e06729d34e8911d9fe9da9?format=json"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RSQSim-PSHA-plotter/1.0)"}

def _parse_geojson_segments(gj):
    segments = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if gtype == "LineString":
            arr = np.array(coords)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                segments.append((arr[:, 0], arr[:, 1]))
        elif gtype == "MultiLineString":
            for part in coords:
                arr = np.array(part)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    segments.append((arr[:, 0], arr[:, 1]))
    return segments

def _build_cgs_query_url(layer_id, bbox):
    xmin, ymin, xmax, ymax = bbox
    geom = (f"%7B%22xmin%22%3A{xmin}%2C%22ymin%22%3A{ymin}%2C"
            f"%22xmax%22%3A{xmax}%2C%22ymax%22%3A{ymax}%7D")
    return (f"{CGS_UCERF3_BASE}/{layer_id}/query"
            f"?where=1%3D1&outFields=*&f=geojson"
            f"&geometry={geom}&geometryType=esriGeometryEnvelope"
            f"&inSR=4326&outSR=4326&resultRecordCount=2000")

def _filter_segments_to_bbox(segments, bbox):
    xmin, ymin, xmax, ymax = bbox
    return [(lo, la) for lo, la in segments
            if np.any((lo >= xmin) & (lo <= xmax) & (la >= ymin) & (la <= ymax))]

def fetch_fault_lines(bbox=(-125, 32, -113, 43), cache_file=None):
    if cache_file and Path(cache_file).exists():
        try:
            with open(cache_file) as fh: gj = json.load(fh)
            segs = _filter_segments_to_bbox(_parse_geojson_segments(gj), bbox)
            logger.info(f"   Loaded {len(segs)} fault segments from cache")
            return segs
        except Exception as exc:
            logger.warning(f"   Cache unreadable ({exc})")
    gj = None
    for layer_id in range(4):
        try:
            req = urllib.request.Request(_build_cgs_query_url(layer_id, bbox), headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=20) as resp:
                candidate = json.loads(resp.read())
            segs = _parse_geojson_segments(candidate)
            if segs:
                logger.info(f"   CGS layer {layer_id} → {len(segs)} ✓")
                gj = candidate; break
        except Exception as exc:
            logger.debug(f"   CGS layer {layer_id}: {exc}")
    if gj is None:
        try:
            req = urllib.request.Request(SCIENCEBASE_FAULTS_URL, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                sb_meta = json.loads(resp.read())
            for f in sb_meta.get("files", []):
                if f.get("name", "").lower().endswith(".geojson") and f.get("downloadUri"):
                    req2 = urllib.request.Request(f["downloadUri"], headers=_HEADERS)
                    with urllib.request.urlopen(req2, timeout=30) as resp2:
                        candidate = json.loads(resp2.read())
                    segs = _parse_geojson_segments(candidate)
                    if segs: gj = candidate; break
        except Exception as exc:
            logger.warning(f"   ScienceBase failed: {exc}")
    if gj is None: logger.warning("   No fault data."); return []
    segs = _filter_segments_to_bbox(_parse_geojson_segments(gj), bbox)
    if cache_file:
        try:
            with open(cache_file, "w") as fh: json.dump(gj, fh)
            logger.info(f"   Cached → {cache_file}")
        except Exception: pass
    return segs

# ── Grid builder ───────────────────────────────────────────────────────
def _build_regular_grid(lons, lats, values):
    unique_lons = np.sort(np.unique(np.round(lons, 5)))
    unique_lats = np.sort(np.unique(np.round(lats, 5)))
    dlon = float(np.median(np.diff(unique_lons))) if len(unique_lons) > 1 else 0.1
    dlat = float(np.median(np.diff(unique_lats))) if len(unique_lats) > 1 else 0.1
    GLON, GLAT = np.meshgrid(unique_lons, unique_lats)
    GVAL = np.full(GLON.shape, np.nan)
    lon_idx = {v: i for i, v in enumerate(unique_lons)}
    lat_idx = {v: i for i, v in enumerate(unique_lats)}
    for lo, la, val in zip(lons, lats, values):
        lo_r = float(np.round(lo, 5)); la_r = float(np.round(la, 5))
        j = min(lon_idx, key=lambda k: abs(k - lo_r))
        i = min(lat_idx, key=lambda k: abs(k - la_r))
        GVAL[lat_idx[i], lon_idx[j]] = val
    return GLON, GLAT, GVAL, dlon, dlat

def _fill_nans_for_display(GLON, GLAT, GVAL):
    mask = ~np.isnan(GVAL)
    if mask.sum() < 4: return GVAL.copy()
    if _SCIPY_AVAILABLE:
        filled = _scipy_griddata(
            (GLON[mask], GLAT[mask]), GVAL[mask], (GLON, GLAT), method="linear")
        still_nan = np.isnan(filled)
        if still_nan.any():
            filled[still_nan] = _scipy_griddata(
                (GLON[mask], GLAT[mask]), GVAL[mask],
                (GLON[still_nan], GLAT[still_nan]), method="nearest")
    else:
        filled = GVAL.copy()
        nan_i, nan_j = np.where(np.isnan(GVAL))
        val_i, val_j = np.where(~np.isnan(GVAL))
        for i, j in zip(nan_i, nan_j):
            dists = (val_i - i)**2 + (val_j - j)**2
            nn = np.argmin(dists)
            filled[i, j] = GVAL[val_i[nn], val_j[nn]]
    return filled

def _plot_pcolormesh(ax, GLON, GLAT, GVAL, dlon, dlat, cmap, norm, proj):
    lons_e = np.concatenate([[GLON[0,0]-dlon/2],
                              (GLON[0,:-1]+GLON[0,1:])/2,
                              [GLON[0,-1]+dlon/2]])
    lats_e = np.concatenate([[GLAT[0,0]-dlat/2],
                              (GLAT[:-1,0]+GLAT[1:,0])/2,
                              [GLAT[-1,0]+dlat/2]])
    ELON, ELAT = np.meshgrid(lons_e, lats_e)
    return ax.pcolormesh(ELON, ELAT, np.ma.masked_invalid(GVAL),
                         cmap=cmap, norm=norm, transform=proj,
                         zorder=6, shading="flat", rasterized=True)

def _plot_contourf(ax, GLON, GLAT, GVAL, cmap, norm, proj,
                   n_levels=25, draw_contour_lines=False):
    # Keep original NaN positions — contourf stops at data boundary
    orig_nan = np.isnan(GVAL)
    filled   = _fill_nans_for_display(GLON, GLAT, GVAL)
    filled   = np.ma.masked_where(orig_nan, filled)
    levels   = (np.array(norm.boundaries)
                if isinstance(norm, mcolors.BoundaryNorm)
                else np.linspace(norm.vmin, norm.vmax, n_levels))
    sc = ax.contourf(GLON, GLAT, filled, levels=levels, cmap=cmap, norm=norm,
                     transform=proj, zorder=6, extend="both")
    if draw_contour_lines:
        line_levels = levels[::max(1, n_levels // 6)]
        ax.contour(GLON, GLAT, filled, levels=line_levels, colors="black",
                   linewidths=0.35, alpha=0.35, transform=proj, zorder=7)
    return sc

def _render_panel(ax, lons, lats, values, cmap, norm, proj,
                  method="contourf", n_levels=25, draw_contour_lines=False):
    GLON, GLAT, GVAL, dlon, dlat = _build_regular_grid(lons, lats, values)
    if method == "pcolormesh":
        return _plot_pcolormesh(ax, GLON, GLAT, GVAL, dlon, dlat, cmap, norm, proj)
    return _plot_contourf(ax, GLON, GLAT, GVAL, cmap, norm, proj,
                          n_levels=n_levels, draw_contour_lines=draw_contour_lines)

# ── Scale bar ──────────────────────────────────────────────────────────
def _add_scale_bar(ax, extent, proj):
    """
    USGS NSHM-style segmented scale bar.
    Bottom-right corner, alternating black/white blocks,
    tick marks at 0 and 100 km, "Kilometers" label below.
    Matches the style in Petersen et al. (2024) Fig 8.
    """
    xmin, xmax, ymin, ymax = extent
    centre_lat = (ymin + ymax) / 2.0
    km_per_deg = 111.32 * np.cos(np.radians(centre_lat))
    bar_km     = 100.0
    bar_deg    = bar_km / km_per_deg
    n_segs     = 4                         # 4 alternating blocks = 25 km each
    seg_deg    = bar_deg / n_segs
    bar_h      = 0.012 * (ymax - ymin)    # block height in degrees

    # Bottom-right: 3% from right, 4% above bottom
    x1  = xmax - 0.03 * (xmax - xmin)
    x0  = x1 - bar_deg
    y0  = ymin + 0.04 * (ymax - ymin)

    stroke = [pe.withStroke(linewidth=2.0, foreground="white")]

    # Alternating black/white filled rectangles
    import matplotlib.patches as mpatches
    colors = ["black", "white", "black", "white"]
    for k in range(n_segs):
        sx0 = x0 + k * seg_deg
        sx1 = sx0 + seg_deg
        fc  = colors[k]
        ec  = "black"
        # Draw as a filled polygon using ax.fill
        ax.fill([sx0, sx1, sx1, sx0, sx0],
                [y0, y0, y0+bar_h, y0+bar_h, y0],
                color=fc, transform=proj, zorder=30, linewidth=0)
    # Black outline around whole bar
    ax.plot([x0, x1, x1, x0, x0],
            [y0, y0, y0+bar_h, y0+bar_h, y0],
            color="black", linewidth=0.8, transform=proj, zorder=31)

    # Tick labels: 0 at left, 100 at right
    ax.text(x0, y0 + bar_h * 1.6, "0",
            fontsize=FS(8.5), ha="center", va="bottom", color="black",
            transform=proj, zorder=32, path_effects=stroke)
    ax.text(x1, y0 + bar_h * 1.6, f"{bar_km:.0f}",
            fontsize=FS(8.5), ha="center", va="bottom", color="black",
            transform=proj, zorder=32, path_effects=stroke)
    # "Kilometers" label below bar
    ax.text((x0 + x1) / 2, y0 - bar_h * 0.8, "Kilometers",
            fontsize=FS(8.5), ha="center", va="top", color="black",
            transform=proj, zorder=32, path_effects=stroke)

# ── City labels ────────────────────────────────────────────────────────
# Curated offset directions so labels don't overlap faults or each other
CITIES_LA = [
    ("Los Angeles",    -118.243, 34.052,  0.07, -0.10),   # below-right
    ("Long Beach",     -118.193, 33.770,  0.07, -0.10),
    ("Pasadena",       -118.144, 34.148,  0.07,  0.04),
    ("San Bernardino", -117.290, 34.108,  0.07,  0.04),
    ("Riverside",      -117.396, 33.953,  0.07, -0.10),
    ("Anaheim",        -117.915, 33.836,  0.07,  0.04),
    ("Santa Ana",      -117.868, 33.746,  0.07, -0.10),
    ("Ventura",        -119.292, 34.274, -0.18,  0.04),   # left side
    ("Palmdale",       -118.117, 34.579,  0.07,  0.04),
    ("Lancaster",      -118.137, 34.699,  0.07,  0.04),
]
CITIES_SF = [
    ("San Francisco", -122.419, 37.775,  0.07,  0.04),
    ("Oakland",       -122.271, 37.804,  0.07,  0.04),
    ("San Jose",      -121.886, 37.339,  0.07, -0.10),
    ("Berkeley",      -122.273, 37.872, -0.18,  0.04),
    ("Hayward",       -122.081, 37.669,  0.07,  0.04),
    ("Palo Alto",     -122.143, 37.441,  0.07, -0.10),
    ("Napa",          -122.285, 38.297,  0.07,  0.04),
    ("Santa Rosa",    -122.714, 38.445, -0.18,  0.04),
]

def _add_cities(ax, proj, extent, df):
    """
    City markers matching USGS NSHM published style:
      - White filled circle with black edge
      - Label sits directly beside the point, no leader line, no box
      - White stroke behind text for readability over any background
    """
    xmin, xmax, ymin, ymax = extent
    lat_c = (df["Latitude"].min() + df["Latitude"].max()) / 2
    cities = CITIES_SF if lat_c >= 36.5 else CITIES_LA
    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]
    for rec in cities:
        name, lon, lat, dlon, dlat = rec
        if not (xmin - 0.2 <= lon <= xmax + 0.2 and ymin - 0.2 <= lat <= ymax + 0.2):
            continue
        # White-filled open circle — exactly USGS style
        ax.plot(lon, lat, marker="o", markersize=5.0,
                color="white", markeredgecolor="black", markeredgewidth=1.1,
                transform=proj, zorder=22)
        ha = "right" if dlon < 0 else "left"
        ax.text(lon + dlon, lat + dlat, name,
                fontsize=FS(8.5), color="black",
                ha=ha, va="center",
                transform=proj, zorder=23,
                path_effects=stroke)

# ── Fault name labels ──────────────────────────────────────────────────
# Each entry: name, point ON the fault (fault_pt), short offset to label (dx, dy)
# Offsets are in degrees — kept small so label is close to the trace.
# Same curated lists as plot_variance_maps.py (single San Andreas (Mojave) label; 2026-09-17)
FAULT_NAMES_LA = [
    # Single label for the whole on-map trace — it's all the Mojave
    # section here (see chapter text), so a second plain "San Andreas
    # Fault" label elsewhere on the same trace reads as a second fault.
    ("San Andreas (Mojave)",    -117.669, 34.369, 0.18,  0.14),   # anchored on the trace at Wrightwood
    ("Sierra Madre",            -118.10, 34.28,  0.05,  0.07),
    ("Hollywood",               -118.38, 34.12, -0.05,  0.07),
    ("Whittier",                -117.90, 33.98,  0.25,  0.03),   # east, clear of Puente Hills / LA labels
    ("Newport-Inglewood",       -118.15, 33.82, -0.12, -0.07),
    ("Puente Hills",            -118.05, 34.00, -0.05, -0.17),   # below the Los Angeles city label
    ("Elsinore",                -117.68, 33.78,  0.08, -0.07),
    ("San Jacinto",             -117.20, 33.88,  0.09, -0.07),
    ("Santa Ynez",              -119.25, 34.52, -0.05,  0.08),
]
FAULT_NAMES_SF = [
    ("San Andreas",             -122.44, 37.40,  0.0,   0.09),
    ("Hayward",                 -122.08, 37.65, -0.09, -0.07),
    ("Calaveras",               -121.77, 37.28,  0.22,  0.05),   # east, clear of the San Jose label
    ("Rodgers Creek",           -122.38, 38.25, -0.09,  0.07),
    ("San Gregorio",            -122.52, 37.48, -0.11, -0.07),
    ("Concord-Green Valley",    -121.98, 37.98,  0.11,  0.0),
]

def _add_fault_names(ax, proj, extent, df):
    """
    Simple fault name labels placed close to the fault trace.
    Uses a short straight line from label to fault point — no long arrows.
    """
    xmin, xmax, ymin, ymax = extent
    lat_c = (df["Latitude"].min() + df["Latitude"].max()) / 2
    names = FAULT_NAMES_SF if lat_c >= 36.5 else FAULT_NAMES_LA
    stroke = [pe.withStroke(linewidth=2.0, foreground="white")]

    for rec in names:
        name, flon, flat, dx, dy = rec
        # Skip if fault point not near extent
        if not (xmin - 0.3 <= flon <= xmax + 0.3 and ymin - 0.3 <= flat <= ymax + 0.3):
            continue
        tlon = flon + dx
        tlat = flat + dy
        # Short leader line from fault point to label
        ax.annotate(
            name,
            xy=(flon, flat),
            xytext=(tlon, tlat),
            xycoords=proj._as_mpl_transform(ax),
            textcoords=proj._as_mpl_transform(ax),
            fontsize=FS(8.5),
            fontweight="bold",
            color="#5A0000",
            ha="center",
            va="center",
            zorder=25,
            bbox=dict(boxstyle="round,pad=0.25",
                      facecolor="white", alpha=0.80,
                      edgecolor="#8B1A1A", linewidth=0.8),
            arrowprops=dict(
                arrowstyle="-",          # plain line, no arrowhead
                color="#8B1A1A",
                linewidth=0.9,
                shrinkA=4,               # gap at label end
                shrinkB=2,               # gap at fault point
            ),
        )

# ── Map base features ──────────────────────────────────────────────────
def _add_map_features(ax, proj, fault_segments,
                      draw_labels_left=True, draw_labels_bottom=True):
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),     facecolor=OCEAN_COLOR, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),      facecolor=LAND_COLOR,  zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"),     facecolor=OCEAN_COLOR,
                   edgecolor="#5D9EC5", linewidth=0.4, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"),    edgecolor="#BBBBBB",
                   linewidth=0.7, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="#333333",
                   linewidth=1.0, zorder=9)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),   edgecolor="#666666",
                   linewidth=0.9, linestyle="--", zorder=4)
    for lons_f, lats_f in fault_segments:
        ax.plot(lons_f, lats_f, color="#8B1A1A", linewidth=0.5, alpha=0.75,
                transform=proj, zorder=8)

    # Gridlines with explicit 0.5°/0.25° spacing so they always appear
    gl = ax.gridlines(draw_labels=True, linewidth=0.45,
                      color="gray", alpha=0.5, linestyle=":", zorder=10)
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = draw_labels_left
    gl.bottom_labels = draw_labels_bottom
    gl.xlocator  = mticker.MultipleLocator(0.5)
    gl.ylocator  = mticker.MultipleLocator(0.25)
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 8.5}
    gl.ylabel_style = {"size": 8.5}

# ── Colorbars ──────────────────────────────────────────────────────────
def _add_cbar(fig, ax, sc, label, orientation="horizontal"):
    cbar = fig.colorbar(sc, ax=ax, orientation=orientation,
                        fraction=0.046,
                        pad=0.04 if orientation=="horizontal" else 0.02,
                        shrink=0.85)
    cbar.set_label(label, fontsize=FS(11), fontweight="bold")
    cbar.ax.tick_params(labelsize=FS(8.5))
    return cbar

def _add_pga_cbar(fig, ax, sc, levels, im_label="SA(0.2)"):
    _, im_full = resolve_im_labels(im_label)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal",
                        fraction=0.046, pad=0.04, shrink=0.85,
                        extend="both", ticks=levels)
    tick_labels = []
    for lv in levels:
        if lv < 0.1:    tick_labels.append(f"{lv:.2f}")
        elif lv < 1.0:
            s = f"{lv:.2f}".rstrip("0").rstrip(".")
            tick_labels.append(s if s else "0")
        else:           tick_labels.append(f"{lv:g}")
    cbar.ax.set_xticklabels(tick_labels, fontsize=FS(8.5), rotation=45, ha="right")
    cbar.set_label(f"{im_full} (g)", fontsize=FS(11), fontweight="bold")
    return cbar

def _stats_box(ax, text):
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=FS(8.5),
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                      alpha=0.88, edgecolor="#777777", linewidth=0.7),
            zorder=25)

# ── Main figure builder ────────────────────────────────────────────────
def plot_hazard_map(df, rp, fault_segments, output_path,
                   pga_vmax=None, label="",
                   ab_method="contourf", cd_method="pcolormesh",
                   im_label="SA(0.2)"):
    im_short, im_full = resolve_im_labels(im_label)
    lons     = df["Longitude"].values; lats = df["Latitude"].values
    rsq      = df[f"mean_{rp}"].values
    usgs     = df[f"usgs_{rp}"].values
    diff_abs = rsq - usgs
    diff_pct = (rsq - usgs) / usgs * 100.0

    if pga_vmax is None:
        pga_vmax = np.nanpercentile(np.concatenate([rsq, usgs]), 99)
    pga_norm, pga_levels, pga_cmap = make_pga_norm(vmax=max(pga_vmax, 0.20))

    abs_lim  = np.nanpercentile(np.abs(diff_abs), 97)
    abs_norm = TwoSlopeNorm(vmin=-abs_lim, vcenter=0.0, vmax=abs_lim)
    pct_lim  = min(np.nanpercentile(np.abs(diff_pct), 97), 160.0)
    pct_norm = TwoSlopeNorm(vmin=-pct_lim, vcenter=0.0, vmax=pct_lim)

    # Extent: half-cell padding so contourf stops at data boundary
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent = [lons.min() - _dlon*0.5 - 0.10,
              lons.max() + _dlon*0.5 + 0.10,
              lats.min() - _dlat*0.5 - 0.10,
              lats.max() + _dlat*0.5 + 0.10]

    proj = ccrs.PlateCarree()

    # Size figure to the map's aspect ratio so whitespace is minimised.
    # SF maps are nearly square (lon/lat ≈ 1:1 after cos-lat scaling);
    # LA maps are wider (~1.5:1). A fixed 22" wide figure wastes huge
    # horizontal margins for SF — compute width from the data extent instead.
    lon_span = extent[1] - extent[0]
    lat_span = extent[3] - extent[2]
    cos_lat  = np.cos(np.radians((extent[2] + extent[3]) / 2))
    map_ar   = max((lon_span * cos_lat) / lat_span, 0.5)  # width/height per panel
    panel_w  = 8.5                          # target panel width (inches)
    panel_h  = min(panel_w / map_ar, 10.0)  # panel height from aspect ratio
    fig_w    = panel_w * 2 + 1.5            # 2 cols + inter-panel + margins
    fig_h    = min(panel_h * 2 + 2.5, 22.0) # 2 rows + title/legend allowance
    fig      = plt.figure(figsize=(fig_w, fig_h))
    axes     = [fig.add_subplot(2, 2, i+1, projection=proj) for i in range(4)]
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax in axes:
        ax.set_extent(extent, crs=proj)

    # ── Panel (a): RSQSim ──────────────────────────────────────────
    ax = axes[0]
    _add_map_features(ax, proj, fault_segments,
                      draw_labels_left=True, draw_labels_bottom=False)
    sc_a = _render_panel(ax, lons, lats, rsq, pga_cmap, pga_norm, proj,
                         method=ab_method, n_levels=len(pga_levels))
    _add_pga_cbar(fig, ax, sc_a, pga_levels, im_label=im_label)
    _stats_box(ax, f"Mean: {np.nanmean(rsq):.3f} g\nMax:  {np.nanmax(rsq):.3f} g\n"
                   f"N sites: {len(rsq)}")
    _add_cities(ax, proj, extent, df)
    _add_scale_bar(ax, extent, proj)
    ax.set_title(f"{im_short}\nRSQSim", fontweight="bold", fontsize=FS(12))
    ax.text(0.01, 0.01, panel_labels[0], transform=ax.transAxes,
            fontsize=FS(13), fontweight="bold", va="bottom")

    # ── Panel (b): USGS ────────────────────────────────────────────
    # Fault names on panel (a) only; repeating them on all four panels clutters the figure.
    _add_fault_names(ax, proj, extent, df)

    ax = axes[1]
    _add_map_features(ax, proj, fault_segments,
                      draw_labels_left=True, draw_labels_bottom=False)
    sc_b = _render_panel(ax, lons, lats, usgs, pga_cmap, pga_norm, proj,
                         method=ab_method, n_levels=len(pga_levels))
    _add_pga_cbar(fig, ax, sc_b, pga_levels, im_label=im_label)
    _stats_box(ax, f"Mean: {np.nanmean(usgs):.3f} g\nMax:  {np.nanmax(usgs):.3f} g\n"
                   f"N sites: {len(usgs)}")
    _add_cities(ax, proj, extent, df)
    _add_scale_bar(ax, extent, proj)
    ax.set_title(f"{im_short}\nUSGS NSHM 2023", fontweight="bold", fontsize=FS(12))
    ax.text(0.01, 0.01, panel_labels[1], transform=ax.transAxes,
            fontsize=FS(13), fontweight="bold", va="bottom")

    # ── Panel (c): Absolute difference ────────────────────────────
    ax = axes[2]
    _add_map_features(ax, proj, fault_segments,
                      draw_labels_left=True, draw_labels_bottom=True)
    sc_c = _render_panel(ax, lons, lats, diff_abs, DIFF_ABS_CMAP, abs_norm, proj,
                         method=cd_method, n_levels=25)
    cbar_c = _add_cbar(fig, ax, sc_c,
                       f"{im_short} diff. (g)   [RSQSim \u2212 USGS]",
                       orientation="horizontal")
    cbar_c.ax.axvline(0, color="black", linewidth=1.5, linestyle="--")
    _stats_box(ax, f"Mean diff: {np.nanmean(diff_abs):+.3f} g\n"
                   f"Sites below 0: {np.mean(diff_abs<0)*100:.0f}%\n"
                   f"Max |diff|: {np.nanmax(np.abs(diff_abs)):.3f} g")
    _add_cities(ax, proj, extent, df)
    _add_scale_bar(ax, extent, proj)
    ax.set_title(f"{im_short} diff.\n(RSQSim \u2212 USGS 2023)",
                 fontweight="bold", fontsize=FS(12))
    ax.text(0.01, 0.01, panel_labels[2], transform=ax.transAxes,
            fontsize=FS(13), fontweight="bold", va="bottom")

    # ── Panel (d): Percent difference ──────────────────────────────
    ax = axes[3]
    _add_map_features(ax, proj, fault_segments,
                      draw_labels_left=True, draw_labels_bottom=True)
    sc_d = _render_panel(ax, lons, lats, diff_pct, DIFF_PCT_CMAP, pct_norm, proj,
                         method=cd_method, n_levels=25)
    cbar_d = _add_cbar(fig, ax, sc_d,
                       f"{im_short} diff. (% of USGS)   [RSQSim \u2212 USGS] / USGS \u00d7 100",
                       orientation="horizontal")
    cbar_d.ax.axvline(0, color="black", linewidth=1.5, linestyle="--")
    _stats_box(ax, f"Mean: {np.nanmean(diff_pct):+.1f}%\n"
                   f"Median: {np.nanmedian(diff_pct):+.1f}%\n"
                   f"Sites < 0: {np.mean(diff_pct<0)*100:.0f}%")
    _add_cities(ax, proj, extent, df)
    _add_scale_bar(ax, extent, proj)
    ax.set_title(f"{im_short} diff. (% of USGS)\n(RSQSim \u2212 USGS 2023) / USGS \u00d7 100",
                 fontweight="bold", fontsize=FS(12))
    ax.text(0.01, 0.01, panel_labels[3], transform=ax.transAxes,
            fontsize=FS(13), fontweight="bold", va="bottom")

    if fault_segments:
        fig.legend(
            handles=[Line2D([0],[0], color="#8B1A1A", linewidth=1.5,
                            label="Quaternary Fault Traces (USGS)"),
                     Line2D([0],[0], marker="o", color="black",
                            markeredgecolor="white", markeredgewidth=0.8,
                            markersize=5, linewidth=0, label="Major cities")],
            loc="lower center", bbox_to_anchor=(0.5, 0.0),
            framealpha=0.9, fontsize=FS(10), ncol=2,
        )

    # No figure-level title: captions carry it (BSSA art guidelines).
    plt.tight_layout(rect=[0, 0.03, 1, 0.99], h_pad=1.2, w_pad=0.4)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   \u2713 Saved: {Path(output_path).name}")

# ── Entry point ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Cartopy hazard maps — USGS-style grid (4-panel per RP)")
    parser.add_argument("--data",        required=True)
    parser.add_argument("--output",      default=None)
    parser.add_argument("--no_faults",   action="store_true")
    parser.add_argument("--fault_cache", default=None)
    parser.add_argument("--region",      default=None)
    parser.add_argument("--mode",        default=None)
    parser.add_argument("--render",      default="contourf",
                        choices=["contourf","pcolormesh","contourf_all","pcolormesh_all"])
    parser.add_argument("--im",          default=None)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        logger.error(f"Data file not found: {args.data}"); sys.exit(1)

    if args.render == "contourf":
        ab_method, cd_method = "contourf",   "contourf"
    elif args.render in ("pcolormesh", "pcolormesh_all"):
        ab_method, cd_method = "pcolormesh", "pcolormesh"
    elif args.render == "contourf_all":
        ab_method, cd_method = "contourf",   "contourf"
    else:
        ab_method, cd_method = "contourf",   "contourf"

    df = pd.read_csv(args.data)

    _region_map = {'los_angeles':'Los Angeles','la':'Los Angeles',
                   'san_francisco':'San Francisco','sf':'San Francisco',
                   'full_california':'Full California','california':'Full California'}
    _mode_map   = {'sequential':'Sequential','seq':'Sequential',
                   'random':'Random','rand':'Random'}
    _im_map     = {'sa0p2':'SA(0.2)','sa02':'SA(0.2)',
                   'sa1p0':'SA(1.0)','sa10':'SA(1.0)','pga':'PGA'}
    parts      = [p.lower() for p in Path(args.data).parts]
    stem_parts = [Path(args.data).stem.lower()]
    region   = args.region or next((v for p in parts for k,v in _region_map.items() if k in p),"")
    mode     = args.mode   or next((v for p in parts for k,v in _mode_map.items()   if k in p),"")
    im_label = args.im     or next((v for p in parts+stem_parts for k,v in _im_map.items() if k in p),"SA")
    label    = f"{region}  |  {mode}" if region and mode else region or mode or ""

    im_short, im_full = resolve_im_labels(im_label)
    logger.info(f"Loaded {len(df)} sites | {label} | IM: {im_full}")

    output_dir = Path(args.output) if args.output else Path(args.data).parent/"hazard_maps_grid"
    output_dir.mkdir(parents=True, exist_ok=True)

    fault_segments = []
    if not args.no_faults:
        cache = args.fault_cache or str(output_dir/"fault_cache.geojson")
        lons = df["Longitude"].values; lats = df["Latitude"].values
        fault_segments = fetch_fault_lines(
            bbox=(lons.min()-1, lats.min()-1, lons.max()+1, lats.max()+1),
            cache_file=cache)

    all_vals = np.concatenate(
        [df[f"mean_{rp}"].values for rp in RETURN_PERIODS] +
        [df[f"usgs_{rp}"].values for rp in RETURN_PERIODS])
    shared_vmax = float(np.nanpercentile(all_vals, 99))
    logger.info(f"Shared vmax (99th pct): {shared_vmax:.3f} g")

    logger.info("\n\U0001f5fa  Generating hazard maps \u2026")
    for rp in RETURN_PERIODS:
        plot_hazard_map(df, rp, fault_segments,
                        output_dir / f"hazard_grid_{rp}.png",
                        pga_vmax=shared_vmax, label=label,
                        ab_method=ab_method, cd_method=cd_method,
                        im_label=im_label)
    logger.info(f"\n\u2705 Done.  Figures in: {output_dir}")

if __name__ == "__main__":
    main()