#!/usr/bin/env python3
"""
Cartopy Variance and Ratio Maps — USGS-STYLE GRID VERSION
(contourf / pcolormesh rendering — no scatter dots)

One publication-quality figure per return period.
Mirrors the grid rendering logic from plot_hazard_maps.py so that
variance and hazard maps have a consistent visual style.

Rendering:
  Variance panels  → contourf  (smooth fills, perceptually uniform cmap)
  Ratio panels     → pcolormesh (crisp cell-by-cell diverging colours)
  Override with --render pcolormesh_all or --render contourf_all

Usage:
    python plot_variance_maps_grid.py --data arcgis_data_sequential_SA0P2.csv
    python plot_variance_maps_grid.py --data arcgis_data_sequential_SA0P2.csv --im "SA(0.2)"
    python plot_variance_maps_grid.py --data arcgis_data_sequential_SA0P2.csv --render pcolormesh_all

Author: Victor Olawoyin  |  March 2026
"""

import os, sys, json, argparse, logging, warnings, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, BoundaryNorm
import matplotlib.patheffects as pe

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

try:
    from scipy.interpolate import griddata as _scipy_griddata
    _SCIPY = True
except ImportError:
    _SCIPY = False

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── IM label resolver ─────────────────────────────────────────────────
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
    "xtick.labelsize": FS(10), "ytick.labelsize": FS(10), "legend.fontsize": FS(10),
})

RETURN_PERIODS = ["475yr", "975yr", "2475yr"]
RP_LABELS = {
    "475yr":  "475-yr Return Period  (10% PoE in 50 yr)",
    "975yr":  "975-yr Return Period   (5% PoE in 50 yr)",
    "2475yr": "2475-yr Return Period  (2% PoE in 50 yr)",
}

# Variance colormap: white → deep red-orange (perceptually uniform)
VARIANCE_CMAP = LinearSegmentedColormap.from_list(
    "variance_pub",
    ["#FFFFFF", "#FFF3B0", "#FFD166", "#EF8C1F", "#C73E1D", "#7B1818"],
    N=256,
)

LAND_COLOR  = "#F2F2EE"
OCEAN_COLOR = "#D0E8F5"

# ── Fault fetching (same as scatter version) ──────────────────────────
CGS_UCERF3_BASE = "https://gis.conservation.ca.gov/server/rest/services/CGS/MS48_UCERF3Faults/MapServer"
SCIENCEBASE_URL = "https://www.sciencebase.gov/catalog/item/61e06729d34e8911d9fe9da9?format=json"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RSQSim-PSHA-plotter/1.0)"}

def _parse_geojson_segments(gj):
    segs = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates", [])
        if geom.get("type") == "LineString":
            arr = np.array(coords)
            if arr.ndim==2 and arr.shape[1]>=2: segs.append((arr[:,0],arr[:,1]))
        elif geom.get("type") == "MultiLineString":
            for part in coords:
                arr = np.array(part)
                if arr.ndim==2 and arr.shape[1]>=2: segs.append((arr[:,0],arr[:,1]))
    return segs

def _cgs_url(lid, bbox):
    xmin,ymin,xmax,ymax = bbox
    g = f"%7B%22xmin%22%3A{xmin}%2C%22ymin%22%3A{ymin}%2C%22xmax%22%3A{xmax}%2C%22ymax%22%3A{ymax}%7D"
    return (f"{CGS_UCERF3_BASE}/{lid}/query?where=1%3D1&outFields=*&f=geojson"
            f"&geometry={g}&geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&resultRecordCount=2000")

def _bbox_filter(segs, bbox):
    xmin,ymin,xmax,ymax = bbox
    return [(lo,la) for lo,la in segs
            if np.any((lo>=xmin)&(lo<=xmax)&(la>=ymin)&(la<=ymax))]

def fetch_fault_lines(bbox=(-125,32,-113,43), cache_file=None):
    if cache_file and Path(cache_file).exists():
        try:
            with open(cache_file) as fh: gj = json.load(fh)
            segs = _bbox_filter(_parse_geojson_segments(gj), bbox)
            logger.info(f"   Loaded {len(segs)} fault segments from cache"); return segs
        except Exception as e: logger.warning(f"   Cache unreadable: {e}")
    gj = None
    logger.info("   Trying CGS UCERF3 …")
    for lid in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(_cgs_url(lid,bbox),headers=_HEADERS),timeout=20) as r:
                c = json.loads(r.read())
            segs = _parse_geojson_segments(c)
            if segs: logger.info(f"   CGS layer {lid} → {len(segs)} ✓"); gj=c; break
        except Exception as e: logger.debug(f"   layer {lid}: {e}")
    if gj is None:
        try:
            with urllib.request.urlopen(urllib.request.Request(SCIENCEBASE_URL,headers=_HEADERS),timeout=15) as r:
                meta = json.loads(r.read())
            for f in meta.get("files",[]):
                if f.get("name","").lower().endswith(".geojson") and f.get("downloadUri"):
                    with urllib.request.urlopen(urllib.request.Request(f["downloadUri"],headers=_HEADERS),timeout=30) as r2:
                        c = json.loads(r2.read())
                    segs = _parse_geojson_segments(c)
                    if segs: logger.info(f"   ScienceBase → {len(segs)} ✓"); gj=c; break
        except Exception as e: logger.warning(f"   ScienceBase failed: {e}")
    if gj is None: logger.warning("   No fault data."); return []
    segs = _bbox_filter(_parse_geojson_segments(gj), bbox)
    if cache_file:
        try:
            with open(cache_file,"w") as fh: json.dump(gj,fh)
            logger.info(f"   Cached → {cache_file}")
        except Exception: pass
    return segs

# ── City and fault label data (matches hazard map style) ─────────────
CITIES_LA = [
    ("Los Angeles",    -118.243, 34.052,  0.04, -0.05),
    ("Long Beach",     -118.193, 33.770,  0.04, -0.05),
    ("Pasadena",       -118.144, 34.148,  0.04,  0.02),
    ("San Bernardino", -117.290, 34.108,  0.04,  0.02),
    ("Riverside",      -117.396, 33.953,  0.04, -0.05),
    ("Anaheim",        -117.915, 33.836,  0.04,  0.02),
    ("Santa Ana",      -117.868, 33.746,  0.04, -0.05),
    ("Ventura",        -119.292, 34.274, -0.09,  0.02),
    ("Palmdale",       -118.117, 34.579,  0.04,  0.02),
    ("Lancaster",      -118.137, 34.699,  0.04,  0.02),
]
CITIES_SF = [
    ("San Francisco", -122.419, 37.775,  0.04,  0.02),
    ("Oakland",       -122.271, 37.804,  0.04,  0.02),
    ("San Jose",      -121.886, 37.339,  0.04, -0.05),
    ("Berkeley",      -122.273, 37.872, -0.09,  0.02),
    ("Hayward",       -122.081, 37.669,  0.04,  0.02),
    ("Palo Alto",     -122.143, 37.441,  0.04, -0.05),
    ("Napa",          -122.285, 38.297,  0.04,  0.02),
    ("Santa Rosa",    -122.714, 38.445, -0.09,  0.02),
]

FAULT_NAMES_LA = [
    # Single label for the whole on-map trace — it's all the Mojave
    # section here (see chapter text), so a second plain "San Andreas
    # Fault" label elsewhere on the same trace reads as a second fault.
    ("San Andreas (Mojave)",    -117.669, 34.369, 0.18,  0.14),   # anchored on the trace at Wrightwood
    ("Sierra Madre",            -118.10, 34.28,  0.05,  0.07),
    ("Hollywood",               -118.38, 34.12, -0.05,  0.07),
    ("Whittier",                -117.90, 33.98,  0.25,  0.03),   # east, clear of Puente Hills / LA labels
    ("Newport-Inglewood",       -118.15, 33.82, -0.18, -0.16),   # offshore, clear of Long Beach
    ("Puente Hills",            -118.05, 34.00, -0.05, -0.17),   # below the Los Angeles city label
    ("Elsinore",                -117.68, 33.78,  0.18, -0.16),   # south-east, clear of Santa Ana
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

def _add_cities(ax, proj, extent, df):
    xmin, xmax, ymin, ymax = extent
    lat_c = (df["Latitude"].min() + df["Latitude"].max()) / 2
    cities = CITIES_SF if lat_c >= 36.5 else CITIES_LA
    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]
    for rec in cities:
        name, lon, lat, dlon, dlat = rec
        if not (xmin - 0.2 <= lon <= xmax + 0.2 and ymin - 0.2 <= lat <= ymax + 0.2):
            continue
        ax.plot(lon, lat, marker="o", markersize=5.0,
                color="white", markeredgecolor="black", markeredgewidth=1.1,
                transform=proj, zorder=22)
        ha = "right" if dlon < 0 else "left"
        ax.text(lon + dlon, lat + dlat, name,
                fontsize=FS(7.5), color="black", ha=ha, va="center",
                transform=proj, zorder=23, path_effects=stroke)

def _annotate_faults(ax, df, proj, extent):
    xmin, xmax, ymin, ymax = extent
    lat_c = (df["Latitude"].min() + df["Latitude"].max()) / 2
    names = FAULT_NAMES_SF if lat_c >= 36.5 else FAULT_NAMES_LA
    stroke = [pe.withStroke(linewidth=2.0, foreground="white")]
    for rec in names:
        name, flon, flat, dx, dy = rec
        if not (xmin - 0.3 <= flon <= xmax + 0.3 and ymin - 0.3 <= flat <= ymax + 0.3):
            continue
        tlon = flon + dx; tlat = flat + dy
        ax.annotate(
            name,
            xy=(flon, flat), xytext=(tlon, tlat),
            xycoords=proj._as_mpl_transform(ax),
            textcoords=proj._as_mpl_transform(ax),
            fontsize=FS(7.0), fontweight="bold", color="#2C0A5E",
            ha="center", va="center", zorder=25,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      alpha=0.80, edgecolor="#2C0A5E", linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color="#2C0A5E",
                            linewidth=0.9, shrinkA=4, shrinkB=2),
        )

def _map_features(ax, proj, fault_segs, left=True, bottom=True):
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),    facecolor=OCEAN_COLOR, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),     facecolor=LAND_COLOR,  zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"),    facecolor=OCEAN_COLOR, edgecolor="#5D9EC5", linewidth=0.4, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"),   edgecolor="#BBBBBB", linewidth=0.7, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),edgecolor="#333333", linewidth=1.0, zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),  edgecolor="#666666", linewidth=0.9, linestyle="--", zorder=4)
    for lo,la in fault_segs:
        ax.plot(lo, la, color="#2C0A5E", linewidth=0.5, alpha=0.75, transform=proj, zorder=8)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.4, linestyle=":")
    gl.top_labels=False; gl.right_labels=False
    gl.left_labels=left; gl.bottom_labels=bottom
    gl.xformatter=LONGITUDE_FORMATTER; gl.yformatter=LATITUDE_FORMATTER
    gl.xlabel_style={"size":9}; gl.ylabel_style={"size":9}

# ── Grid builder & renderers (ported from plot_hazard_maps.py) ────────

def _build_grid(lons, lats, values):
    """Convert 1-D site arrays to 2-D regular grid. No hazard interpolation."""
    ul = np.sort(np.unique(np.round(lons,5)))
    la = np.sort(np.unique(np.round(lats,5)))
    dlon = float(np.median(np.diff(ul))) if len(ul)>1 else 0.1
    dlat = float(np.median(np.diff(la)))  if len(la)>1 else 0.1
    GLON, GLAT = np.meshgrid(ul, la)
    GVAL = np.full(GLON.shape, np.nan)
    li = {v:i for i,v in enumerate(ul)}
    ai = {v:i for i,v in enumerate(la)}
    for lo,la_,val in zip(lons,lats,values):
        j=min(li, key=lambda k:abs(k-round(lo,5)))
        i=min(ai, key=lambda k:abs(k-round(la_,5)))
        GVAL[ai[i], li[j]] = val
    return GLON, GLAT, GVAL, dlon, dlat

def _fill_nans(GLON, GLAT, GVAL):
    """Display-only NaN fill for contourf — original data not modified."""
    mask = ~np.isnan(GVAL)
    if mask.sum() < 4: return GVAL.copy()
    if _SCIPY:
        filled = _scipy_griddata((GLON[mask],GLAT[mask]), GVAL[mask], (GLON,GLAT), method="linear")
        still = np.isnan(filled)
        if still.any():
            filled[still] = _scipy_griddata((GLON[mask],GLAT[mask]), GVAL[mask],
                                            (GLON[still],GLAT[still]), method="nearest")
    else:
        filled = GVAL.copy()
        ni,nj = np.where(np.isnan(GVAL)); vi,vj = np.where(~np.isnan(GVAL))
        for i,j in zip(ni,nj):
            nn = np.argmin((vi-i)**2+(vj-j)**2)
            filled[i,j] = GVAL[vi[nn],vj[nn]]
    return filled

def _render_pcolormesh(ax, GLON, GLAT, GVAL, dlon, dlat, cmap, norm, proj, alpha=0.88):
    le = np.concatenate([[GLON[0,0]-dlon/2], (GLON[0,:-1]+GLON[0,1:])/2, [GLON[0,-1]+dlon/2]])
    ae = np.concatenate([[GLAT[0,0]-dlat/2], (GLAT[:-1,0]+GLAT[1:,0])/2, [GLAT[-1,0]+dlat/2]])
    EL, EA = np.meshgrid(le, ae)
    return ax.pcolormesh(EL, EA, np.ma.masked_invalid(GVAL),
                         cmap=cmap, norm=norm, transform=proj,
                         zorder=6, shading="flat", rasterized=True, alpha=alpha)

def _render_contourf(ax, GLON, GLAT, GVAL, cmap, norm, proj,
                     n_levels=20, draw_lines=True, alpha=0.88):
    # Preserve original NaN mask so fill stops at data boundary (no ocean bleed)
    orig_nan = np.isnan(GVAL)
    filled = _fill_nans(GLON, GLAT, GVAL)
    filled = np.ma.masked_where(orig_nan, filled)
    levels = (np.array(norm.boundaries) if isinstance(norm, BoundaryNorm)
              else np.linspace(norm.vmin, norm.vmax, n_levels))
    sc = ax.contourf(GLON, GLAT, filled, levels=levels, cmap=cmap, norm=norm,
                     transform=proj, zorder=6, extend="both", alpha=alpha)
    if draw_lines:
        ax.contour(GLON, GLAT, filled,
                   levels=levels[::max(1, n_levels//6)],
                   colors="black", linewidths=0.35, alpha=0.30,
                   transform=proj, zorder=7)
    return sc

def _render(ax, lons, lats, values, cmap, norm, proj, method="contourf",
            n_levels=20, draw_lines=True, alpha=0.88):
    GLON, GLAT, GVAL, dlon, dlat = _build_grid(lons, lats, values)
    if method == "pcolormesh":
        return _render_pcolormesh(ax, GLON, GLAT, GVAL, dlon, dlat, cmap, norm, proj, alpha=alpha)
    return _render_contourf(ax, GLON, GLAT, GVAL, cmap, norm, proj,
                            n_levels=n_levels, draw_lines=draw_lines, alpha=alpha)

# ── Variance map (grid) ───────────────────────────────────────────────

def plot_variance_map(df, rp, fault_segs, output_path,
                      vmax_override=None, label="", im_label="SA(0.2)",
                      method="contourf"):
    """
    Single-panel variance map using contourf or pcolormesh.
    method: 'contourf' (smooth, default) or 'pcolormesh' (crisp cells)
    """
    im_short, im_full = resolve_im_labels(im_label)

    lons = df["Longitude"].values; lats = df["Latitude"].values
    variance = df[f"variance_{rp}"].values
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent = [lons.min() - _dlon*0.5 - 0.10,
              lons.max() + _dlon*0.5 + 0.10,
              lats.min() - _dlat*0.5 - 0.10,
              lats.max() + _dlat*0.5 + 0.10]

    vmax = vmax_override or np.nanpercentile(variance, 98)

    # Build discrete BoundaryNorm for variance — gives USGS-style level steps
    # Levels are log-spaced so small near-zero variance is resolved
    eps = max(np.nanpercentile(variance, 2), 1e-6)
    raw_levels = np.geomspace(eps, vmax, 14)
    levels = np.round(raw_levels, 6)
    n_intervals = len(levels) - 1
    cmap_d = VARIANCE_CMAP.resampled(n_intervals)
    norm = BoundaryNorm(boundaries=levels, ncolors=n_intervals, clip=False)
    cmap_d.set_under("#FFFFFF")
    cmap_d.set_over("#3D0000")

    var_mean = np.nanmean(variance); var_med = np.nanmedian(variance)
    mean_haz = np.nanmean(df[f"mean_{rp}"].values)
    # CoV as defined by Eq. (cov) in the chapter: s/q-bar across windows at each
    # site, averaged over sites (2026-09-24; was sqrt(mean variance)/mean hazard,
    # a study-area aggregate that did not match the definition used in the text).
    cov_pct  = 100*float(np.nanmean(np.sqrt(variance)/df[f"mean_{rp}"].values))

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10,12), subplot_kw={"projection": proj})
    ax.set_extent(extent, crs=proj)
    _map_features(ax, proj, fault_segs)

    sc = _render(ax, lons, lats, variance, cmap_d, norm, proj,
                 method=method, n_levels=len(levels), draw_lines=(method=="contourf"),
                 alpha=0.88)

    # Colorbar — USGS discrete style
    cbar = fig.colorbar(sc, ax=ax, orientation="vertical",
                        fraction=0.035, pad=0.02, shrink=0.75,
                        extend="both", ticks=levels)
    tick_labels = [f"{lv:.4f}".rstrip('0').rstrip('.') if lv < 0.01
                   else f"{lv:.4f}" for lv in levels]
    cbar.ax.set_yticklabels(tick_labels, fontsize=FS(8))
    cbar.set_label(f"Window-to-Window Variance\n[{im_full}] (g²)",
                   fontsize=FS(11), fontweight="bold")

    ax.text(0.02, 0.97,
            f"Mean Variance: {var_mean:.4f} g²\n"
            f"Median Variance: {var_med:.4f} g²\n"
            f"COV: {cov_pct:.1f}%",
            transform=ax.transAxes, fontsize=FS(9.5), verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      alpha=0.88, edgecolor="#555555", linewidth=0.8), zorder=20)

    from matplotlib.lines import Line2D
    handles = []
    if fault_segs:
        handles.append(Line2D([0],[0], color="#2C0A5E", linewidth=1.5,
                               label="Quaternary Fault Traces (USGS)"))
    ax.legend(handles=handles, loc="lower right", fontsize=FS(9), framealpha=0.9)
    _add_cities(ax, proj, extent, df)
    _annotate_faults(ax, df, proj, extent)

    # No figure-level title: captions carry it (BSSA art guidelines).
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   ✓ {output_path.name}")


# ── Ratio panel (reusable for standalone and combined figures) ────────

def _draw_ratio_panel(ax, fig, df, rp, fault_segs,
                      im_label="SA(0.2)", method="contourf", alpha=0.88,
                      left_labels=True, bottom_labels=True,
                      draw_colorbar=True):
    """Render a ratio map onto *ax* (ax must carry a PlateCarree projection).

    Set draw_colorbar=False when the caller will add a single shared colorbar.
    """
    im_short, im_full = resolve_im_labels(im_label)
    proj = ccrs.PlateCarree()

    lons = df["Longitude"].values; lats = df["Latitude"].values
    ratios = df[f"ratio_{rp}"].values
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent = [lons.min() - _dlon*0.5 - 0.10,
              lons.max() + _dlon*0.5 + 0.10,
              lats.min() - _dlat*0.5 - 0.10,
              lats.max() + _dlat*0.5 + 0.10]

    norm = TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=1.5)
    mean_r     = np.nanmean(ratios);  med_r = np.nanmedian(ratios)
    pct_below  = np.mean(ratios < 1.0) * 100
    pct_within = np.mean((ratios >= 0.8) & (ratios <= 1.2)) * 100

    ax.set_extent(extent, crs=proj)
    _map_features(ax, proj, fault_segs, left=left_labels, bottom=bottom_labels)

    sc = _render(ax, lons, lats, ratios, "RdBu_r", norm, proj,
                 method=method, n_levels=20, draw_lines=(method == "contourf"),
                 alpha=alpha)

    if draw_colorbar:
        cbar = fig.colorbar(sc, ax=ax, orientation="vertical",
                            fraction=0.035, pad=0.02, shrink=0.75)
        cbar.set_label(f"RSQSim / USGS NSHM 2023\n{im_short} Ratio",
                       fontsize=FS(10), fontweight="bold")
        cbar.ax.tick_params(labelsize=FS(9))
        for val, lw, ls in [(1.0, 2.0, "--"), (0.8, 1.0, ":"), (1.2, 1.0, ":")]:
            cbar.ax.axhline(val, color="black" if val == 1.0 else "gray",
                            linewidth=lw, linestyle=ls)

    ax.text(0.02, 0.97,
            f"Mean Ratio:   {mean_r:.3f}\n"
            f"Median Ratio: {med_r:.3f}\n"
            f"Sites < 1.0:  {pct_below:.0f}%\n"
            f"Within ±20%:  {pct_within:.0f}%\n"
            f"N > 120%:     {int((ratios > 1.2).sum())}\n"
            f"N < 80%:      {int((ratios < 0.8).sum())}",
            transform=ax.transAxes, fontsize=FS(8.5), verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      alpha=0.88, edgecolor="#555555", linewidth=0.8), zorder=20)

    _add_cities(ax, proj, extent, df)
    _annotate_faults(ax, df, proj, extent)
    ax.set_title(im_full, fontsize=FS(12), fontweight="bold", pad=8)
    return sc, extent


# ── Ratio map (grid) — single-panel ──────────────────────────────────

def plot_ratio_map(df, rp, fault_segs, output_path,
                   label="", im_label="SA(0.2)", method="contourf"):
    """Single-panel ratio map using contourf or pcolormesh."""
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10, 12), subplot_kw={"projection": proj})
    _draw_ratio_panel(ax, fig, df, rp, fault_segs, im_label,
                      method=method, alpha=0.88)

    from matplotlib.lines import Line2D
    handles = []
    if fault_segs:
        handles.append(Line2D([0],[0], color="#2C0A5E", linewidth=1.5,
                               label="Quaternary Fault Traces (USGS)"))
    ax.legend(handles=handles, loc="lower right", fontsize=FS(9), framealpha=0.9)

    # No figure-level title: captions carry it (BSSA art guidelines).
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   ✓ {output_path.name}")


# ── 1×2 SA ratio comparison figure ───────────────────────────────────

def plot_sa_ratio_comparison(df_sa02, df_sa10, rp, fault_segs, output_path,
                              label="", method="contourf"):
    """
    1×2 figure: SA(0.2) ratio map (left) | SA(1.0) ratio map (right).
    Produces one figure per return period.
    """
    proj = ccrs.PlateCarree()

    # Compute panel size from geographic aspect ratio (mirrors hazard maps logic)
    lons = df_sa02["Longitude"].values; lats = df_sa02["Latitude"].values
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent0 = [lons.min() - _dlon*0.5 - 0.10, lons.max() + _dlon*0.5 + 0.10,
               lats.min() - _dlat*0.5 - 0.10, lats.max() + _dlat*0.5 + 0.10]
    lon_span = extent0[1] - extent0[0]
    lat_span = extent0[3] - extent0[2]
    cos_lat  = np.cos(np.radians((extent0[2] + extent0[3]) / 2))
    map_ar   = max((lon_span * cos_lat) / lat_span, 0.5)
    panel_w  = 8.5
    panel_h  = min(panel_w / map_ar, 10.0)
    fig_w    = panel_w * 2 + 1.5
    fig_h    = min(panel_h + 0.8, 12.0)

    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h),
                             subplot_kw={"projection": proj})

    panels = [
        ("SA(0.2)", df_sa02, "(a)"),
        ("SA(1.0)", df_sa10, "(b)"),
    ]
    for i, (im_label, df, plabel) in enumerate(panels):
        _draw_ratio_panel(axes[i], fig, df, rp, fault_segs, im_label,
                          method=method, alpha=0.88,
                          left_labels=(i == 0), bottom_labels=True)
        axes[i].text(0.01, 0.01, plabel, transform=axes[i].transAxes,
                     fontsize=FS(13), fontweight="bold", va="bottom", zorder=30)

    from matplotlib.lines import Line2D
    legend_handles = []
    if fault_segs:
        legend_handles.append(Line2D([0],[0], color="#2C0A5E", linewidth=1.5,
                                      label="Quaternary Fault Traces (USGS)"))
    if legend_handles:
        fig.legend(handles=legend_handles, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), framealpha=0.9, fontsize=FS(10), ncol=1)

    # No figure-level title: captions carry it (BSSA art guidelines).
    bot = 0.05 if legend_handles else 0.02
    plt.tight_layout(rect=[0, bot, 1, 0.99], w_pad=0.4)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   ✓ {output_path.name}")


# ── Variance panel (reusable for seq-vs-random combined figure) ───────

def _draw_variance_panel(ax, fig, df, rp, fault_segs, norm, levels, cmap_d,
                          im_label="PGA", method="contourf",
                          left_labels=True, bottom_labels=True,
                          draw_colorbar=True):
    """Render a variance map onto *ax* using a shared norm/levels/cmap.

    Set draw_colorbar=False when the caller will add a single shared colorbar
    after all panels are drawn (seq-vs-random comparison figures).
    """
    im_short, im_full = resolve_im_labels(im_label)
    proj = ccrs.PlateCarree()

    lons = df["Longitude"].values; lats = df["Latitude"].values
    variance = df[f"variance_{rp}"].values
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent = [lons.min()-_dlon*0.5-0.10, lons.max()+_dlon*0.5+0.10,
              lats.min()-_dlat*0.5-0.10, lats.max()+_dlat*0.5+0.10]

    var_mean = np.nanmean(variance); var_med = np.nanmedian(variance)
    mean_haz = np.nanmean(df[f"mean_{rp}"].values)
    # CoV as defined by Eq. (cov) in the chapter: s/q-bar across windows at each
    # site, averaged over sites (2026-09-24; was sqrt(mean variance)/mean hazard,
    # a study-area aggregate that did not match the definition used in the text).
    cov_pct  = 100*float(np.nanmean(np.sqrt(variance)/df[f"mean_{rp}"].values))

    ax.set_extent(extent, crs=proj)
    _map_features(ax, proj, fault_segs, left=left_labels, bottom=bottom_labels)

    sc = _render(ax, lons, lats, variance, cmap_d, norm, proj,
                 method=method, n_levels=len(levels), draw_lines=(method == "contourf"),
                 alpha=0.88)

    if draw_colorbar:
        cbar = fig.colorbar(sc, ax=ax, orientation="vertical",
                            fraction=0.035, pad=0.02, shrink=0.75,
                            extend="both", ticks=levels)
        tick_labels = [f"{lv:.4f}".rstrip("0").rstrip(".") if lv < 0.01
                       else f"{lv:.4f}" for lv in levels]
        cbar.ax.set_yticklabels(tick_labels, fontsize=FS(7.5))
        cbar.set_label(f"Variance [{im_short}] (g²)", fontsize=FS(10), fontweight="bold")

    ax.text(0.02, 0.97,
            f"Mean:   {var_mean:.4f} g²\nMedian: {var_med:.4f} g²\nCOV:    {cov_pct:.1f}%",
            transform=ax.transAxes, fontsize=FS(8.5), verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      alpha=0.88, edgecolor="#555555", linewidth=0.8), zorder=20)

    _add_cities(ax, proj, extent, df)
    _annotate_faults(ax, df, proj, extent)
    return sc, extent


def _panel_figsize(df):
    """Return (fig_w, fig_h, panel_h) for a 1×2 layout based on data extent."""
    lons = df["Longitude"].values; lats = df["Latitude"].values
    ulons = np.sort(np.unique(np.round(lons, 5)))
    ulats = np.sort(np.unique(np.round(lats, 5)))
    _dlon = float(np.median(np.diff(ulons))) if len(ulons) > 1 else 0.1
    _dlat = float(np.median(np.diff(ulats))) if len(ulats) > 1 else 0.1
    extent0 = [lons.min()-_dlon*0.5-0.10, lons.max()+_dlon*0.5+0.10,
               lats.min()-_dlat*0.5-0.10, lats.max()+_dlat*0.5+0.10]
    lon_span = extent0[1] - extent0[0]
    lat_span = extent0[3] - extent0[2]
    cos_lat  = np.cos(np.radians((extent0[2] + extent0[3]) / 2))
    map_ar   = max((lon_span * cos_lat) / lat_span, 0.5)
    panel_w  = 8.5
    panel_h  = min(panel_w / map_ar, 10.0)
    return panel_w * 2 + 1.5, min(panel_h + 1.5, 14.0)


# ── Sequential vs. Random — Variance comparison (1×2) ─────────────────

def plot_seq_vs_random_variance(df_seq, df_rand, rp, fault_segs, output_path,
                                 region="", im_label="PGA", method="contourf"):
    """1×2 variance map: Sequential (left) | Random (right), single shared colorbar."""
    im_short, im_full = resolve_im_labels(im_label)
    proj = ccrs.PlateCarree()

    # Shared colorscale across both modes — vmax driven by whichever is higher
    all_var = np.concatenate([df_seq[f"variance_{rp}"].values,
                               df_rand[f"variance_{rp}"].values])
    vmax   = np.nanpercentile(all_var, 98)
    eps    = max(np.nanpercentile(all_var, 2), 1e-6)
    levels = np.round(np.geomspace(eps, vmax, 14), 6)
    n_int  = len(levels) - 1
    cmap_d = VARIANCE_CMAP.resampled(n_int)
    norm   = BoundaryNorm(boundaries=levels, ncolors=n_int, clip=False)
    cmap_d.set_under("#FFFFFF"); cmap_d.set_over("#3D0000")

    fig_w, fig_h = _panel_figsize(df_seq)
    # Leave room on the right for the single shared colorbar
    fig = plt.figure(figsize=(fig_w + 1.0, fig_h))
    gs  = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.06],
                           wspace=0.12, left=0.04, right=0.91,
                           top=0.88, bottom=0.06)
    ax_seq  = fig.add_subplot(gs[0, 0], projection=proj)
    ax_rand = fig.add_subplot(gs[0, 1], projection=proj)
    cbar_ax = fig.add_subplot(gs[0, 2])

    last_sc = None
    for i, (mode_label, df, ax, plabel) in enumerate([
            ("Sequential", df_seq, ax_seq,  "(a)"),
            ("Random",     df_rand, ax_rand, "(b)")]):
        sc, _ = _draw_variance_panel(ax, fig, df, rp, fault_segs, norm, levels, cmap_d,
                                      im_label=im_label, method=method,
                                      left_labels=(i == 0), bottom_labels=True,
                                      draw_colorbar=False)
        ax.set_title(mode_label, fontsize=FS(13), fontweight="bold", pad=8)
        ax.text(0.01, 0.01, plabel, transform=ax.transAxes,
                fontsize=FS(13), fontweight="bold", va="bottom", zorder=30)
        last_sc = sc

    # Single shared colorbar in the dedicated axes
    cbar = fig.colorbar(last_sc, cax=cbar_ax, orientation="vertical",
                        extend="both", ticks=levels)
    tick_labels = [f"{lv:.4f}".rstrip("0").rstrip(".") if lv < 0.01
                   else f"{lv:.4f}" for lv in levels]
    cbar.ax.set_yticklabels(tick_labels, fontsize=FS(7.5))
    cbar.set_label(f"Window-to-Window Variance [{im_short}] (g²)",
                   fontsize=FS(10), fontweight="bold")

    from matplotlib.lines import Line2D
    handles = ([Line2D([0],[0], color="#2C0A5E", linewidth=1.5,
                       label="Quaternary Fault Traces (USGS)")]
               if fault_segs else [])
    if handles:
        fig.legend(handles=handles, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), framealpha=0.9, fontsize=FS(10))

    # No figure-level title: captions carry it (BSSA art guidelines).
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   ✓ {output_path.name}")


# ── Sequential vs. Random — Ratio comparison (1×2) ────────────────────

def plot_seq_vs_random_ratio(df_seq, df_rand, rp, fault_segs, output_path,
                              region="", im_label="PGA", method="contourf"):
    """1×2 ratio map: Sequential (left) | Random (right), single shared colorbar."""
    im_short, im_full = resolve_im_labels(im_label)
    proj = ccrs.PlateCarree()

    fig_w, fig_h = _panel_figsize(df_seq)
    fig = plt.figure(figsize=(fig_w + 1.0, fig_h))
    gs  = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.06],
                           wspace=0.12, left=0.04, right=0.91,
                           top=0.88, bottom=0.06)
    ax_seq  = fig.add_subplot(gs[0, 0], projection=proj)
    ax_rand = fig.add_subplot(gs[0, 1], projection=proj)
    cbar_ax = fig.add_subplot(gs[0, 2])

    last_sc = None
    for i, (mode_label, df, ax, plabel) in enumerate([
            ("Sequential", df_seq, ax_seq,  "(a)"),
            ("Random",     df_rand, ax_rand, "(b)")]):
        sc, _ = _draw_ratio_panel(ax, fig, df, rp, fault_segs, im_label,
                                   method=method, alpha=0.88,
                                   left_labels=(i == 0), bottom_labels=True,
                                   draw_colorbar=False)
        ax.set_title(mode_label, fontsize=FS(13), fontweight="bold", pad=8)
        ax.text(0.01, 0.01, plabel, transform=ax.transAxes,
                fontsize=FS(13), fontweight="bold", va="bottom", zorder=30)
        last_sc = sc

    # Single shared colorbar — scale is identical for both panels (TwoSlopeNorm 0.5–1.5)
    cbar = fig.colorbar(last_sc, cax=cbar_ax, orientation="vertical")
    cbar.set_label(f"RSQSim / USGS NSHM 2023\n{im_short} Ratio",
                   fontsize=FS(10), fontweight="bold")
    cbar.ax.tick_params(labelsize=FS(9))
    for val, lw, ls in [(1.0, 2.0, "--"), (0.8, 1.0, ":"), (1.2, 1.0, ":")]:
        cbar.ax.axhline(val, color="black" if val == 1.0 else "gray",
                        linewidth=lw, linestyle=ls)

    from matplotlib.lines import Line2D
    handles = ([Line2D([0],[0], color="#2C0A5E", linewidth=1.5,
                       label="Quaternary Fault Traces (USGS)")]
               if fault_segs else [])
    if handles:
        fig.legend(handles=handles, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), framealpha=0.9, fontsize=FS(10))

    # No figure-level title: captions carry it (BSSA art guidelines).
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(output_path).with_suffix(".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"   ✓ {output_path.name}")


# ── Main ──────────────────────────────────────────────────────────────

def _infer_labels(args, data_path=None):
    _RM = {'los_angeles':'Los Angeles','la':'Los Angeles',
           'san_francisco':'San Francisco','sf':'San Francisco',
           'full_california':'Full California','california':'Full California'}
    _MM = {'sequential':'Sequential','seq':'Sequential',
           'random':'Random','rand':'Random'}
    p = data_path or args.data
    parts = [x.lower() for x in Path(p).parts] + [Path(p).stem.lower()]
    region = args.region or next((v for x in parts for k,v in _RM.items() if k in x), "")
    mode   = args.mode   or next((v for x in parts for k,v in _MM.items() if k in x), "")
    label  = f"{region}  |  {mode}" if region and mode else region or mode or ""
    im_label = args.im or Path(p).stem
    return label, im_label

def main():
    parser = argparse.ArgumentParser(
        description="Variance + ratio USGS-style grid maps for RSQSim PSHA (one figure per RP)")
    # --data is optional when --seq/--rand are provided for comparison-only mode
    parser.add_argument("--data",          default=None,
                        help="ArcGIS CSV for single-mode variance/ratio maps. "
                             "Not required when --seq and --rand are both given.")
    parser.add_argument("--output",        default=None)
    parser.add_argument("--no_faults",     action="store_true")
    parser.add_argument("--fault_cache",   default=None)
    parser.add_argument("--ratio_only",    action="store_true")
    parser.add_argument("--variance_only", action="store_true")
    parser.add_argument("--region",        default=None)
    parser.add_argument("--mode",          default=None)
    parser.add_argument("--im",            default=None,
                        help='IM label e.g. "SA(0.2)" — auto-inferred from filename')
    parser.add_argument("--render", default="contourf",
                        choices=["contourf","pcolormesh","pcolormesh_all","contourf_all"],
                        help=("contourf       — smooth variance, pcolormesh ratio [default]\n"
                              "pcolormesh     — crisp cells for both\n"
                              "contourf_all   — smooth fills for both\n"
                              "pcolormesh_all — crisp cells for both"))
    parser.add_argument("--sa02", default=None,
                        help="Path to SA(0.2) CSV — enables 1×2 SA ratio comparison figure")
    parser.add_argument("--sa10", default=None,
                        help="Path to SA(1.0) CSV — enables 1×2 SA ratio comparison figure")
    parser.add_argument("--comparison_only", action="store_true",
                        help="Skip variance and individual ratio maps; only generate SA comparison")
    parser.add_argument("--seq", default=None,
                        help="Sequential CSV — paired with --rand for seq-vs-random comparison")
    parser.add_argument("--rand", default=None,
                        help="Random CSV — paired with --seq for seq-vs-random comparison")
    parser.add_argument("--rp", default="2475yr", choices=RETURN_PERIODS,
                        help="Return period for seq-vs-random comparison (default: 2475yr)")
    args = parser.parse_args()

    # Validate: --data is required unless seq-vs-random comparison mode
    seq_rand_mode = bool(args.seq and args.rand)
    if not seq_rand_mode and not args.data:
        parser.error("--data is required unless both --seq and --rand are provided")
    if args.data and not os.path.exists(args.data):
        logger.error(f"Data file not found: {args.data}"); sys.exit(1)

    # Resolve render methods
    if args.render in ("contourf", "contourf_all"):
        var_method, rat_method = "contourf", "contourf"
    else:
        var_method, rat_method = "pcolormesh", "pcolormesh"

    if not _SCIPY and var_method == "contourf":
        logger.warning("scipy not found — contourf NaN-fill uses nearest-neighbour fallback.")

    # ── Single-data mode ────────────────────────────────────────────────
    if args.data:
        df = pd.read_csv(args.data)
        label, im_label = _infer_labels(args)
        im_short, im_full = resolve_im_labels(im_label)
        logger.info(f"Loaded {len(df)} sites | {label} | IM: {im_full}")
        logger.info(f"Rendering — variance: {var_method} | ratio: {rat_method}")

        output_dir = Path(args.output) if args.output else Path(args.data).parent / "spatial_maps_grid"
        output_dir.mkdir(parents=True, exist_ok=True)

        fault_segs = []
        if not args.no_faults:
            cache = args.fault_cache or str(output_dir / "fault_cache.geojson")
            lons = df["Longitude"].values; lats = df["Latitude"].values
            fault_segs = fetch_fault_lines(
                bbox=(lons.min()-1, lats.min()-1, lons.max()+1, lats.max()+1),
                cache_file=cache)

        shared_vmax = np.nanpercentile(
            np.concatenate([df[f"variance_{rp}"].values for rp in RETURN_PERIODS]), 98)
        logger.info(f"Shared variance vmax (98th pct): {shared_vmax:.5f} g²")

        if args.comparison_only:
            args.ratio_only = True
            args.variance_only = True

        if not args.ratio_only:
            logger.info(f"\n🗺  Variance maps ({var_method}) …")
            for rp in RETURN_PERIODS:
                plot_variance_map(df, rp, fault_segs,
                                  output_dir / f"variance_grid_{rp}.png",
                                  vmax_override=shared_vmax, label=label,
                                  im_label=im_label, method=var_method)

        if not args.variance_only:
            logger.info(f"\n🗺  Ratio maps ({rat_method}) …")
            for rp in RETURN_PERIODS:
                plot_ratio_map(df, rp, fault_segs,
                               output_dir / f"ratio_grid_{rp}.png",
                               label=label, im_label=im_label, method=rat_method)

        if args.sa02 and args.sa10:
            for p, flag in [(args.sa02, "--sa02"), (args.sa10, "--sa10")]:
                if not os.path.exists(p):
                    logger.error(f"File not found ({flag}): {p}"); sys.exit(1)
            df_sa02 = pd.read_csv(args.sa02)
            df_sa10 = pd.read_csv(args.sa10)
            logger.info(f"\n🗺  SA ratio comparison figures ({rat_method}) …")
            for rp in RETURN_PERIODS:
                plot_sa_ratio_comparison(
                    df_sa02, df_sa10, rp, fault_segs,
                    output_dir / f"sa_ratio_comparison_{rp}.png",
                    label=label, method=rat_method)

    # ── Seq-vs-random comparison mode ──────────────────────────────────
    if seq_rand_mode:
        for p, flag in [(args.seq, "--seq"), (args.rand, "--rand")]:
            if not os.path.exists(p):
                logger.error(f"File not found ({flag}): {p}"); sys.exit(1)
        df_seq  = pd.read_csv(args.seq)
        df_rand = pd.read_csv(args.rand)
        rp_cmp  = args.rp

        _, im_label = _infer_labels(args, data_path=args.seq)
        _RM = {'los_angeles':'Los Angeles','la':'Los Angeles',
               'san_francisco':'San Francisco','sf':'San Francisco',
               'full_california':'Full California','california':'Full California'}
        parts_seq = [x.lower() for x in Path(args.seq).parts]
        region_label = args.region or next(
            (v for x in parts_seq for k,v in _RM.items() if k in x), "")

        output_dir = Path(args.output) if args.output else Path(args.seq).parent / "seq_vs_random"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Fault segments from seq CSV bounding box
        fault_segs = []
        if not args.no_faults:
            cache = args.fault_cache or str(output_dir / "fault_cache.geojson")
            lons = df_seq["Longitude"].values; lats = df_seq["Latitude"].values
            fault_segs = fetch_fault_lines(
                bbox=(lons.min()-1, lats.min()-1, lons.max()+1, lats.max()+1),
                cache_file=cache)

        logger.info(f"\n🗺  Sequential vs. Random comparison figures "
                    f"({rp_cmp}, {var_method}/{rat_method}) …")
        plot_seq_vs_random_variance(
            df_seq, df_rand, rp_cmp, fault_segs,
            output_dir / f"seq_vs_random_variance_{rp_cmp}.png",
            region=region_label, im_label=im_label, method=var_method)
        plot_seq_vs_random_ratio(
            df_seq, df_rand, rp_cmp, fault_segs,
            output_dir / f"seq_vs_random_ratio_{rp_cmp}.png",
            region=region_label, im_label=im_label, method=rat_method)

    logger.info(f"\n✅ Done.  Figures in: {output_dir}")

if __name__ == "__main__":
    main()