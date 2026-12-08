#!/usr/bin/env python3
"""
Publication-Quality Plotting for RSQSim PSHA Results

NOTE: Variance spatial maps and PGA/SA hazard maps are handled by dedicated scripts:
  - Variance maps  → plot_variance_maps.py
  - Hazard maps    → plot_hazard_maps.py

Usage:
    python plot_results_publication.py --data arcgis_data_sequential_SA0P2.csv
    python plot_results_publication.py --data arcgis_data_sequential_SA0P2.csv --im "SA(0.2)"

Author: Victor Olawoyin
Date: March 2026
"""

import os
import sys
import re
import csv
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# ── IM label resolver ──────────────────────────────────────────────────
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
try:
    from im_utils import resolve_im_labels
except ImportError:
    def resolve_im_labels(token):
        _IM = {
            'pga':('PGA','Peak Ground Acceleration (PGA)'),
            'sa0p2':('SA(0.2)','Spectral Acceleration SA(0.2s)'),
            'sa02':('SA(0.2)','Spectral Acceleration SA(0.2s)'),
            'sa1p0':('SA(1.0)','Spectral Acceleration SA(1.0s)'),
            'sa10':('SA(1.0)','Spectral Acceleration SA(1.0s)'),
            'sa0p3':('SA(0.3)','Spectral Acceleration SA(0.3s)'),
            'sa0p5':('SA(0.5)','Spectral Acceleration SA(0.5s)'),
            'sa2p0':('SA(2.0)','Spectral Acceleration SA(2.0s)'),
            'sa3p0':('SA(3.0)','Spectral Acceleration SA(3.0s)'),
        }
        key = (token or '').lower().replace('(','').replace(')','').replace('.','p')
        for k,v in _IM.items():
            if k in key: return v
        return (token, token)
logger = logging.getLogger(__name__)

# ── Locator-map support (optional — degrades gracefully if unavailable) ─
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.ticker as mticker
    import matplotlib.patheffects as pe
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    from plot_study_area import (
        fetch_fault_lines, _label_faults, _add_fancy_frame,
        REGIONS as _STUDY_REGIONS,
    )
    _LOCATOR_MAP_AVAILABLE = True
except ImportError:
    _LOCATOR_MAP_AVAILABLE = False


def _fmt_lon(lon, nd=3):
    """Sign-aware longitude label, e.g. -118.2 -> '118.200°W'."""
    return f'{abs(lon):.{nd}f}°{"W" if lon < 0 else "E"}'

COLORS = {
    'rsqsim':      '#2E86AB',
    'usgs':        '#A23B72',
    'grid':        '#E0E0E0',
    'accent':      '#F18F01',
    'variance':    '#C73E1D',
    'ratio_low':   '#4ECDC4',
    'ratio_high':  '#FF6B6B',
    'ratio_match': '#95E1D3',
}

# ── Figure font scaling (Orig 1, 2026-09-24) ──────────────────────────────
# One knob for every text size in this script: the rcParams sizes and each
# hard-coded size, written as FS(<original size>). Set FONT_SCALE = 1.0 to
# restore the pre-2026-09-24 sizes exactly.
FONT_SCALE = 1.3


def FS(size):
    """Scale a font size by FONT_SCALE."""
    return size * FONT_SCALE


PLOT_PARAMS = {
    'figure.dpi':      300,
    'savefig.dpi':     300,
    'font.size':        FS(11),
    'axes.labelsize':   FS(12),
    'axes.titlesize':   FS(13),
    'xtick.labelsize':  FS(10),
    'ytick.labelsize':  FS(10),
    'legend.fontsize':  FS(10),
    'lines.linewidth':   2.5,
    'lines.markersize':  6,
    'grid.alpha':        0.3,
}
plt.rcParams.update(PLOT_PARAMS)

RP_ANNUAL_PROB = {
    '475yr':  1.0 / 475,
    '975yr':  1.0 / 975,
    '2475yr': 1.0 / 2475,
}

# ── Named sites for Figure 15 style hazard curves ────────────────────
# Keys match self.region (resolved from data file path).
# (city_display_name, lat, lon) — snapped to nearest grid point at runtime.
# city_key used in filenames = city_display_name.replace(' ', '')
# RSQSim hazard curves are only defined above the minimum ground motion kept by the
# hazard code (new_Ran.py: "Minimum ground motion threshold: 0.05g"). Below it every
# retained value exceeds the level, so the curve is flat by construction; don't draw it.
RSQSIM_GM_FLOOR = 0.05

HAZARD_CURVE_SITES = {
    'Los Angeles': [
        ('San Bernardino', 34.115, -117.300),   # near San Andreas — highest hazard
        ('Pasadena',       34.115, -118.100),   # mid-range, SGF influence
        ('Downtown LA',    34.015, -118.200),   # urban centre
        ('Long Beach',     33.815, -118.200),   # coastal / southern basin
        ('Victorville',    34.515, -117.300),   # beyond San Gabriel Mtns — lowest
    ],
    'San Francisco': [
        ('Hayward',        37.700, -122.100),   # on Hayward fault — highest
        ('Gilroy',         37.000, -121.600),   # Calaveras / San Andreas proximity
        ('Berkeley',       37.900, -122.300),   # East Bay, moderate
        ('San Francisco',  37.800, -122.400),   # city centre
        ('Stockton',       38.000, -121.300),   # central valley — lowest
    ],
    # Full-California: representative selection from both sub-regions
    'Full California': [
        ('Hayward',        37.700, -122.100),
        ('Berkeley',       37.900, -122.300),
        ('San Bernardino', 34.115, -117.300),
        ('Pasadena',       34.115, -118.100),
        ('Victorville',    34.515, -117.300),
    ],
}

# Map self.im_label → NSHM 2023 zip folder name / USGS API IMT code.
# Includes both the display form ('SA(0.2)') and the raw --im argument
# form ('SA0P2') so the lookup works regardless of how the IM was passed.
IM_TO_NSHM_KEY = {
    'PGA':     'PGA',
    'SA(0.2)': 'SA0P2',   'SA0P2': 'SA0P2',
    'SA(1.0)': 'SA1P0',   'SA1P0': 'SA1P0',
}


# ── Hazard .txt parsing (unchanged) ──────────────────────────────────

def parse_hazard_txt_file(txt_path):
    sites = {}
    current_lat = current_lon = None
    gm_values = rate_values = None

    with open(txt_path, 'r') as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('Site Location:'):
                if current_lat is not None and gm_values is not None:
                    _flush_site(sites, current_lat, current_lon, gm_values, rate_values)
                gm_values = rate_values = None
                m = re.search(r'([-\d.]+)N,\s*([-\d.]+)E', line)
                if m:
                    current_lat = float(m.group(1))
                    current_lon = float(m.group(2))
                else:
                    current_lat = current_lon = None
            elif line.startswith('Ground_motion_values'):
                gm_values = np.array([float(x) for x in line.split()[1:]])
            elif line.startswith('Annualized_rates'):
                rate_values = np.array([float(x) for x in line.split()[1:]])

    if current_lat is not None and gm_values is not None:
        _flush_site(sites, current_lat, current_lon, gm_values, rate_values)

    logger.info(f"   Parsed {len(sites)} sites from {txt_path.name}")
    return sites


def _flush_site(sites, lat, lon, gm_values, rate_values):
    if lat is None or lon is None or gm_values is None or rate_values is None:
        return
    if len(gm_values) != len(rate_values):
        return
    mask = (gm_values > 0) & (rate_values > 0) & \
           np.isfinite(gm_values) & np.isfinite(rate_values)
    gm_clean   = gm_values[mask]
    rate_clean = rate_values[mask]
    if len(gm_clean) < 2:
        return
    trim = gm_clean <= 2.0
    if not np.any(trim):
        return
    sites[(lat, lon)] = {
        'ground_motions': gm_clean[trim],
        'annual_rates':   rate_clean[trim],
    }


def load_all_txt_hazard(hazard_dir, max_windows=None):
    """
    Fix 2: Load all window .txt files, compute mean AND std of annual rates
    at each of the 40 GM bins across windows.

    Returns a dict keyed by (lat, lon) with:
      'ground_motions' : 1-D array of GM thresholds (g)
      'annual_rates'   : mean annual rate of exceedance λ across windows
      'std_rates'      : std dev of λ across windows (full-curve ±1σ)
      'n_windows'      : number of windows that contributed to this site

    max_windows : int or None
        Cap the number of hazard .txt files used (sorted alphabetically).
        Pass max_windows=14 for sequential mode to exclude the partial 15th
        window (~14.5 ky of a 50-ky window) that inflates ±1σ by ~73 %.
    """
    all_txt = sorted(hazard_dir.glob('*.txt'))
    if not all_txt:
        all_txt = sorted(hazard_dir.glob('**/*.txt'))
    if not all_txt:
        logger.warning(f"No .txt files found under {hazard_dir}")
        return {}

    txt_files = [f for f in all_txt if not f.name.startswith('window_metadata')]
    n_skipped = len(all_txt) - len(txt_files)

    if max_windows is not None and len(txt_files) > max_windows:
        n_dropped = len(txt_files) - max_windows
        logger.info(f"   max_windows={max_windows}: dropping {n_dropped} trailing "
                    f"file(s) (partial window exclusion)")
        txt_files = txt_files[:max_windows]

    logger.info(f"   Found {len(all_txt)} .txt files ({len(txt_files)} hazard used, "
                f"{n_skipped} metadata skipped)")
    if not txt_files:
        return {}

    # per_window_rates[site_key] = list of 1-D rate arrays (one per window)
    per_window_rates = {}
    gm_grid_ref = {}

    for txt_file in txt_files:
        window_sites = parse_hazard_txt_file(txt_file)
        for (lat, lon), data in window_sites.items():
            key = (round(lat, 4), round(lon, 4))
            if key not in per_window_rates:
                per_window_rates[key] = []
                gm_grid_ref[key] = data['ground_motions']
            ref_gm = gm_grid_ref[key]
            try:
                # Interpolate this window's rates onto the reference GM grid.
                # Bins outside the window's range get 0.0 (no observed events).
                interp_rates = np.interp(
                    np.log(ref_gm), np.log(data['ground_motions']),
                    data['annual_rates'], left=0.0, right=0.0)
                per_window_rates[key].append(interp_rates)
            except Exception:
                pass

    averaged = {}
    for key, rate_list in per_window_rates.items():
        if not rate_list:
            continue
        rate_array = np.array(rate_list)           # shape (n_windows, n_gm_bins)
        mean_rates = np.mean(rate_array, axis=0)
        std_rates  = np.std(rate_array, axis=0)    # full-curve ±1σ across windows
        gm = gm_grid_ref[key]
        # Retain only GM bins where the mean rate is positive
        mask = mean_rates > 0
        if np.any(mask):
            averaged[key] = {
                'ground_motions': gm[mask],
                'annual_rates':   mean_rates[mask],
                'std_rates':      std_rates[mask],
                'n_windows':      len(rate_list),
            }

    logger.info(f"   Mean ± std curves computed for {len(averaged)} unique sites "
                f"({len(txt_files)} windows loaded)")
    return averaged


def smooth_curve_from_anchors(rsqsim_vals, usgs_vals, annual_probs, n_interp=200):
    gm_range = np.logspace(np.log10(0.01), np.log10(2.0), n_interp)
    log_prob = np.log(annual_probs)

    def interp_curve(gm_pts, log_prob_pts):
        log_gm = np.log(gm_pts)
        coeffs = np.polyfit(log_gm, log_prob_pts, 2)
        return np.exp(np.polyval(coeffs, np.log(gm_range)))

    rsqsim_dense = np.clip(interp_curve(rsqsim_vals, log_prob), 1e-6, 1.0)
    usgs_dense   = np.clip(interp_curve(usgs_vals,   log_prob), 1e-6, 1.0)
    return gm_range, rsqsim_dense, usgs_dense


# ── Fix 3: USGS NSHM 2023 full hazard curve via API ──────────────────

def fetch_usgs_hazard_curve(lat, lon, imt='PGA', vs30=760, cache_dir=None):
    """
    Fetch the full USGS NSHM 2023 hazard curve for a site from the
    USGS Unified Hazard Tool web service.

    URL pattern:
      https://earthquake.usgs.gov/nshmp-haz-ws/hazard/E2023/COUS/{imt}/{lat}/{lon}/{vs30}

    The API returns probabilities of exceedance in 50 years (PoE-50yr).
    These are converted to annual rates: λ = −ln(1 − poe) / 50.

    Results are cached to a CSV file so subsequent calls skip the network.
    Falls back to (None, None) on any failure; callers should then use the
    anchor-based polynomial interpolation as a substitute.

    Returns
    -------
    gm_values : np.ndarray or None
        Intensity measure levels in g.
    annual_rates : np.ndarray or None
        Corresponding annual rates of exceedance λ (yr⁻¹).
    """
    import urllib.request
    import json

    # Edition E2014B is the most recent model on the nshmp-haz-ws endpoint.
    # URL order: edition/region/{lon}/{lat}/{imt}/{vs30}  (lon before lat).
    EDITION = 'E2014B'

    # ── Build cache path ──────────────────────────────────────────────
    cache_file = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_lat = f"{lat:.4f}".replace('-', 'm')
        safe_lon = f"{lon:.4f}".replace('-', 'm')
        cache_file = (cache_dir /
                      f"usgs_{EDITION}_{imt}_{safe_lat}_{safe_lon}_vs30{vs30}.csv")

    # ── Check cache ───────────────────────────────────────────────────
    if cache_file is not None and cache_file.exists():
        try:
            df_c = pd.read_csv(cache_file)
            gm   = df_c['iml_g'].values.astype(float)
            ar   = df_c['annual_rate'].values.astype(float)
            ok   = (gm > 0) & (ar > 0) & np.isfinite(gm) & np.isfinite(ar)
            if ok.sum() >= 2:
                logger.info(f"   USGS cache hit: {cache_file.name}")
                return gm[ok], ar[ok]
        except Exception as e:
            logger.warning(f"   Cache read failed ({cache_file.name}): {e}")

    # ── Fetch from API ────────────────────────────────────────────────
    # Correct order: .../hazard/{edition}/{region}/{lon}/{lat}/{imt}/{vs30}
    url = (f"https://earthquake.usgs.gov/nshmp-haz-ws/hazard/"
           f"{EDITION}/COUS/{lon:.4f}/{lat:.4f}/{imt}/{vs30}")
    logger.info(f"   Fetching USGS NSHM 2014 curve: {url}")

    try:
        req = urllib.request.Request(
            url, headers={'User-Agent': 'RSQSim-PSHA-plotter/1.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read())
    except Exception as e:
        logger.warning(f"   USGS API fetch failed ({lat:.3f}, {lon:.3f}): {e}")
        return None, None

    if payload.get('status') != 'success':
        logger.warning(f"   USGS API error: {payload.get('message', 'unknown')}")
        return None, None

    # ── Parse JSON: response[0].metadata.xvalues + data[?].yvalues ───
    # ylabel = "Annual Frequency of Exceedence" — values are already λ (yr⁻¹).
    iml_arr = annual_rates = None
    try:
        resp0   = payload['response'][0]
        iml_arr = np.array(resp0['metadata']['xvalues'], dtype=float)
        # Find the "Total" component; fall back to first component
        yvals = None
        for comp in resp0['data']:
            if comp.get('component', '').lower() == 'total':
                yvals = comp['yvalues']
                break
        if yvals is None:
            yvals = resp0['data'][0]['yvalues']
        annual_rates = np.array(yvals, dtype=float)
    except Exception as e:
        logger.warning(f"   Could not parse USGS JSON for ({lat:.3f}, {lon:.3f}): {e}")
        return None, None

    ok = (iml_arr > 0) & (annual_rates > 0) & np.isfinite(annual_rates)
    iml_arr      = iml_arr[ok]
    annual_rates = annual_rates[ok]

    if len(iml_arr) < 2:
        logger.warning(f"   USGS curve < 2 valid points for ({lat:.3f}, {lon:.3f})")
        return None, None

    # ── Cache result ──────────────────────────────────────────────────
    if cache_file is not None:
        try:
            pd.DataFrame({'iml_g': iml_arr, 'annual_rate': annual_rates}).to_csv(
                cache_file, index=False)
            logger.info(f"   USGS curve cached → {cache_file.name}")
        except Exception as e:
            logger.warning(f"   Cache write failed: {e}")

    return iml_arr, annual_rates


# ── Main plotter ──────────────────────────────────────────────────────

class PublicationPlotter:

    def __init__(self, data_file, output_dir=None, hazard_dir=None,
                 region=None, mode=None, im_label=None, fault_cache=None):
        self.data_file = Path(data_file)
        self.fault_cache = fault_cache
        self.df = pd.read_csv(data_file)
        self.return_periods = ['475yr', '975yr', '2475yr']
        self.rp_labels = {
            '475yr':  '475 yr (10% in 50yr)',
            '975yr':  '975 yr (5% in 50yr)',
            '2475yr': '2475 yr (2% in 50yr)',
        }

        # ── Region / mode inference ───────────────────────────
        _region_map = {
            'los_angeles': 'Los Angeles', 'la': 'Los Angeles',
            'san_francisco': 'San Francisco', 'sf': 'San Francisco',
            'full_california': 'Full California', 'california': 'Full California',
        }
        _mode_map = {
            'sequential': 'Sequential', 'seq': 'Sequential',
            'random': 'Random', 'rand': 'Random',
        }
        _im_map = {
            'sa0p2': 'SA(0.2)', 'sa02': 'SA(0.2)',
            'sa1p0': 'SA(1.0)', 'sa10': 'SA(1.0)',
            'pga':   'PGA',
        }
        parts = [p.lower() for p in self.data_file.parts]
        stem  = self.data_file.stem.lower()

        # Directory segments must match a map key EXACTLY, not as a
        # substring — 'la' (the short region alias) is a substring of
        # e.g. a home directory like ".../clara/...", so naive
        # `k in p` containment silently mislabels every region as
        # "Los Angeles" once the data path is absolute. Only the
        # filename stem (which legitimately embeds short tokens, e.g.
        # "arcgis_data_sequential_PGA") is checked by substring, and
        # only for mode/IM, whose map keys aren't short enough to
        # collide with arbitrary path text the way 'la'/'sf' do.
        def _infer(exact_map, stem_fallback=False):
            for p in parts:
                if p in exact_map:
                    return exact_map[p]
            if stem_fallback:
                for k, v in exact_map.items():
                    if k in stem:
                        return v
            return None

        self.region   = region   or _infer(_region_map)            or 'Unknown Region'
        self.mode     = mode     or _infer(_mode_map, True)         or 'Unknown Mode'
        # ── IM label: never default to "PGA" unless data file confirms it ─
        self.im_label = im_label or _infer(_im_map, True)           or 'SA'

        self.label = f"{self.region}  |  {self.mode}"

        self.output_dir = (Path(output_dir) if output_dir
                           else self.data_file.parent / 'publication_figures')
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.smooth_curves = {}
        if hazard_dir:
            hdir = Path(hazard_dir)
            if hdir.exists():
                logger.info(f"Loading smooth hazard curves from {hdir}")
                # Cap at 14 complete windows for sequential mode — the 15th window
                # is a ~14.5-ky partial that inflates ±1σ by ~73% (see dissertation §3.x).
                _max_w = 14 if self.mode.lower() == 'sequential' else None
                self.smooth_curves = load_all_txt_hazard(hdir, max_windows=_max_w)
            else:
                logger.warning(f"hazard_dir not found: {hdir}")

        # Resolve two-level IM labels
        self.im_short, self.im_full = resolve_im_labels(self.im_label)

        logger.info(f"Loaded {len(self.df)} sites | {self.label} | "
                    f"IM: {self.im_full} | output → {self.output_dir}")

    def create_all_figures(self):
        logger.info("\n🎨 Creating publication figures...")
        self.create_ratio_maps()
        self.create_hazard_curves_fig15()
        self.create_summary_figure()
        logger.info(f"\n✅ All figures saved to: {self.output_dir}")
        logger.info(
            "\n💡 Reminder: run plot_variance_maps.py and plot_hazard_maps.py "
            "for cartopy-based spatial maps with fault lines and shorelines."
        )

    # ── Figure 1: Comparison scatter ─────────────────────────────────

    def create_comparison_scatter(self):
        all_vals = np.concatenate([
            self.df[f'mean_{rp}'].values for rp in self.return_periods
        ] + [
            self.df[f'usgs_{rp}'].values for rp in self.return_periods
        ])
        global_max = np.nanpercentile(all_vals, 99) * 1.08

        fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
        panel_labels = ['(a)', '(b)', '(c)']

        for idx, rp in enumerate(self.return_periods):
            ax = axes[idx]
            rsqsim = self.df[f'mean_{rp}'].values
            usgs   = self.df[f'usgs_{rp}'].values
            ratio  = rsqsim / usgs
            below = ratio < 0.8
            above = ratio > 1.2
            match = ~below & ~above

            x_band = np.linspace(0, global_max, 200)
            ax.fill_between(x_band, x_band * 0.8, x_band * 1.2,
                            alpha=0.10, color='#95E1D3', label='±20% band', zorder=1)

            scatter_kw = dict(edgecolors='white', linewidths=0.4, zorder=3)
            ax.scatter(usgs[below], rsqsim[below], c='#2196A6', s=38, alpha=0.80,
                       label='RSQSim < 80% USGS', **scatter_kw)
            ax.scatter(usgs[match], rsqsim[match], c='#52C0A0', s=38, alpha=0.80,
                       label='Within ±20%', **scatter_kw)
            ax.scatter(usgs[above], rsqsim[above], c='#E63946', s=55, alpha=0.95,
                       edgecolors='white', linewidths=0.7, zorder=4,
                       label='RSQSim > 120% USGS')

            ax.plot([0, global_max], [0, global_max], 'k-', linewidth=1.8,
                    label='1:1 line', zorder=5)
            ax.plot([0, global_max], [0, global_max * 0.8], color='#555555',
                    linewidth=1.0, linestyle='--', alpha=0.6, zorder=4)
            ax.plot([0, global_max], [0, global_max * 1.2], color='#555555',
                    linewidth=1.0, linestyle='--', alpha=0.6, zorder=4, label='±20%')

            mean_ratio = np.nanmean(ratio)
            med_ratio  = np.nanmedian(ratio)
            ax.text(0.04, 0.97,
                    f'Mean ratio:    {mean_ratio:.2f}\n'
                    f'Median ratio:  {med_ratio:.2f}\n'
                    f'Within ±20%:  {(match.sum()/len(ratio)*100):.0f}%\n'
                    f'N > 120%:      {above.sum()}\n'
                    f'N < 80%:       {below.sum()}',
                    transform=ax.transAxes, fontsize=FS(9.5), verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.45', facecolor='white',
                              alpha=0.90, edgecolor='#888888', linewidth=0.8),
                    zorder=10)

            ax.text(0.97, 0.03, panel_labels[idx], transform=ax.transAxes,
                    fontsize=FS(13), fontweight='bold', ha='right', va='bottom', zorder=10)
            ax.set_xlim(0, global_max); ax.set_ylim(0, global_max)
            ax.set_aspect('equal', adjustable='box')
            # ── IM-aware axis labels ───────────────────────────────
            ax.set_xlabel(f'USGS NSHM 2023 {self.im_short} (g)',
                          fontweight='bold', fontsize=FS(11))
            ax.set_ylabel(f'RSQSim Mean {self.im_short} (g)',
                          fontweight='bold', fontsize=FS(11))
            ax.set_title(self.rp_labels[rp], fontweight='bold', fontsize=FS(12))
            ax.grid(True, alpha=0.25, linestyle=':', zorder=0)
            if idx == 0:
                ax.legend(loc='lower right', framealpha=0.92, fontsize=FS(9))

        # ── IM-aware suptitle ──────────────────────────────────────
        fig.suptitle(
            f'RSQSim vs USGS NSHM 2023 — {self.im_full} Comparison\n{self.label}',
            fontsize=FS(14), fontweight='bold')
        plt.tight_layout()
        out = self.output_dir / 'comparison_scatter_publication.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f"   ✓ Comparison scatter: {out.name}")

    # ── Figure 2: Ratio spatial maps ─────────────────────────────────

    def create_ratio_maps(self):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for idx, rp in enumerate(self.return_periods):
            ax = axes[idx]
            lons   = self.df['Longitude'].values
            lats   = self.df['Latitude'].values
            ratios = self.df[f'ratio_{rp}'].values
            sc = ax.scatter(lons, lats, c=ratios, s=50, cmap='RdBu_r',
                            vmin=0.5, vmax=1.5, edgecolors='black',
                            linewidth=0.5, zorder=3)
            cbar = plt.colorbar(sc, ax=ax, orientation='horizontal',
                                pad=0.08, fraction=0.046)
            # ── IM-aware colorbar label ─────────────────────────────
            cbar.set_label(f'RSQSim / USGS {self.im_short} Ratio',
                           fontweight='bold')
            cbar.ax.axvline(1.0, color='black', linewidth=2, linestyle='--')
            mean_ratio = ratios.mean()
            pct_below  = (ratios < 1.0).mean() * 100
            ax.text(0.02, 0.98,
                    f'Mean Ratio: {mean_ratio:.2f}\nSites < 1.0: {pct_below:.0f}%',
                    transform=ax.transAxes, fontsize=FS(9), verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            ax.set_xlabel('Longitude', fontweight='bold')
            ax.set_ylabel('Latitude',  fontweight='bold')
            ax.set_title(self.rp_labels[rp], fontweight='bold')
            ax.grid(True, alpha=0.3, zorder=0)
            ax.set_aspect('equal', adjustable='box')

        fig.suptitle(
            f'RSQSim / USGS NSHM 2023 — {self.im_full} Ratio Maps\n{self.label}',
            fontsize=FS(14), fontweight='bold')
        plt.tight_layout()
        out = self.output_dir / 'ratio_spatial_maps_publication.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f"   ✓ Ratio maps: {out.name}")

    # ── Figure 3: Sigma histograms ────────────────────────────────────

    def create_sigma_histograms(self):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for idx, rp in enumerate(self.return_periods):
            ax = axes[idx]
            sigma_dist  = self.df[f'usgs_sigma_{rp}'].values
            sigma_clean = sigma_dist[(sigma_dist > -3) & (sigma_dist < 10)]
            ax.hist(sigma_clean, bins=30, color=COLORS['rsqsim'],
                    alpha=0.7, edgecolor='black', linewidth=0.8)
            for v, c, ls, lbl in [
                (0,  'black',  '--', 'RSQSim Mean'),
                (1,  'red',    ':',  '±1σ'), (-1, 'red',    ':', None),
                (2,  'orange', ':',  '±2σ'), (-2, 'orange', ':', None),
            ]:
                ax.axvline(v, color=c, linewidth=1.5, linestyle=ls,
                           label=lbl, zorder=10)
            w1 = np.sum((sigma_dist >= -1) & (sigma_dist <= 1)) / len(sigma_dist) * 100
            w2 = np.sum((sigma_dist >= -2) & (sigma_dist <= 2)) / len(sigma_dist) * 100
            ax.text(0.98, 0.98,
                    f'Within ±1σ: {w1:.1f}%\nWithin ±2σ: {w2:.1f}%',
                    transform=ax.transAxes, fontsize=FS(10),
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            ax.set_xlabel(
                f'Sigma Distance (USGS − RSQSim Mean) / Std Dev  [{self.im_short}]',
                fontweight='bold')
            ax.set_ylabel('Number of Sites', fontweight='bold')
            ax.set_title(self.rp_labels[rp], fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            if idx == 0:
                ax.legend(loc='upper left', framealpha=0.9)

        fig.suptitle(
            f'RSQSim vs USGS NSHM 2023 — {self.im_full} Sigma Distance Histograms\n{self.label}',
            fontsize=FS(14), fontweight='bold')
        plt.tight_layout()
        out = self.output_dir / 'sigma_histogram_publication.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f"   ✓ Sigma histograms: {out.name}")

    # ── Figure 4: Hazard curves ───────────────────────────────────────

    def create_hazard_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        high_row = self.df.loc[self.df['mean_475yr'].idxmax()]
        med_idx  = (self.df['mean_475yr'] - self.df['mean_475yr'].median()).abs().idxmin()
        med_row  = self.df.loc[med_idx]
        low_pool = self.df[self.df['mean_475yr'] > self.df['mean_475yr'].quantile(0.10)]
        low_row  = low_pool.loc[low_pool['mean_475yr'].idxmin()]
        sample_sites = [
            ('High Hazard Site',   high_row),
            ('Median Hazard Site', med_row),
            ('Low Hazard Site',    low_row),
        ]
        annual_probs = [RP_ANNUAL_PROB[rp] for rp in self.return_periods]

        for idx, (site_label, row) in enumerate(sample_sites):
            ax = axes[idx]
            lat = float(row['Latitude']); lon = float(row['Longitude'])
            rsqsim_anchors = [float(row[f'mean_{rp}']) for rp in self.return_periods]
            usgs_anchors   = [float(row[f'usgs_{rp}']) for rp in self.return_periods]
            std_anchors    = [float(row[f'std_{rp}'])  for rp in self.return_periods]

            txt_key = (round(lat, 4), round(lon, 4))
            use_txt = txt_key in self.smooth_curves

            if use_txt:
                txt_data  = self.smooth_curves[txt_key]
                gm_dense  = txt_data['ground_motions']
                rsq_dense = txt_data['annual_rates']
                _, _, usgs_dense = smooth_curve_from_anchors(
                    rsqsim_anchors, usgs_anchors, annual_probs)
                gm_usgs = np.logspace(np.log10(0.01), np.log10(2.0), 200)
            else:
                gm_dense, rsq_dense, usgs_dense = smooth_curve_from_anchors(
                    rsqsim_anchors, usgs_anchors, annual_probs)
                gm_usgs = gm_dense

            ax.loglog(gm_dense,  rsq_dense,  '-', color=COLORS['rsqsim'],
                      linewidth=2.5, label='RSQSim Mean', zorder=3)
            ax.loglog(gm_usgs,   usgs_dense, '-', color=COLORS['usgs'],
                      linewidth=2.5, label='USGS NSHM 2023', zorder=3)

            log_std_anchors = np.log(np.array(std_anchors) + 1e-9)
            log_ap = np.log(annual_probs)
            log_ap_dense = np.interp(
                np.log(np.clip(rsq_dense, 1e-9, None)),
                np.log(np.clip(rsqsim_anchors, 1e-9, None))[::-1], log_ap[::-1])
            std_dense = np.exp(np.interp(log_ap_dense, log_ap[::-1], log_std_anchors[::-1]))
            ax.fill_between(gm_dense,
                            np.clip(rsq_dense - std_dense, 1e-7, None),
                            rsq_dense + std_dense,
                            alpha=0.18, color=COLORS['rsqsim'],
                            label='RSQSim ±1σ', zorder=2)

            # anchor_idx maps into rsqsim_anchors, ordered [475yr, 975yr, 2475yr]
            # per self.return_periods — use the mean-GM-at-fixed-return-period
            # anchor directly (matches Table 1.5), not an interpolation off
            # rsq_dense (mean-rate-at-fixed-GM); see note in
            # create_hazard_curves_fig15 for why those two differ.
            for ann_rate, ann_label, ann_color, ann_marker, anchor_idx in [
                (1/2475, '2% in 50yr',  '#C0392B', 'o', 2),
                (1/975,  '5% in 50yr',  '#E67E22', 's', 1),
                (1/475,  '10% in 50yr', '#27AE60', '^', 0),
            ]:
                gm_at_rate = rsqsim_anchors[anchor_idx]
                ax.loglog([gm_at_rate], [ann_rate], ann_marker,
                          color=ann_color, markersize=10,
                          markeredgecolor='black', markeredgewidth=1.5,
                          label=f'{ann_label} ({gm_at_rate:.3f}g)', zorder=10)
                ax.annotate(
                    f'{gm_at_rate:.3f}g', (gm_at_rate, ann_rate),
                    xytext=(12, 6), textcoords='offset points',
                    fontsize=FS(9), fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=ann_color,
                              alpha=0.75, edgecolor='black', linewidth=1),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2',
                                    color='black', lw=1.2), zorder=11)

            ax.set_xlim(0.01, 2.0); ax.set_ylim(1e-5, 1e-1)
            ax.grid(True, which='major', ls='-',  alpha=0.35, color='gray')
            ax.grid(True, which='minor', ls=':', alpha=0.18, color='gray')
            # ── IM-aware axis label ───────────────────────────────
            ax.set_xlabel(f'{self.im_short} (g)', fontweight='bold')
            ax.set_ylabel('Annual Rate of Exceedance', fontweight='bold')
            src_note = '(from .txt)' if use_txt else '(interpolated)'
            ax.set_title(
                f'{site_label} {src_note}\nLat: {lat:.2f}°N, Lon: {_fmt_lon(lon, 2)}',
                fontweight='bold')
            ax.legend(loc='upper right', framealpha=0.9, fontsize=FS(8.5))

            ax2 = ax.twinx()
            rp_ticks = [10, 50, 100, 500, 1000, 2500, 10000]
            y_lo, y_hi = ax.get_ylim()
            valid    = [1/rp for rp in rp_ticks if y_lo <= 1/rp <= y_hi]
            valid_rp = [rp  for rp in rp_ticks if y_lo <= 1/rp <= y_hi]
            if valid:
                ax2.set_yscale('log'); ax2.set_ylim(y_lo, y_hi)
                ax2.set_yticks(valid)
                ax2.set_yticklabels([str(v) for v in valid_rp])
                ax2.set_ylabel('Return Period (years)', fontweight='bold')

        fig.suptitle(
            f'RSQSim PSHA — {self.im_full} Hazard Curves\n{self.label}',
            fontsize=FS(14), fontweight='bold')
        plt.tight_layout()
        out = self.output_dir / 'hazard_curves_publication.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f"   ✓ Hazard curves: {out.name}")

    # ── Figure 4b: Hazard curves – Figure 15 style ───────────────────

    def create_hazard_curves_fig15(self):
        """
        Individual hazard curve plots — one PNG per named city.

        Saves to {output_dir}/hazard_curves/{city_key}.png
        Works for all regions (LA / SF) and all IMs (PGA, SA0P2, SA1P0).
        NSHM 2023 curves at the exact city sites, from
        nshm2023_run/fetch_exact_site_nshm.py (2026-09-17; was nearest 0.2-deg node).
        Falls back to scaled E2014B only if a file is missing -- check the log.
        """
        sites_config = HAZARD_CURVE_SITES.get(
            self.region,
            list(HAZARD_CURVE_SITES.values())[0]
        )
        im_key = IM_TO_NSHM_KEY.get(self.im_label, 'PGA')

        rp_lines = [
            (1/475,  '475 yr',  '#555555'),
            (1/975,  '975 yr',  '#555555'),
            (1/2475, '2475 yr', '#555555'),
        ]
        usgs_cache_dir = self.output_dir / 'usgs_cache'
        annual_probs   = [RP_ANNUAL_PROB[rp] for rp in self.return_periods]
        nshm23_dir     = Path(os.environ.get('RSQSIM_WORK', Path(__file__).resolve().parents[2] / 'work')) / 'nshm2023' / 'sites' / 'cities'
        out_dir        = self.output_dir / 'hazard_curves'
        out_dir.mkdir(exist_ok=True)

        saved = []
        city_cache = []   # data for combined figure, built during the loop
        for city_name, city_lat, city_lon in sites_config:
            city_key = city_name.replace(' ', '')

            # ── Snap to nearest grid point ────────────────────────────
            dist = np.sqrt((self.df['Latitude']  - city_lat)**2 +
                           (self.df['Longitude'] - city_lon)**2)
            row = self.df.loc[dist.idxmin()]
            lat = float(row['Latitude'])
            lon = float(row['Longitude'])

            # ── RSQSim curve ──────────────────────────────────────────
            # rsqsim_anchors is the mean GM-at-fixed-return-period across the
            # 14 window curves (matches Table 1.5 / the arcgis CSV's mean_{rp}
            # columns) — the correct PSHA "mean hazard curve" convention.
            # It is computed unconditionally so the labeled intercepts below
            # can always use it, regardless of which curve is plotted:
            # averaging *rate* at fixed GM across windows and then inverting
            # that averaged curve (the old approach) is a different, biased
            # quantity — the two don't commute for a convex hazard curve.
            rsqsim_anchors = [float(row[f'mean_{rp}']) for rp in self.return_periods]

            txt_key = (round(lat, 4), round(lon, 4))
            if txt_key in self.smooth_curves:
                td       = self.smooth_curves[txt_key]
                gm_rsq   = td['ground_motions']
                rate_rsq = td['annual_rates']
                std_rsq  = td.get('std_rates', np.zeros_like(rate_rsq))
                n_win    = td.get('n_windows', '?')
                src_note = f'{n_win} windows'
            else:
                # Degree-1 power law through the 3 anchor points — monotone
                # by construction, unlike the degree-2 polynomial fallback.
                log_im_r   = np.log(np.array(rsqsim_anchors))
                log_rate_r = np.log(np.array(annual_probs))
                coeffs_r   = np.polyfit(log_im_r, log_rate_r, 1)
                gm_lo_r = min(rsqsim_anchors) * 0.3
                gm_hi_r = max(rsqsim_anchors) * 3.0
                gm_rsq   = np.logspace(np.log10(gm_lo_r), np.log10(gm_hi_r), 200)
                rate_rsq = np.clip(
                    np.exp(np.polyval(coeffs_r, np.log(gm_rsq))), 1e-7, 10.0)
                std_rsq  = np.zeros_like(rate_rsq)
                src_note = '3-pt power law'
                n_win    = 0

            # n_win is read from the arcgis CSV column 'n_windows'.
            # For sequential mode this should be 14 (14 × 50-ky complete windows
            # from the 714.5-ky catalog).  If it shows 15, the arcgis CSV was
            # built before the partial-window fix; re-run run_mean_variance_analysis.py
            # with max_windows=14 to regenerate.  The 15th window is only ~14.5 ky
            # (29% complete) and inflates ±1σ by ~73% median — see dissertation §3.x.
            rsqsim_label = f'RSQSim Mean ({n_win} windows, {self.mode.lower()})'
            sigma_label  = 'RSQSim ±1σ (window-to-window)'

            gm_mask_rsq = gm_rsq >= RSQSIM_GM_FLOOR
            gm_rsq   = gm_rsq[gm_mask_rsq]
            rate_rsq = rate_rsq[gm_mask_rsq]
            std_rsq  = std_rsq[gm_mask_rsq]

            y_floor    = 1e-5
            vis_rsq    = rate_rsq >= y_floor
            gm_rsq_v   = gm_rsq[vis_rsq]
            rate_rsq_v = rate_rsq[vis_rsq]
            std_rsq_v  = std_rsq[vis_rsq]

            # ── USGS NSHM 2023 curve ──────────────────────────────────
            usgs_anchors_f = [float(row[f'usgs_{rp}']) for rp in self.return_periods]
            nshm23_csv = nshm23_dir / f'nshm2023_{im_key}_vs30760_{city_key}.csv'

            gm_usgs = rate_usgs = None
            if nshm23_csv.exists():
                try:
                    _iml, _rate = [], []
                    with open(nshm23_csv) as _f:
                        for _r in csv.DictReader(_f):
                            _iml.append(float(_r['iml_g']))
                            _rate.append(float(_r['annual_rate']))
                    gm_usgs   = np.array(_iml)
                    rate_usgs = np.array(_rate)
                except Exception as _e:
                    logger.warning(f"   Failed reading {nshm23_csv.name}: {_e}")

            if gm_usgs is None:
                gm_e2014b, rate_e2014b = fetch_usgs_hazard_curve(
                    lat, lon, imt=im_key, vs30=760, cache_dir=usgs_cache_dir)
                if gm_e2014b is not None:
                    rate_475 = annual_probs[0]
                    if rate_e2014b.min() < rate_475 < rate_e2014b.max():
                        e2014b_475 = np.exp(np.interp(
                            np.log(rate_475),
                            np.log(rate_e2014b[::-1]),
                            np.log(gm_e2014b[::-1])))
                        scale     = usgs_anchors_f[0] / e2014b_475
                        gm_usgs   = gm_e2014b * scale
                        rate_usgs = rate_e2014b

            if gm_usgs is None:
                log_im_u   = np.log(np.array(usgs_anchors_f))
                log_rate_u = np.log(np.array(annual_probs))
                coeffs_u   = np.polyfit(log_im_u, log_rate_u, 1)
                gm_usgs    = np.logspace(np.log10(0.01), np.log10(2.0), 200)
                rate_usgs  = np.clip(
                    np.exp(np.polyval(coeffs_u, np.log(gm_usgs))), 1e-7, 10.0)

            gm_mask   = gm_usgs >= 0.01
            gm_usgs   = gm_usgs[gm_mask]
            rate_usgs = rate_usgs[gm_mask]

            # ── Compute axis limits from data (before plotting) ───────
            x_all = np.concatenate([gm_rsq_v, gm_usgs]) if len(gm_rsq_v) else gm_usgs
            x_lo  = 10 ** np.floor(np.log10(x_all.min()))
            x_hi  = 10 ** np.ceil(np.log10(x_all.max()))
            y_lo  = 1e-5
            y_hi_data = max(
                rate_rsq_v.max() if len(rate_rsq_v) else 0.0,
                rate_usgs.max())
            y_hi = min(10 ** np.ceil(np.log10(y_hi_data)), 1.0)

            # ── Cache data for combined figure ────────────────────────
            city_cache.append(dict(
                city_name=city_name, lat=lat, lon=lon,
                gm_rsq_v=gm_rsq_v, rate_rsq_v=rate_rsq_v, std_rsq_v=std_rsq_v,
                gm_usgs=gm_usgs, rate_usgs=rate_usgs,
                x_lo=x_lo, x_hi=x_hi, y_lo=y_lo, y_hi=y_hi,
                rsqsim_label=rsqsim_label, sigma_label=sigma_label,
                rsqsim_anchors=rsqsim_anchors, usgs_anchors=usgs_anchors_f,
            ))

            # ── Build single-panel figure ─────────────────────────────
            fig, ax = plt.subplots(1, 1, figsize=(7, 6))

            ax.loglog(gm_rsq_v, rate_rsq_v,
                      color=COLORS['rsqsim'], linewidth=2.5,
                      label=rsqsim_label, zorder=4)
            if np.any(std_rsq_v > 0):
                lo = np.clip(rate_rsq_v - std_rsq_v, y_floor, None)
                hi = rate_rsq_v + std_rsq_v
                ax.fill_between(gm_rsq_v, lo, hi,
                                alpha=0.25, color=COLORS['rsqsim'],
                                label=sigma_label, zorder=3)

            ax.loglog(gm_usgs, rate_usgs,
                      color=COLORS['usgs'], linewidth=2.0,
                      label='USGS NSHM 2023', zorder=4)

            rp_legend_added = False
            for rp_i, (rp_rate, rp_lbl, rp_color) in enumerate(rp_lines):
                leg_lbl = ('475-yr / 975-yr / 2475-yr return period'
                           if not rp_legend_added else '_nolegend_')
                rp_legend_added = True
                ax.axhline(rp_rate, color=rp_color, linewidth=1.0,
                           linestyle='--', alpha=0.7, label=leg_lbl, zorder=2)

                # Labeled intercepts use the mean-GM-at-fixed-return-period
                # anchor (matches Table 1.5), not an interpolation off the
                # mean-rate-at-fixed-GM curve — see note at rsqsim_anchors
                # above for why those two are not interchangeable.
                try:
                    gm_at = rsqsim_anchors[rp_i]
                    if np.isfinite(gm_at) and x_lo <= gm_at <= x_hi:
                        ax.annotate(
                            f'{gm_at:.3f}g',
                            xy=(gm_at, rp_rate),
                            xytext=(-60, 0), textcoords='offset points',
                            ha='right', va='center', fontsize=FS(9),
                            color=COLORS['rsqsim'], fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2',
                                      facecolor='white', alpha=0.85,
                                      edgecolor=COLORS['rsqsim'], linewidth=0.8),
                            arrowprops=dict(arrowstyle='-',
                                            color=COLORS['rsqsim'], lw=0.8),
                            zorder=12)
                except Exception:
                    pass

                try:
                    gm_at_u = usgs_anchors_f[rp_i]
                    if np.isfinite(gm_at_u) and x_lo <= gm_at_u <= x_hi:
                        ax.annotate(
                            f'{gm_at_u:.3f}g',
                            xy=(gm_at_u, rp_rate),
                            xytext=(8, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=FS(9),
                            color=COLORS['usgs'], fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2',
                                      facecolor='white', alpha=0.85,
                                      edgecolor=COLORS['usgs'], linewidth=0.8),
                                zorder=12)
                except Exception:
                    pass

            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_lo, y_hi)
            ax.grid(True, which='major', ls='-',  alpha=0.30, color='gray')
            ax.grid(True, which='minor', ls=':',  alpha=0.15, color='gray')
            ax.set_xlabel(f'{self.im_short} (g)', fontweight='bold', fontsize=FS(12))
            ax.set_ylabel('Annual Rate of Exceedance (yr⁻¹)',
                          fontweight='bold', fontsize=FS(12))
            ax.set_title(
                f'{city_name}\n'
                f'Lat: {lat:.3f}°N, Lon: {_fmt_lon(lon)}  |  {self.label}',
                fontweight='bold', fontsize=FS(11))
            ax.legend(loc='lower left', framealpha=0.9, fontsize=FS(9))

            ax2 = ax.twinx()
            rp_ticks_yr = [10, 50, 100, 500, 1000, 2500, 10000, 100000]
            y_lo, y_hi  = ax.get_ylim()
            valid_rates = [1/rp for rp in rp_ticks_yr if y_lo <= 1/rp <= y_hi]
            valid_rp_yr = [rp   for rp in rp_ticks_yr if y_lo <= 1/rp <= y_hi]
            if valid_rates:
                ax2.set_yscale('log')
                ax2.set_ylim(y_lo, y_hi)
                ax2.set_yticks(valid_rates)
                ax2.set_yticklabels([f'{v:,}' for v in valid_rp_yr], fontsize=FS(9))
                ax2.set_ylabel('Return Period (years)', fontweight='bold', fontsize=FS(10))

            plt.tight_layout()
            out = out_dir / f'hazard_curve_{city_key}.png'
            plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            saved.append(out.name)

        # ── Combined multi-panel figure (all cities in one image) ────
        if city_cache:
            n      = len(city_cache)
            ncols  = 3
            nrows  = (n + ncols - 1) // ncols
            fig_c, axes_c = plt.subplots(
                nrows, ncols,
                figsize=(6.5 * ncols, 5.5 * nrows),
                squeeze=False)
            axes_c = axes_c.flatten()

            for idx, cd in enumerate(city_cache):
                ax = axes_c[idx]
                first = (idx == 0)

                ax.loglog(cd['gm_rsq_v'], cd['rate_rsq_v'],
                          color=COLORS['rsqsim'], linewidth=2.5,
                          label=cd['rsqsim_label'] if first else '_nolegend_',
                          zorder=4)
                if np.any(cd['std_rsq_v'] > 0):
                    lo = np.clip(cd['rate_rsq_v'] - cd['std_rsq_v'], 1e-5, None)
                    hi = cd['rate_rsq_v'] + cd['std_rsq_v']
                    ax.fill_between(cd['gm_rsq_v'], lo, hi,
                                    alpha=0.25, color=COLORS['rsqsim'],
                                    label=cd['sigma_label'] if first else '_nolegend_',
                                    zorder=3)
                ax.loglog(cd['gm_usgs'], cd['rate_usgs'],
                          color=COLORS['usgs'], linewidth=2.0,
                          label='USGS NSHM 2023' if first else '_nolegend_',
                          zorder=4)

                rp_leg_added = False
                for rp_i, (rp_rate, rp_lbl, rp_color) in enumerate(rp_lines):
                    rp_leg = ('475-yr / 975-yr / 2475-yr'
                              if (first and not rp_leg_added) else '_nolegend_')
                    rp_leg_added = True
                    ax.axhline(rp_rate, color=rp_color, linewidth=0.9,
                               linestyle='--', alpha=0.7, label=rp_leg, zorder=2)

                    # Same mean-GM-at-fixed-return-period anchors as the
                    # single-panel figure — see note at rsqsim_anchors above.
                    try:
                        gm_at = cd['rsqsim_anchors'][rp_i]
                        if np.isfinite(gm_at) and cd['x_lo'] <= gm_at <= cd['x_hi']:
                            ax.annotate(f'{gm_at:.3f}g',
                                        xy=(gm_at, rp_rate),
                                        xytext=(-50, 0),
                                        textcoords='offset points',
                                        ha='right', va='center', fontsize=FS(7.5),
                                        color=COLORS['rsqsim'], fontweight='bold',
                                        bbox=dict(boxstyle='round,pad=0.2',
                                                  facecolor='white', alpha=0.85,
                                                  edgecolor=COLORS['rsqsim'],
                                                  linewidth=0.7),
                                        arrowprops=dict(arrowstyle='-',
                                                        color=COLORS['rsqsim'],
                                                        lw=0.7),
                                        zorder=12)
                    except Exception:
                        pass

                    try:
                        gm_at_u = cd['usgs_anchors'][rp_i]
                        if np.isfinite(gm_at_u) and cd['x_lo'] <= gm_at_u <= cd['x_hi']:
                            ax.annotate(f'{gm_at_u:.3f}g',
                                        xy=(gm_at_u, rp_rate),
                                        xytext=(6, 0),
                                        textcoords='offset points',
                                        ha='left', va='center', fontsize=FS(7.5),
                                        color=COLORS['usgs'], fontweight='bold',
                                        bbox=dict(boxstyle='round,pad=0.2',
                                                  facecolor='white', alpha=0.85,
                                                  edgecolor=COLORS['usgs'],
                                                  linewidth=0.7),
                                        zorder=12)
                    except Exception:
                        pass

                ax.set_xlim(cd['x_lo'], cd['x_hi'])
                ax.set_ylim(cd['y_lo'], cd['y_hi'])
                ax.grid(True, which='major', ls='-',  alpha=0.30, color='gray')
                ax.grid(True, which='minor', ls=':',  alpha=0.15, color='gray')
                ax.set_xlabel(f'{self.im_short} (g)', fontweight='bold', fontsize=FS(10))
                ax.set_ylabel('Annual Rate of Exceedance (yr⁻¹)',
                              fontweight='bold', fontsize=FS(10))
                ax.set_title(
                    f'({chr(65+idx)}) {cd["city_name"]}\n'
                    f'Lat: {cd["lat"]:.3f}°N, Lon: {_fmt_lon(cd["lon"])}',
                    fontweight='bold', fontsize=FS(10))

                # right-axis return period ticks
                ax2 = ax.twinx()
                rp_ticks_yr = [10, 50, 100, 500, 1000, 2500, 10000, 100000]
                valid_rates = [1/r for r in rp_ticks_yr
                               if cd['y_lo'] <= 1/r <= cd['y_hi']]
                valid_rp_yr = [r   for r in rp_ticks_yr
                               if cd['y_lo'] <= 1/r <= cd['y_hi']]
                if valid_rates:
                    ax2.set_yscale('log')
                    ax2.set_ylim(cd['y_lo'], cd['y_hi'])
                    ax2.set_yticks(valid_rates)
                    ax2.set_yticklabels([f'{v:,}' for v in valid_rp_yr],
                                        fontsize=FS(7.5))
                    ax2.set_ylabel('Return Period (years)',
                                   fontweight='bold', fontsize=FS(8.5))

                if first:
                    ax.legend(loc='lower left', framealpha=0.9, fontsize=FS(8))

            # ── Locator map in the first unused slot (else just hide) ────
            extra_slots = list(range(n, len(axes_c)))
            map_slot = extra_slots[0] if (extra_slots and _LOCATOR_MAP_AVAILABLE) else None

            for idx in extra_slots:
                if idx != map_slot:
                    axes_c[idx].set_visible(False)

            if map_slot is not None:
                try:
                    gs_pos = axes_c[map_slot].get_subplotspec()
                    axes_c[map_slot].remove()
                    ax_map = fig_c.add_subplot(gs_pos, projection=ccrs.PlateCarree())
                    proj = ccrs.PlateCarree()

                    # ── Region extent / grid spacing / fault-label list ──
                    # Reuse the same extents as plot_study_area.py so this
                    # locator is visually consistent with the standalone
                    # study-area figures. "Full California" (mixed LA+SF
                    # sites) falls back to the union of both regions.
                    study_rinfo = _STUDY_REGIONS.get(self.region)
                    if study_rinfo:
                        extent      = list(study_rinfo['map_extent'])
                        lon_step    = study_rinfo['lon_step']
                        lat_step    = study_rinfo['lat_step']
                        fault_names = study_rinfo['fault_labels']
                    else:
                        la_e = _STUDY_REGIONS['Los Angeles']['map_extent']
                        sf_e = _STUDY_REGIONS['San Francisco']['map_extent']
                        extent = [min(la_e[0], sf_e[0]), max(la_e[1], sf_e[1]),
                                  min(la_e[2], sf_e[2]), max(la_e[3], sf_e[3])]
                        lon_step, lat_step = 1.0, 1.0
                        fault_names = sorted(set(
                            _STUDY_REGIONS['Los Angeles']['fault_labels'] +
                            _STUDY_REGIONS['San Francisco']['fault_labels']))

                    xmin, xmax, ymin, ymax = extent
                    ax_map.set_extent(extent, crs=proj)

                    ax_map.add_feature(cfeature.OCEAN.with_scale('50m'),
                                        facecolor='#C8DFF0', zorder=0)
                    ax_map.add_feature(cfeature.LAND.with_scale('50m'),
                                        facecolor='#F0EFE6', zorder=1)
                    ax_map.add_feature(cfeature.STATES.with_scale('50m'),
                                        edgecolor='#AAAAAA', linewidth=0.6, zorder=2)
                    ax_map.add_feature(cfeature.COASTLINE.with_scale('10m'),
                                        edgecolor='#333333', linewidth=0.8, zorder=3)

                    fault_segs = []
                    if self.fault_cache and Path(self.fault_cache).exists():
                        try:
                            fault_segs = fetch_fault_lines(
                                bbox=(xmin - 0.1, ymin - 0.1, xmax + 0.1, ymax + 0.1),
                                cache_file=self.fault_cache)
                            for lo, la, _ in fault_segs:
                                ax_map.plot(lo, la, color='#8B1A1A',
                                            linewidth=0.7, alpha=0.75,
                                            transform=proj, zorder=4)
                            _label_faults(ax_map, fault_segs, fault_names,
                                          extent, proj, label_zorder=7)
                        except Exception as e:
                            logger.warning(f"   Locator map: fault lines skipped ({e})")

                    for idx, cd in enumerate(city_cache):
                        ax_map.plot(cd['lon'], cd['lat'], marker='o', markersize=6.5,
                                    color=COLORS['rsqsim'], markeredgecolor='black',
                                    markeredgewidth=1.0, transform=proj, zorder=20)
                        ax_map.text(cd['lon'] + 0.05, cd['lat'] + 0.09,
                                    f'({chr(65+idx)})', fontsize=FS(8.5),
                                    fontweight='bold', color='#003366',
                                    ha='left', va='bottom',
                                    transform=proj, zorder=21,
                                    path_effects=[pe.withStroke(
                                        linewidth=2.5, foreground='white')])

                    gl = ax_map.gridlines(draw_labels=False, linewidth=0.4,
                                          color='gray', alpha=0.5, linestyle=':',
                                          zorder=10)
                    gl.xlocator = mticker.MultipleLocator(lon_step)
                    gl.ylocator = mticker.MultipleLocator(lat_step)

                    lon_ticks = np.arange(np.ceil(xmin/lon_step)*lon_step,
                                          xmax + lon_step/2, lon_step)
                    lat_ticks = np.arange(np.ceil(ymin/lat_step)*lat_step,
                                          ymax + lat_step/2, lat_step)
                    ax_map.set_xticks(lon_ticks, crs=proj)
                    ax_map.set_yticks(lat_ticks, crs=proj)
                    ax_map.xaxis.set_major_formatter(LongitudeFormatter())
                    ax_map.yaxis.set_major_formatter(LatitudeFormatter())
                    ax_map.tick_params(axis='x', which='major', direction='in',
                                       length=0, width=0, labelsize=FS(6.5),
                                       top=True, bottom=True,
                                       labeltop=True, labelbottom=True, pad=7)
                    ax_map.tick_params(axis='y', which='major', direction='in',
                                       length=0, width=0, labelsize=FS(6.5),
                                       left=True, right=False,
                                       labelleft=True, labelright=False, pad=7)
                    for lbl in ax_map.get_xticklabels() + ax_map.get_yticklabels():
                        lbl.set_fontweight('bold')

                    _add_fancy_frame(ax_map, extent, proj,
                                     lon_step=lon_step, lat_step=lat_step,
                                     band_frac=0.014)

                    ax_map.set_title('Site Locations', fontweight='bold', fontsize=FS(10))
                except Exception as e:
                    logger.warning(f"   Locator map skipped: {e}")
                    if axes_c[map_slot].figure is not None:
                        axes_c[map_slot].set_visible(False)

            # No figure-level title: captions carry it (BSSA art guidelines).
            fig_c.tight_layout()
            combined_out = out_dir / 'hazard_curves_combined.png'
            fig_c.savefig(combined_out, dpi=300, bbox_inches='tight',
                          facecolor='white')
            fig_c.savefig(combined_out.with_suffix('.pdf'),
                          bbox_inches='tight', facecolor='white')
            plt.close(fig_c)
            logger.info(f"   ✓ Combined hazard curves → "
                        f"{combined_out.relative_to(self.output_dir)}")

        logger.info(f"   ✓ Individual hazard curves ({len(saved)} files) → "
                    f"{out_dir.relative_to(self.output_dir)}/")
        for name in saved:
            logger.info(f"      {name}")

    # ── Figure 5: Summary 2×2 ────────────────────────────────────────

    def create_summary_figure(self):
        fig = plt.figure(figsize=(16, 12))
        gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35)
        self._plot_mean_comparison(fig.add_subplot(gs[0, 0]))
        self._plot_ratio_vs_return_period(fig.add_subplot(gs[0, 1]))
        self._plot_variance_vs_mean(fig.add_subplot(gs[1, 0]))
        self._plot_cov_comparison(fig.add_subplot(gs[1, 1]))
        fig.suptitle(
            f'RSQSim PSHA: {self.im_full} Summary\n{self.label}',
            fontsize=FS(16), fontweight='bold', y=0.995)
        out = self.output_dir / 'summary_figure_publication.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logger.info(f"   ✓ Summary figure: {out.name}")

    def _plot_mean_comparison(self, ax):
        rp_nums    = [475, 975, 2475]
        rsq_means  = [self.df[f'mean_{rp}'].mean() for rp in self.return_periods]
        usgs_means = [self.df[f'usgs_{rp}'].mean() for rp in self.return_periods]
        x = np.arange(len(rp_nums)); w = 0.35
        ax.bar(x - w/2, rsq_means,  w, label='RSQSim',
               color=COLORS['rsqsim'], edgecolor='black', linewidth=1)
        ax.bar(x + w/2, usgs_means, w, label='USGS NSHM 2023',
               color=COLORS['usgs'],   edgecolor='black', linewidth=1)
        ax.set_xlabel('Return Period (years)', fontweight='bold')
        ax.set_ylabel(f'Mean {self.im_short} (g)', fontweight='bold')
        ax.set_title('(A) Mean Hazard Comparison', fontweight='bold', loc='left')
        ax.set_xticks(x); ax.set_xticklabels(rp_nums)
        ax.legend(framealpha=0.9); ax.grid(True, alpha=0.3, axis='y')

    def _plot_ratio_vs_return_period(self, ax):
        rp_nums     = [475, 975, 2475]
        ratios_mean = [self.df[f'ratio_{rp}'].mean() for rp in self.return_periods]
        ratios_std  = [self.df[f'ratio_{rp}'].std()  for rp in self.return_periods]
        ax.errorbar(rp_nums, ratios_mean, yerr=ratios_std, fmt='o-',
                    color=COLORS['accent'], linewidth=2.5, markersize=8,
                    capsize=5, capthick=2, label='Mean ± Std Dev')
        ax.axhline(1.0, color='black', linestyle='--', linewidth=2, label='Perfect Match')
        ax.axhspan(0.8, 1.2, alpha=0.15, color=COLORS['ratio_match'], label='±20%')
        ax.set_xlabel('Return Period (years)', fontweight='bold')
        ax.set_ylabel(f'RSQSim / USGS {self.im_short} Ratio', fontweight='bold')
        ax.set_title('(B) Ratio Trend with Return Period', fontweight='bold', loc='left')
        ax.set_xscale('log')
        ax.set_xticks(rp_nums); ax.set_xticklabels(rp_nums)
        ax.legend(framealpha=0.9); ax.grid(True, alpha=0.3)

    def _plot_variance_vs_mean(self, ax):
        rp_colors = {'475yr': '#4ECDC4', '975yr': '#45B7D1', '2475yr': '#C73E1D'}
        for rp in self.return_periods:
            ax.scatter(self.df[f'mean_{rp}'].values, self.df[f'variance_{rp}'].values,
                       c=rp_colors[rp], s=20, alpha=0.6,
                       edgecolors='black', linewidth=0.3)
        all_m = np.concatenate([self.df[f'mean_{rp}'].values for rp in self.return_periods])
        all_v = np.concatenate([self.df[f'variance_{rp}'].values for rp in self.return_periods])
        z = np.polyfit(all_m, all_v, 1); p = np.poly1d(z)
        xt = np.linspace(all_m.min(), all_m.max(), 100)
        ax.plot(xt, p(xt), 'k--', linewidth=2, alpha=0.8, label='Linear Fit')
        legend_els = [Patch(facecolor=rp_colors[rp], label=rp)
                      for rp in self.return_periods]
        ax.legend(handles=legend_els + [
            plt.Line2D([0], [0], color='k', linestyle='--', label='Linear Fit')
        ], framealpha=0.9, loc='upper left')
        ax.set_xlabel(f'Mean {self.im_short} (g)', fontweight='bold')
        ax.set_ylabel(f'Variance ({self.im_short}, g²)', fontweight='bold')
        ax.set_title('(C) Variance vs Mean Hazard', fontweight='bold', loc='left')
        ax.grid(True, alpha=0.3)

    def _plot_cov_comparison(self, ax):
        rp_nums = [475, 975, 2475]
        covs = []
        for rp in self.return_periods:
            vm = self.df[f'variance_{rp}'].mean()
            mh = self.df[f'mean_{rp}'].mean()
            covs.append(np.sqrt(vm) / mh * 100)
        ax.bar(rp_nums, covs, color=COLORS['variance'], edgecolor='black',
               linewidth=1, alpha=0.7, width=200)
        for x, y in zip(rp_nums, covs):
            ax.text(x, y + 0.5, f'{y:.1f}%', ha='center', fontweight='bold')
        ax.set_xlabel('Return Period (years)', fontweight='bold')
        ax.set_ylabel('Coefficient of Variation (%)', fontweight='bold')
        ax.set_title('(D) Window-to-Window Variability (COV)',
                     fontweight='bold', loc='left')
        ax.set_xscale('log')
        ax.set_xticks(rp_nums); ax.set_xticklabels(rp_nums)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, max(covs) * 1.2)


# ── Combined multi-IM figures (scatter + histogram + UHS) ─────────────

# UHS target site per region — matches HAZARD_CURVE_SITES coordinates exactly.
UHS_SITES = {
    'Los Angeles':    ('Downtown LA',    34.015, -118.200),
    'San Francisco':  ('San Francisco',  37.800, -122.400),
    'Full California':('Downtown LA',    34.015, -118.200),
}

# Spectral period (s) for each IM — PGA assigned T=0.01 (PSHA convention).
IM_PERIODS = {
    'PGA':     0.01,
    'SA(0.2)': 0.20,
    'SA(1.0)': 1.00,
}


def _snap_row(df, target_lat, target_lon):
    dist = np.sqrt((df['Latitude']  - target_lat)**2 +
                   (df['Longitude'] - target_lon)**2)
    return df.loc[dist.idxmin()]


def create_combined_im_figures(plotters, output_dir):
    """Generate combined multi-IM scatter+histogram and UHS figures.

    plotters  : list of PublicationPlotter (one per IM, same region+mode).
    output_dir: directory for output PNGs (typically the mode_region root).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    region = plotters[0].region
    mode   = plotters[0].mode
    label  = f'{region}  |  {mode}'
    region_short = region.replace('_', ' ').title()

    im_order = ['PGA', 'SA(0.2)', 'SA(1.0)']
    by_im    = {p.im_short: p for p in plotters}
    ordered  = [by_im[im] for im in im_order if im in by_im]
    if not ordered:
        logger.warning("   No valid IM plotters — skipping combined figures.")
        return

    rp_styles = [
        ('475yr',  '475 yr',  '#4ECDC4', 'o', 35),
        ('975yr',  '975 yr',  '#45B7D1', 's', 35),
        ('2475yr', '2475 yr', '#C73E1D', '^', 42),
    ]

    # ── 1. Combined scatter (1×3, scatter only) ──────────────────────
    ncols = len(ordered)
    fig, axes = plt.subplots(1, ncols, figsize=(18, 6))
    if ncols == 1:
        axes = [axes]

    for col, p in enumerate(ordered):
        all_vals = np.concatenate([
            p.df[f'mean_{rp}'].values  for rp, *_ in rp_styles
        ] + [
            p.df[f'usgs_{rp}'].values  for rp, *_ in rp_styles
        ])
        gmax   = np.nanpercentile(all_vals, 99) * 1.08
        x_band = np.linspace(0, gmax, 200)

        ax = axes[col]
        ax.fill_between(x_band, x_band * 0.8, x_band * 1.2,
                        alpha=0.09, color='#95E1D3', zorder=1)
        ax.plot([0, gmax], [0, gmax],        'k-',  lw=1.6, zorder=5, label='1:1')
        ax.plot([0, gmax], [0, gmax * 0.8],  '--',  color='#555', lw=0.9,
                alpha=0.6, zorder=4)
        ax.plot([0, gmax], [0, gmax * 1.2],  '--',  color='#555', lw=0.9,
                alpha=0.6, zorder=4, label='±20%')
        for rp_lbl, rp_name, rp_col, mk, sz in rp_styles:
            rsq  = p.df[f'mean_{rp_lbl}'].values
            usgs = p.df[f'usgs_{rp_lbl}'].values
            ax.scatter(usgs, rsq, c=rp_col, s=sz, marker=mk,
                       edgecolors='white', linewidths=0.3, alpha=0.75,
                       label=rp_name, zorder=3)

        ratio_475  = p.df['mean_475yr'].values  / p.df['usgs_475yr'].values
        ratio_975  = p.df['mean_975yr'].values  / p.df['usgs_975yr'].values
        ratio_2475 = p.df['mean_2475yr'].values / p.df['usgs_2475yr'].values
        n      = len(ratio_475)
        m475   = np.sum((ratio_475  >= 0.8) & (ratio_475  <= 1.2))
        m975   = np.sum((ratio_975  >= 0.8) & (ratio_975  <= 1.2))
        m2475  = np.sum((ratio_2475 >= 0.8) & (ratio_2475 <= 1.2))
        ax.text(0.04, 0.97,
                f'475yr  mean ratio: {np.nanmean(ratio_475):.2f}  '
                f'({m475/n*100:.0f}% within ±20%)\n'
                f'975yr  mean ratio: {np.nanmean(ratio_975):.2f}  '
                f'({m975/n*100:.0f}% within ±20%)\n'
                f'2475yr mean ratio: {np.nanmean(ratio_2475):.2f}  '
                f'({m2475/n*100:.0f}% within ±20%)',
                transform=ax.transAxes, fontsize=FS(8.5), va='top',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          alpha=0.88, edgecolor='#888', lw=0.8), zorder=10)

        ax.set_xlim(0, gmax); ax.set_ylim(0, gmax)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'USGS NSHM 2023 {p.im_short} (g)',
                      fontweight='bold', fontsize=FS(10))
        ax.set_ylabel(f'RSQSim Mean {p.im_short} (g)',
                      fontweight='bold', fontsize=FS(10))
        ax.set_title(f'({chr(65+col)}) {p.im_full}',
                     fontweight='bold', fontsize=FS(11))
        ax.grid(True, alpha=0.25, linestyle=':', zorder=0)
        if col == 0:
            ax.legend(loc='lower right', framealpha=0.92, fontsize=FS(8.5))

    # No figure-level title: captions carry it (BSSA art guidelines).
    plt.tight_layout()
    out_sc     = output_dir / 'combined_scatter.png'
    out_sc_pdf = output_dir / 'combined_scatter.pdf'
    plt.savefig(out_sc,     dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(out_sc_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info(f"   ✓ Combined scatter → {out_sc.name}")

    # ── 2. Spectral hazard curves (annual rate vs SA, log-log) ───────
    _rn = {k.lower().replace(' ', '_'): k for k in UHS_SITES}
    region_key = _rn.get(region.lower().replace(' ', '_'), region)
    site_info  = UHS_SITES.get(region_key)
    if site_info is None:
        logger.info(f"   No site defined for region '{region}' — skipping spectral hazard curves.")
        return
    site_name, target_lat, target_lon = site_info
    site_key = site_name.replace(' ', '')

    nshm23_dir   = Path(__file__).parent.parent.parent / 'nshm2023_run' / 'exact_sites' / 'cities'
    annual_probs = [RP_ANNUAL_PROB[rp] for rp in ['475yr', '975yr', '2475yr']]
    y_floor      = 1e-5

    # Colour = IMT (three distinct hues), line style = model (RSQSim solid + band,
    # NSHM dashed). The old scheme (blue shades for RSQSim, maroon shades for NSHM)
    # made the three IMTs near-indistinguishable. Hues are the first three slots of
    # a categorical palette validated for all-pairs colour-blind separation.
    im_colors_rsq  = {'PGA': '#2a78d6', 'SA(0.2)': '#eb6834', 'SA(1.0)': '#1baf7a'}
    im_colors_usgs = im_colors_rsq

    fig, ax = plt.subplots(figsize=(8, 6))

    x_lo_g = np.inf; x_hi_g = -np.inf
    y_hi_g = y_floor

    for p in ordered:
        im_short = p.im_short
        im_key   = IM_TO_NSHM_KEY.get(p.im_label, 'PGA')
        rsq_col  = im_colors_rsq.get(im_short, COLORS['rsqsim'])
        usgs_col = im_colors_usgs.get(im_short, COLORS['usgs'])

        dist = np.sqrt((p.df['Latitude']  - target_lat)**2 +
                       (p.df['Longitude'] - target_lon)**2)
        row  = p.df.loc[dist.idxmin()]
        lat  = float(row['Latitude'])
        lon  = float(row['Longitude'])

        rsqsim_anchors = [float(row[f'mean_{rp}']) for rp in ['475yr', '975yr', '2475yr']]
        usgs_anchors_f = [float(row[f'usgs_{rp}']) for rp in ['475yr', '975yr', '2475yr']]

        # ── RSQSim curve ──────────────────────────────────────────────
        txt_key = (round(lat, 4), round(lon, 4))
        if txt_key in p.smooth_curves:
            td       = p.smooth_curves[txt_key]
            gm_rsq   = td['ground_motions']
            rate_rsq = td['annual_rates']
            std_rsq  = td.get('std_rates', np.zeros_like(rate_rsq))
        else:
            log_im_r   = np.log(np.array(rsqsim_anchors))
            log_rate_r = np.log(np.array(annual_probs))
            coeffs_r   = np.polyfit(log_im_r, log_rate_r, 1)
            gm_lo_r    = min(rsqsim_anchors) * 0.3
            gm_hi_r    = max(rsqsim_anchors) * 3.0
            gm_rsq     = np.logspace(np.log10(gm_lo_r), np.log10(gm_hi_r), 200)
            rate_rsq   = np.clip(
                np.exp(np.polyval(coeffs_r, np.log(gm_rsq))), 1e-7, 10.0)
            std_rsq    = np.zeros_like(rate_rsq)

        gm_mask  = gm_rsq >= RSQSIM_GM_FLOOR
        gm_rsq   = gm_rsq[gm_mask];  rate_rsq = rate_rsq[gm_mask]
        std_rsq  = std_rsq[gm_mask]
        vis      = rate_rsq >= y_floor
        gm_rsq_v = gm_rsq[vis]; rate_rsq_v = rate_rsq[vis]; std_rsq_v = std_rsq[vis]

        # ── NSHM 2023 curve ───────────────────────────────────────────
        nshm23_csv = nshm23_dir / f'nshm2023_{im_key}_vs30760_{site_key}.csv'
        gm_usgs = rate_usgs = None
        if nshm23_csv.exists():
            try:
                _iml, _rate = [], []
                with open(nshm23_csv) as _f:
                    for _r in csv.DictReader(_f):
                        _iml.append(float(_r['iml_g']))
                        _rate.append(float(_r['annual_rate']))
                gm_usgs   = np.array(_iml)
                rate_usgs = np.array(_rate)
            except Exception as _e:
                logger.warning(f"   Failed reading {nshm23_csv.name}: {_e}")

        if gm_usgs is None:
            usgs_cache_dir = output_dir / 'usgs_cache'
            usgs_cache_dir.mkdir(exist_ok=True)
            gm_e2014b, rate_e2014b = fetch_usgs_hazard_curve(
                lat, lon, imt=im_key, vs30=760, cache_dir=usgs_cache_dir)
            if gm_e2014b is not None:
                rate_475 = annual_probs[0]
                if rate_e2014b.min() < rate_475 < rate_e2014b.max():
                    e2014b_475 = np.exp(np.interp(
                        np.log(rate_475),
                        np.log(rate_e2014b[::-1]),
                        np.log(gm_e2014b[::-1])))
                    scale     = usgs_anchors_f[0] / e2014b_475
                    gm_usgs   = gm_e2014b * scale
                    rate_usgs = rate_e2014b

        if gm_usgs is None:
            log_im_u   = np.log(np.array(usgs_anchors_f))
            log_rate_u = np.log(np.array(annual_probs))
            coeffs_u   = np.polyfit(log_im_u, log_rate_u, 1)
            gm_usgs    = np.logspace(np.log10(0.01), np.log10(2.0), 200)
            rate_usgs  = np.clip(
                np.exp(np.polyval(coeffs_u, np.log(gm_usgs))), 1e-7, 10.0)

        gm_mask_u = gm_usgs >= 0.01
        gm_usgs   = gm_usgs[gm_mask_u]; rate_usgs = rate_usgs[gm_mask_u]

        # Track overall axis limits
        if len(gm_rsq_v):
            x_lo_g = min(x_lo_g, gm_rsq_v.min())
            x_hi_g = max(x_hi_g, gm_rsq_v.max())
            y_hi_g = max(y_hi_g, rate_rsq_v.max())
        x_lo_g = min(x_lo_g, gm_usgs.min())
        x_hi_g = max(x_hi_g, gm_usgs.max())
        y_hi_g = max(y_hi_g, rate_usgs.max())

        # ── Plot RSQSim ───────────────────────────────────────────────
        ax.loglog(gm_rsq_v, rate_rsq_v, color=rsq_col, lw=2.5,
                  label=f'RSQSim {im_short}', zorder=4)
        if np.any(std_rsq_v > 0):
            lo = np.clip(rate_rsq_v - std_rsq_v, y_floor, None)
            ax.fill_between(gm_rsq_v, lo, rate_rsq_v + std_rsq_v,
                            alpha=0.18, color=rsq_col, zorder=3)

        # ── Plot NSHM 2023 ────────────────────────────────────────────
        ax.loglog(gm_usgs, rate_usgs, color=usgs_col, lw=2.0, ls='--',
                  label=f'NSHM 2023 {im_short}', zorder=4)

    # ── Return period horizontal lines ────────────────────────────────
    rp_annots = [
        (1/475,  '475 yr'),
        (1/975,  '975 yr'),
        (1/2475, '2475 yr'),
    ]
    for rp_rate, rp_lbl in rp_annots:
        ax.axhline(rp_rate, color='#666666', lw=1.0, ls='--', alpha=0.7, zorder=2)
        ax.text(0.01, rp_rate * 1.08, rp_lbl,
                transform=ax.get_yaxis_transform(),
                fontsize=FS(8), color='#444444', va='bottom', zorder=5)

    x_lo_plot = 10 ** np.floor(np.log10(max(x_lo_g, 0.01))) if np.isfinite(x_lo_g) else 0.01
    x_hi_plot = 10 ** np.ceil(np.log10(x_hi_g))              if np.isfinite(x_hi_g) else 2.0
    y_hi_plot = min(10 ** np.ceil(np.log10(y_hi_g)), 1.0)    if y_hi_g > 0 else 0.1

    ax.set_xlim(x_lo_plot, x_hi_plot)
    ax.set_ylim(y_floor,   y_hi_plot)
    ax.set_xlabel('Spectral Acceleration (g)', fontweight='bold', fontsize=FS(12))
    ax.set_ylabel('Annual Rate of Exceedance (yr⁻¹)', fontweight='bold', fontsize=FS(12))
    ax.grid(True, which='major', ls='-',  alpha=0.30, color='gray')
    ax.grid(True, which='minor', ls=':',  alpha=0.15, color='gray')
    ax.legend(loc='lower left', framealpha=0.92, fontsize=FS(9))
    ax.text(0.99, 0.99,
            f'Lat: {target_lat:.3f}°N\nLon: {_fmt_lon(target_lon)}',
            transform=ax.transAxes, fontsize=FS(8.5), va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      alpha=0.85, edgecolor='#888', lw=0.8))

    # Right-axis return period ticks
    ax2 = ax.twinx()
    rp_ticks_yr = [10, 50, 100, 500, 1000, 2500, 10000, 100000]
    valid_rates  = [1/r for r in rp_ticks_yr if y_floor <= 1/r <= y_hi_plot]
    valid_rp_yr  = [r   for r in rp_ticks_yr if y_floor <= 1/r <= y_hi_plot]
    if valid_rates:
        ax2.set_yscale('log')
        ax2.set_ylim(y_floor, y_hi_plot)
        ax2.set_yticks(valid_rates)
        ax2.set_yticklabels([f'{v:,}' for v in valid_rp_yr], fontsize=FS(9))
        ax2.set_ylabel('Return Period (years)', fontweight='bold', fontsize=FS(10))

    plt.tight_layout()
    out_shc     = output_dir / f'spectral_hazard_curve_{site_key}.png'
    out_shc_pdf = output_dir / f'spectral_hazard_curve_{site_key}.pdf'
    plt.savefig(out_shc,     dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(out_shc_pdf, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info(f"   ✓ Spectral hazard curves → {out_shc.name}")


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Publication-quality figures for RSQSim PSHA results.'
    )
    # ── Single-IM mode (existing) ─────────────────────────────────────
    parser.add_argument('--data',        default=None,
                        help='Path to arcgis_data_sequential_SA0P2.csv')
    parser.add_argument('--output',      default=None)
    parser.add_argument('--hazard_dir',  default=None,
                        help='Directory with hazard_results_*.txt files (optional)')
    parser.add_argument('--region',      default=None)
    parser.add_argument('--mode',        default=None)
    parser.add_argument('--im',          default=None,
                        help='IM label, e.g. "PGA" or "SA(0.2)". '
                             'Auto-inferred from file name if omitted.')
    parser.add_argument('--fault_cache', default=None,
                        help='Path to cached fault GeoJSON (locator map).')

    # ── Combined multi-IM mode ────────────────────────────────────────
    parser.add_argument('--combine_ims', action='store_true',
                        help='Generate combined scatter+histogram+UHS figures '
                             'from all three IM data files.')
    parser.add_argument('--data_pga',    default=None,
                        help='CSV for PGA (combine_ims mode).')
    parser.add_argument('--data_sa02',   default=None,
                        help='CSV for SA(0.2) (combine_ims mode).')
    parser.add_argument('--data_sa10',   default=None,
                        help='CSV for SA(1.0) (combine_ims mode).')
    parser.add_argument('--hazard_pga',  default=None,
                        help='Hazard-txt dir for PGA (combine_ims mode).')
    parser.add_argument('--hazard_sa02', default=None,
                        help='Hazard-txt dir for SA(0.2) (combine_ims mode).')
    parser.add_argument('--hazard_sa10', default=None,
                        help='Hazard-txt dir for SA(1.0) (combine_ims mode).')
    args = parser.parse_args()

    if args.combine_ims:
        # ── Combined multi-IM flow ────────────────────────────────────
        im_specs = [
            (args.data_pga,  args.hazard_pga,  'PGA'),
            (args.data_sa02, args.hazard_sa02,  'SA0P2'),
            (args.data_sa10, args.hazard_sa10,  'SA1P0'),
        ]
        plotters = []
        for data_f, haz_d, im_lbl in im_specs:
            if not data_f or not os.path.exists(data_f):
                logger.warning(f"   Skipping {im_lbl} — data file not found: {data_f}")
                continue
            p = PublicationPlotter(
                data_f, args.output, haz_d,
                region=args.region, mode=args.mode, im_label=im_lbl,
                fault_cache=args.fault_cache,
            )
            plotters.append(p)
        if not plotters:
            logger.error("No valid data files found for combine_ims mode.")
            sys.exit(1)
        out_dir = Path(args.output) if args.output else Path(plotters[0].data_file).parent
        create_combined_im_figures(plotters, out_dir)
        logger.info(f"\n✅ Done. Combined figures in: {out_dir}")
        return

    # ── Single-IM flow (existing) ─────────────────────────────────────
    if not args.data or not os.path.exists(args.data):
        logger.error(f"Data file not found: {args.data}")
        sys.exit(1)

    plotter = PublicationPlotter(
        args.data, args.output, args.hazard_dir,
        region=args.region, mode=args.mode, im_label=args.im,
        fault_cache=args.fault_cache,
    )
    plotter.create_all_figures()
    logger.info(f"\n✅ Done. Figures in: {plotter.output_dir}")


if __name__ == '__main__':
    main()