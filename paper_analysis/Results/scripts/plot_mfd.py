#!/usr/bin/env python3
"""
LOCAL POST-PROCESSING: MFD Visualization
Creates publication-quality MFD figures (Niroula et al. 2025 style)

Runs LOCALLY using lightweight CSV files from cluster analysis

Usage:
    python plot_mfd.py --data_dir ./mfd_results/50kyr  --region los_angeles --mode sequential --window_duration_ky 50
    python plot_mfd.py --data_dir ./mfd_results/100kyr --region los_angeles --mode random     --window_duration_ky 100
    python plot_mfd.py --data_dir ./mfd_results/200kyr --region los_angeles --mode sequential --window_duration_ky 200

    # The --window_duration_ky flag drives all legend/title labels automatically.
    # For sequential mode the overall MFD is normalised to CATALOG_DURATION (715 ky),
    # so the label will read "RSQSim (715 ky, 50-ky windows, sequential)".
    # For random mode the overall MFD is the mean of per-window MFDs, so the label
    # reads "RSQSim (mean of 50-ky windows, random)".

Input (from cluster):
    - mfd_results/mfd_overall_{region}_sequential.csv
    - mfd_results/mfd_statistics_{region}_sequential.csv

NSHM23 comparison data (place in --nshm_dir):
    - branch_regional_sum_nucl_mfds.csv ("Total": supra-seismogenic
      fault-based + gridded background, summed -- matches the NSHM23
      product used for hazard-curve/map comparisons elsewhere in the
      chapter)

    Region index mapping:
        '0' = WUS Total
        '1' = Intermountain West
        '2' = Pacific Northwest
        '3' = NSHMP UCERF California
        '4' = Los Angeles Basin - WGCEP 2007
        '5' = Puget Lowland
        '6' = San Francisco Bay Area - WGCEP 2002
        '7' = Wasatch Front

Output:
    - figures/mfd/mfd_comparison_{region}_{mode}.png
    - figures/mfd/mfd_variability_{region}_{mode}.png

Author: Victor Olawoyin
Date: March 2026
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as mgridspec
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# RSQSim full catalog duration — used for sequential overall MFD normalisation
CATALOG_DURATION_KY = 700  # 14 complete 50-ky windows (partial ~14-ky tail
                           # excluded; see compute_mfd.py v2 normalization)

# ─────────────────────────────────────────────────────────────────────
# Plot style
# ─────────────────────────────────────────────────────────────────────
# ── Figure font scaling (Orig 1, 2026-09-24) ──────────────────────────────
# One knob for every text size in this script: the rcParams sizes and each
# hard-coded size, written as FS(<original size>). Set FONT_SCALE = 1.0 to
# restore the pre-2026-09-24 sizes exactly.
FONT_SCALE = 1.3


def FS(size):
    """Scale a font size by FONT_SCALE."""
    return size * FONT_SCALE


plt.rcParams.update({
    'font.size': FS(11),
    'font.family': 'sans-serif',
    'axes.labelsize': FS(12),
    'axes.titlesize': FS(13),
    'xtick.labelsize': FS(10),
    'ytick.labelsize': FS(10),
    'legend.fontsize': FS(10),
    'figure.titlesize': FS(14),
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': ':',
})

COLORS = {
    'rsqsim':      '#2E86AB',
    'nshm23':      '#A23B72',
    'historical':  '#F18F01',
    'uncertainty': '#C6CACC',
}

# ─────────────────────────────────────────────────────────────────────
# Label helpers
# ─────────────────────────────────────────────────────────────────────

_REGION_MAP = {
    'los_angeles':     'Los Angeles',
    'la':              'Los Angeles',
    'san_francisco':   'San Francisco',
    'sf':              'San Francisco',
    'full_california': 'Full California',
    'california':      'Full California',
}
_MODE_MAP = {
    'sequential': 'Sequential',
    'seq':        'Sequential',
    'random':     'Random',
    'rand':       'Random',
}


# Layout order for 2×2 panel figures (shared by both 2×2 functions)
_PANEL_ORDER = [
    ('los_angeles',   'sequential'),   # (a) top-left
    ('san_francisco', 'sequential'),   # (b) top-right
    ('los_angeles',   'random'),       # (c) bottom-left
    ('san_francisco', 'random'),       # (d) bottom-right
]
_PANEL_LABELS = ['(a)', '(b)', '(c)', '(d)']


def make_label(region: str, mode: str) -> str:
    """Return 'San Francisco — Sequential' style label for panel titles."""
    r = _REGION_MAP.get(region.lower(), region.replace('_', ' ').title())
    m = _MODE_MAP.get(mode.lower(), mode.title())
    return f"{r} — {m}"


# Set at load time from mfd_statistics (total_complete_windows); default 14
N_COMPLETE_WINDOWS = 14


def make_rsqsim_legend_label(mode: str, window_duration_ky: int) -> str:
    """
    Build a descriptive RSQSim legend label that correctly reflects
    how the overall MFD was normalised in mfd.py.

    Sequential mode
        Pools the complete non-overlapping windows and divides by
        n_complete x window_duration (700 ky for the 14-window 50-ky
        analysis).  Label: "RSQSim (700 ky, {W}-ky windows, sequential)"

    Random mode
        Mean of per-window MFDs, each divided by window_duration.
        Label: "RSQSim (mean of {W}-ky windows, random)"
    """
    mode = mode.lower()
    if mode in ('sequential', 'seq'):
        pooled_ky = N_COMPLETE_WINDOWS * window_duration_ky
        return (
            f"RSQSim ({pooled_ky} ky, "
            f"{window_duration_ky}-ky windows, sequential)"
        )
    else:
        return f"RSQSim (mean of {window_duration_ky}-ky windows, random)"


def make_variability_panel_title(window_duration_ky: int) -> str:
    """Return the correct panel (a) title for the variability figure."""
    return f"(a) MFD Variability Across {window_duration_ky}-ky Windows"


# ─────────────────────────────────────────────────────────────────────
# Data loading — RSQSim
# ─────────────────────────────────────────────────────────────────────

def load_rsqsim_mfd(data_dir: Path, region: str,
                    mode: str = 'sequential') -> pd.DataFrame:
    """Load RSQSim overall MFD (all windows combined)."""
    path = data_dir / f"mfd_overall_{region}_{mode}.csv"
    if not path.exists():
        raise FileNotFoundError(f"RSQSim MFD file not found: {path}")
    df = pd.read_csv(path)
    logger.info(f"✓ RSQSim MFD loaded: {len(df)} bins  [{path.name}]")
    return df


def load_mfd_statistics(data_dir: Path, region: str,
                        mode: str = 'sequential') -> pd.DataFrame:
    """Load per-window MFD variability statistics."""
    path = data_dir / f"mfd_statistics_{region}_{mode}.csv"
    if not path.exists():
        logger.warning(f"Statistics file not found: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if df.empty:
            logger.warning(f"Statistics file is empty: {path}")
            return pd.DataFrame()
        if 'total_complete_windows' in df.columns and mode == 'sequential':
            global N_COMPLETE_WINDOWS
            N_COMPLETE_WINDOWS = int(df['total_complete_windows'].iloc[0])
            logger.info(f"  complete windows (from stats file): {N_COMPLETE_WINDOWS}")
        logger.info(f"✓ MFD statistics loaded: {len(df)} bins")
        return df
    except pd.errors.EmptyDataError:
        logger.warning(f"Statistics file has no parseable data: {path}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────
# Data loading — NSHM23
# ─────────────────────────────────────────────────────────────────────

def load_nshm23_mfd(nshm_dir: Path,
                    region_index: str = '3') -> pd.DataFrame:
    """
    Load NSHM23 branch-averaged Total (supra-seismogenic + gridded background)
    nucleation MFD. Computes weighted mean and +/-1sigma across logic-tree
    branches.

    Uses branch_regional_sum_nucl_mfds.csv ("Total" = supra-seismogenic
    fault-based ruptures + off-fault gridded seismicity, summed), not
    branch_regional_supra_nucl_mfds.csv (fault-based only), so this matches
    the NSHM23 product used for every hazard-curve/hazard-map comparison
    elsewhere in the chapter. The fault-only "supra" product is depleted and
    non-monotonic below ~M6 because it excludes the background seismicity
    that dominates the true low-magnitude rate -- confirmed against RSQSim
    2026-08-24 (ratio ~3.5x at M5.5 vs "supra" collapses to ~1.1x vs "Total").
    """
    path = nshm_dir / 'branch_regional_sum_nucl_mfds.csv'
    if not path.exists():
        logger.warning(f"NSHM23 file not found: {path}")
        return pd.DataFrame()

    logger.info(f"Loading NSHM23 MFD (region index '{region_index}') …")
    df = pd.read_csv(path, low_memory=False)
    region_df = df[df['Region Index'] == region_index].copy()

    if region_df.empty:
        logger.warning(f"Region index '{region_index}' not found. "
                       f"Available: {df['Region Index'].unique().tolist()}")
        return pd.DataFrame()

    meta_cols   = ['Region Index', 'Branch Index', 'Branch Weight']
    mag_cols    = [c for c in df.columns if c not in meta_cols]
    mag_centers = np.array([float(c) for c in mag_cols])

    weights = region_df['Branch Weight'].values.astype(float)
    if weights.sum() == 0:
        logger.warning("All branch weights are zero.")
        return pd.DataFrame()
    weights /= weights.sum()
    rates = region_df[mag_cols].values.astype(float)

    w_mean = np.average(rates, axis=0, weights=weights)
    w_std  = np.sqrt(np.average((rates - w_mean) ** 2, axis=0, weights=weights))

    # Cumulative mean/std across logic-tree branches. Cumulative mean is just
    # the sum of incremental means (order-independent). Cumulative std is NOT
    # the sum of incremental stds -- that ignores the strong bin-to-bin
    # correlation within a branch (a "high" branch runs high at every
    # magnitude, not independently per bin) and, worse, blows up at low
    # magnitude where only a minority of branches have any nonzero rate at
    # all (incremental std there can exceed the incremental mean by 3-7x),
    # producing a cumulative std so large the "mean - std" lower bound goes
    # negative. Instead, cumsum each branch's own rates first, then take the
    # weighted mean/std ACROSS branches of that per-branch cumulative curve --
    # this correctly propagates branch-to-branch correlation and matches the
    # cumulative mean exactly (verified: max abs diff ~1e-17) while giving a
    # substantially narrower, always-positive uncertainty band.
    cum_rates_per_branch = np.cumsum(rates[:, ::-1], axis=1)[:, ::-1]
    cum_mean = np.average(cum_rates_per_branch, axis=0, weights=weights)
    cum_std  = np.sqrt(np.average((cum_rates_per_branch - cum_mean) ** 2, axis=0, weights=weights))

    result = pd.DataFrame({
        'magnitude':              mag_centers,
        'incremental_rate':       w_mean,
        'incremental_std':        w_std,
        'cumulative_annual_rate': cum_mean,
        'cumulative_std':         cum_std,
    })
    result = result[result['incremental_rate'] > 0].copy()
    logger.info(f"✓ NSHM23 loaded: {len(result)} bins, "
                f"M {result['magnitude'].min():.1f}–{result['magnitude'].max():.1f}")
    result.attrs['region_index'] = region_index
    return result


# ─────────────────────────────────────────────────────────────────────
# Data loading — Historical catalog (.c2)
# ─────────────────────────────────────────────────────────────────────

NSHM_REGION_NAMES = {
    '3': 'UCERF CA',
    '4': 'LA Basin',
    '6': 'SF Bay Area',
}


def nshm_label(nshm_mfd: pd.DataFrame) -> str:
    """Legend label naming the NSHM23 region actually loaded (was hard-coded 'UCERF CA')."""
    idx = nshm_mfd.attrs.get('region_index', '3')
    return f"NSHM23 ({NSHM_REGION_NAMES.get(idx, 'region ' + idx)}, total)"


def load_historical_catalog(catalog_path: Path,
                            min_mag: float = 5.0,
                            completeness_year: int = 1850,
                            bbox: tuple = None) -> pd.DataFrame:
    """
    Load historical earthquake catalog in .c2 format.

    Column order: magnitude, lon, lat, depth, year, month, day,
                  hour, min, sec, uncertainty, preferred_mag, n_soln, label

    Parameters
    ----------
    bbox : (lon_min, lon_max, lat_min, lat_max) optional
        Spatial bounding box to filter events. STRONGLY RECOMMENDED —
        without this the catalog covers a much larger area than the
        RSQSim/NSHM23 comparison region, inflating observed rates by
        5–10× and making the comparison misleading.
    """
    if not catalog_path.exists():
        logger.warning(f"Historical catalog not found: {catalog_path}")
        return pd.DataFrame()

    col_names = [
        'magnitude', 'lon', 'lat', 'depth',
        'year', 'month', 'day', 'hour', 'min', 'sec',
        'uncertainty', 'preferred_mag', 'n_solutions', 'label'
    ]
    try:
        df = pd.read_csv(catalog_path, sep=r'\s+', names=col_names,
                         comment='#', engine='python')
    except Exception as e:
        logger.warning(f"Failed to load catalog: {e}")
        return pd.DataFrame()

    df = df[df['year'] >= completeness_year].copy()
    df = df[df['magnitude'] >= min_mag].copy()
    df = df.dropna(subset=['magnitude', 'year'])

    # ── Spatial filter — critical for honest comparison ──────────
    if bbox is not None:
        lon_min, lon_max, lat_min, lat_max = bbox
        n_before = len(df)
        df = df[
            (df['lon'] >= lon_min) & (df['lon'] <= lon_max) &
            (df['lat'] >= lat_min) & (df['lat'] <= lat_max)
        ].copy()
        logger.info(f"   Spatial filter {bbox}: {n_before} → {len(df)} events")
    else:
        logger.warning(
            "   No bbox supplied for historical catalog — rates may be "
            "inflated vs RSQSim/NSHM23 due to larger spatial footprint. "
            "Pass --catalog_bbox 'lon_min,lon_max,lat_min,lat_max' to fix."
        )

    df['observation_period'] = 2024 - completeness_year
    logger.info(f"✓ Historical catalog: {len(df):,} events "
                f"(M≥{min_mag}, {completeness_year}–2024)")
    return df


def bbox_from_sites_data(sites_path: Path,
                         padding: float = 0.1) -> tuple:
    """
    Derive a spatial bounding box from the PSHA results CSV
    (arcgis_data_sequential.csv / arcgis_data_random.csv).

    Reads Longitude and Latitude columns and adds a small padding
    (default 0.1°) on each side so edge events are included.

    Returns (lon_min, lon_max, lat_min, lat_max).
    """
    if not sites_path.exists():
        logger.warning(f"Sites data file not found: {sites_path}")
        return None

    try:
        df = pd.read_csv(sites_path, usecols=['Longitude', 'Latitude'])
    except Exception as e:
        logger.warning(f"Could not read sites data: {e}")
        return None

    lon_min = df['Longitude'].min() - padding
    lon_max = df['Longitude'].max() + padding
    lat_min = df['Latitude'].min()  - padding
    lat_max = df['Latitude'].max()  + padding

    logger.info(
        f"   Bbox from sites data: "
        f"lon [{lon_min:.2f}, {lon_max:.2f}], "
        f"lat [{lat_min:.2f}, {lat_max:.2f}]"
    )
    return (lon_min, lon_max, lat_min, lat_max)


def compute_historical_mfd(historical: pd.DataFrame,
                           min_mag: float = 5.5) -> pd.DataFrame:
    """Compute observed cumulative MFD from historical catalog."""
    if historical.empty:
        return pd.DataFrame()

    obs_years = historical['observation_period'].iloc[0]
    filtered  = historical[historical['magnitude'] >= min_mag].copy()

    mag_bins = np.arange(min_mag, 9.0, 0.1)
    counts, edges = np.histogram(filtered['magnitude'], bins=mag_bins)
    centers = (edges[:-1] + edges[1:]) / 2

    cum_counts = np.array([counts[i:].sum() for i in range(len(counts))])
    cum_rates  = cum_counts / obs_years

    result = pd.DataFrame({
        'magnitude':              centers,
        'cumulative_annual_rate': cum_rates,
        'cumulative_count':       cum_counts,
    })
    return result[result['cumulative_count'] > 0].copy()


# ─────────────────────────────────────────────────────────────────────
# Figure 1 — MFD Comparison
# ─────────────────────────────────────────────────────────────────────

def plot_mfd_comparison(rsqsim_mfd: pd.DataFrame,
                        nshm_mfd: pd.DataFrame,
                        historical_mfd: pd.DataFrame,
                        region: str,
                        mode: str,
                        window_duration_ky: int,
                        output_file: Path):
    """
    Two-panel MFD comparison:
      (a) Cumulative annual rate
      (b) Incremental annual rate

    Region and mode are shown as a subtitle on the figure.
    The RSQSim legend entry is built dynamically from mode and
    window_duration_ky so it always reflects the actual normalisation
    used in mfd.py.
    """
    label          = make_label(region, mode)
    rsqsim_label   = make_rsqsim_legend_label(mode, window_duration_ky)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel (a): Cumulative MFD ─────────────────────────────────
    ax = axes[0]

    ax.semilogy(rsqsim_mfd['magnitude_bin_center'],
                rsqsim_mfd['cumulative_annual_rate'],
                'o-', color=COLORS['rsqsim'], linewidth=2.5,
                markersize=6, label=rsqsim_label, zorder=3)

    if not nshm_mfd.empty:
        ax.semilogy(nshm_mfd['magnitude'],
                    nshm_mfd['cumulative_annual_rate'],
                    's-', color=COLORS['nshm23'], linewidth=2.5,
                    markersize=6, label=nshm_label(nshm_mfd),
                    zorder=3)
        upper = nshm_mfd['cumulative_annual_rate'] + nshm_mfd['cumulative_std']
        lower = np.maximum(
            nshm_mfd['cumulative_annual_rate'] - nshm_mfd['cumulative_std'],
            1e-8)
        ax.fill_between(nshm_mfd['magnitude'], lower, upper,
                        color=COLORS['nshm23'], alpha=0.15,
                        label='NSHM23 ±1σ')

    if not historical_mfd.empty:
        ax.semilogy(historical_mfd['magnitude'],
                    historical_mfd['cumulative_annual_rate'],
                    '^--', color=COLORS['historical'], linewidth=1.5,
                    markersize=7, alpha=0.85, zorder=4,
                    label='Historical observed (M≥5.5)')

    ax.set_xlabel('Magnitude', fontweight='bold')
    ax.set_ylabel('Cumulative Annual Rate (events/yr)', fontweight='bold')
    ax.set_title('(a) Cumulative MFD', fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9, fontsize=FS(9))
    ax.set_xlim(4.9, 8.6)
    ax.set_ylim(1e-5, 1.0)
    ax.grid(True, which='both', alpha=0.3)

    # ── Panel (b): Incremental MFD ────────────────────────────────
    ax = axes[1]

    ax.semilogy(rsqsim_mfd['magnitude_bin_center'],
                rsqsim_mfd['annual_rate'],
                'o-', color=COLORS['rsqsim'], linewidth=2.5,
                markersize=6, label=rsqsim_label, zorder=3)

    if not nshm_mfd.empty:
        ax.semilogy(nshm_mfd['magnitude'],
                    nshm_mfd['incremental_rate'],
                    's-', color=COLORS['nshm23'], linewidth=2.5,
                    markersize=6, label=nshm_label(nshm_mfd),
                    zorder=3)
        upper = nshm_mfd['incremental_rate'] + nshm_mfd['incremental_std']
        lower = np.maximum(
            nshm_mfd['incremental_rate'] - nshm_mfd['incremental_std'],
            1e-8)
        ax.fill_between(nshm_mfd['magnitude'], lower, upper,
                        color=COLORS['nshm23'], alpha=0.15,
                        label='NSHM23 ±1σ')

    ax.set_xlabel('Magnitude', fontweight='bold')
    ax.set_ylabel('Incremental Annual Rate (events/yr/0.1M)', fontweight='bold')
    ax.set_title('(b) Incremental MFD', fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9, fontsize=FS(9))
    ax.set_xlim(4.9, 8.6)
    ax.set_ylim(1e-6, 1.0)
    ax.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


def compute_rsqsim_cumulative_std(mfd_stats: pd.DataFrame,
                                  target_mags: np.ndarray) -> np.ndarray:
    """
    RSQSim cumulative-rate std, interpolated onto target_mags.

    Mirrors the NSHM23 convention in load_nshm23_mfd: cumulative std at M
    is the sum of incremental std for all bins >= M. mfd_statistics.py bins
    use a different grid than mfd_overall.py bins, so the result is
    interpolated onto whatever magnitude grid the caller needs.
    """
    if mfd_stats.empty:
        return np.zeros_like(target_mags)
    # 2026-11-26: statistics files rebuilt by analysis_2026-11_300km/fix_mfd_statistics.py
    # carry the window-to-window std of the CUMULATIVE rate directly. Use it when present:
    # summing incremental stds ignores the bin-to-bin correlation within a window.
    if 'std_cumulative_rate' in mfd_stats.columns:
        m = mfd_stats.sort_values('magnitude_bin_center')
        return np.interp(target_mags, m['magnitude_bin_center'].values,
                         m['std_cumulative_rate'].values, left=m['std_cumulative_rate'].iloc[0], right=0.0)
    mags = mfd_stats['magnitude_bin_center'].values
    std  = mfd_stats['std_annual_rate'].values
    order = np.argsort(mags)
    mags, std = mags[order], std[order]
    cum_std = np.array([std[i:].sum() for i in range(len(std))])
    return np.interp(target_mags, mags, cum_std, left=cum_std[0], right=0.0)


# ─────────────────────────────────────────────────────────────────────
# Figure 3 — 2×2 MFD Comparison (all four region/mode combinations)
# ─────────────────────────────────────────────────────────────────────

def plot_mfd_comparison_2x2(data_by_region_mode: dict, output_file: Path,
                             window_duration_ky: int = 50, panels=None):
    """
    2×2 publication figure — cumulative MFD for all four region/mode combinations.

    Parameters
    ----------
    data_by_region_mode : dict[(region, mode)] -> (rsqsim_mfd, nshm_mfd, historical_mfd, mfd_stats)
    output_file : Path
    window_duration_ky : int, optional
        Window size used to build RSQSim legend labels (default: 50).
    """
    # panels: which (region, mode) panels to draw, in order. The main text of the paper uses the
    # two sequential panels only -- the random panels are visually indistinguishable and are shown
    # in the supplement as the evidence for that.
    panels = list(panels or _PANEL_ORDER)
    nrow = (len(panels) + 1) // 2
    fig = plt.figure(figsize=(20, 7 * nrow))
    gs = fig.add_gridspec(nrow, 2, hspace=0.28, wspace=0.25, right=0.82)

    shared_handles = None
    shared_labels  = None

    for idx, (region, mode) in enumerate(panels):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])

        panel_label = _PANEL_LABELS[idx]
        subtitle    = make_label(region, mode)

        key = (region, mode)
        if key not in data_by_region_mode:
            ax.text(0.5, 0.5, f'No data\n{subtitle}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=FS(11))
            ax.set_title(f'{panel_label}  {subtitle}', fontweight='bold')
            continue

        rsqsim_mfd, nshm_mfd, historical_mfd, mfd_stats = data_by_region_mode[key]
        rsqsim_label = make_rsqsim_legend_label(mode, window_duration_ky)

        ax.semilogy(rsqsim_mfd['magnitude_bin_center'],
                    rsqsim_mfd['cumulative_annual_rate'],
                    'o-', color=COLORS['rsqsim'], linewidth=2.5,
                    markersize=6, label=rsqsim_label, zorder=3)

        if not mfd_stats.empty:
            rsq_mags  = rsqsim_mfd['magnitude_bin_center'].values
            rsq_rates = rsqsim_mfd['cumulative_annual_rate'].values
            rsq_std   = compute_rsqsim_cumulative_std(mfd_stats, rsq_mags)
            rsq_upper = rsq_rates + rsq_std
            rsq_lower = np.maximum(rsq_rates - rsq_std, 1e-8)
            ax.fill_between(rsq_mags, rsq_lower, rsq_upper,
                            color=COLORS['rsqsim'], alpha=0.15,
                            label='RSQSim ±1σ (windows)')

        if not nshm_mfd.empty:
            ax.semilogy(nshm_mfd['magnitude'],
                        nshm_mfd['cumulative_annual_rate'],
                        's-', color=COLORS['nshm23'], linewidth=2.5,
                        markersize=6, label=nshm_label(nshm_mfd),
                        zorder=3)
            upper = nshm_mfd['cumulative_annual_rate'] + nshm_mfd['cumulative_std']
            lower = np.maximum(
                nshm_mfd['cumulative_annual_rate'] - nshm_mfd['cumulative_std'],
                1e-8)
            ax.fill_between(nshm_mfd['magnitude'], lower, upper,
                            color=COLORS['nshm23'], alpha=0.15,
                            label='NSHM23 ±1σ')

        if not historical_mfd.empty:
            ax.semilogy(historical_mfd['magnitude'],
                        historical_mfd['cumulative_annual_rate'],
                        '^--', color=COLORS['historical'], linewidth=1.5,
                        markersize=7, alpha=0.85, zorder=4,
                        label='Historical observed (M≥5.5)')

        ax.set_xlabel('Magnitude', fontweight='bold')
        ax.set_ylabel('Cumulative Annual Rate (events/yr)', fontweight='bold')
        ax.set_title(f'{panel_label}  {subtitle}', fontweight='bold')
        ax.set_xlim(5.45, 8.6)
        ax.set_ylim(1e-5, 1.0)
        ax.grid(True, which='both', alpha=0.3)

        if idx == 0:
            shared_handles, raw_labels = ax.get_legend_handles_labels()
            # Generic label for the RSQSim line only — applies to both
            # sequential and random panels. The ±1σ band label is left
            # untouched since it doesn't mention a specific mode.
            # The NSHM23 label names panel (a)'s region (LA Basin), but this
            # legend serves the SF panels too, so name both regions.
            shared_labels = [
                f'RSQSim ({window_duration_ky}-ky windows)' if l == rsqsim_label
                else 'NSHM23 (LA Basin / SF Bay Area, total)' if l.startswith('NSHM23 (') and l.endswith(', total)')
                else l
                for l in raw_labels
            ]

    if shared_handles:
        fig.legend(
            shared_handles, shared_labels,
            loc='center left',
            bbox_to_anchor=(0.83, 0.5),
            framealpha=0.9,
            fontsize=FS(10),
        )

    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(Path(output_file).with_suffix('.pdf'),
                bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


# ─────────────────────────────────────────────────────────────────────
# Figure 4 — Per-region variability (sequential top, random bottom)
# ─────────────────────────────────────────────────────────────────────

def compute_cov_ylim(data_by_region_mode: dict,
                     regions=('los_angeles', 'san_francisco'),
                     modes=('sequential', 'random')) -> float:
    """
    Global COV y-axis max across every region/mode panel, so that
    mfd_variability_LA.png and mfd_variability_SF.png (and the
    sequential/random rows within each) share one comparable scale.
    Uses the same validity mask as the plotting code (excludes the
    std_rate == 0 sparse-sample artifact).
    """
    max_cov = 0.0
    for region in regions:
        for mode in modes:
            key = (region, mode)
            if key not in data_by_region_mode:
                continue
            _, mfd_stats, _ = data_by_region_mode[key]
            if mfd_stats.empty:
                continue
            mean_rate = mfd_stats['mean_annual_rate'].values
            std_rate  = mfd_stats['std_annual_rate'].values
            valid = (mean_rate > 1e-10) & (std_rate > 0)
            if 'mean_ruptures_per_window' in mfd_stats.columns:   # 2026-11-26
                valid &= mfd_stats['mean_ruptures_per_window'].values >= 1
            if valid.any():
                max_cov = max(max_cov, (std_rate[valid] / mean_rate[valid] * 100).max())
    return max(max_cov * 1.15, 60)


def plot_mfd_variability_by_region(region: str, data_by_region_mode: dict,
                                   output_file: Path,
                                   window_duration_ky: int = 50,
                                   cov_ylim: float = None,
                                   modes=('sequential', 'random')):
    """
    Two-row variability figure for a single region:
      Row (a) — Sequential windows
      Row (b) — Random windows
    Each row contains: variability sub-panel (left) + COV sub-panel (right).
    Produces mfd_variability_LA.png and mfd_variability_SF.png.

    cov_ylim : float, optional
        Shared COV y-axis max (from compute_cov_ylim) so the two output
        files are visually comparable. If None, each panel scales itself.
    """
    # modes=('sequential',) gives the one-row main-body version (Orig 5, 2026-09-17).
    modes        = list(modes)
    panel_labels = ['(a)', '(b)'][:len(modes)]

    fig = plt.figure(figsize=(20, 8 * len(modes)))
    outer_gs = fig.add_gridspec(len(modes), 1, hspace=0.40)

    for idx, mode in enumerate(modes):
        inner_gs = mgridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer_gs[idx], wspace=0.30,
        )
        ax_var = fig.add_subplot(inner_gs[0, 0])
        ax_cov = fig.add_subplot(inner_gs[0, 1])

        subtitle = make_label(region, mode)
        ax_var.text(-0.08, 1.14, f'{panel_labels[idx]}  {subtitle}',
                    transform=ax_var.transAxes,
                    fontsize=FS(12), fontweight='bold',
                    va='bottom', ha='left', clip_on=False)

        key = (region, mode)
        if key not in data_by_region_mode:
            for ax in (ax_var, ax_cov):
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
            continue

        rsqsim_mfd, mfd_stats, nshm_mfd = data_by_region_mode[key]

        if mfd_stats.empty:
            for ax in (ax_var, ax_cov):
                ax.text(0.5, 0.5, 'No statistics data',
                        ha='center', va='center', transform=ax.transAxes)
            continue

        mags      = mfd_stats['magnitude_bin_center'].values
        mean_rate = mfd_stats['mean_annual_rate'].values
        std_rate  = mfd_stats['std_annual_rate'].values

        # ── Left sub-panel: variability ───────────────────────────
        upper = mean_rate + std_rate
        lower = np.maximum(mean_rate - std_rate, 1e-8)
        ax_var.fill_between(mags, lower, upper,
                            color=COLORS['rsqsim'], alpha=0.20,
                            label='RSQSim ±1σ (windows)')
        ax_var.semilogy(mags, mean_rate,
                        'o-', color=COLORS['rsqsim'], linewidth=2,
                        markersize=5, label='RSQSim mean (per window)', zorder=3)
        ax_var.semilogy(rsqsim_mfd['magnitude_bin_center'],
                        rsqsim_mfd['annual_rate'],
                        's--', color=COLORS['historical'], linewidth=2,
                        markersize=4, alpha=0.8,
                        label='RSQSim overall (all windows)', zorder=2)
        if not nshm_mfd.empty:
            ax_var.semilogy(nshm_mfd['magnitude'],
                            nshm_mfd['incremental_rate'],
                            '-', color=COLORS['nshm23'], linewidth=2,
                            label=nshm_label(nshm_mfd), zorder=3, alpha=0.85)

        ax_var.set_xlabel('Magnitude', fontweight='bold')
        ax_var.set_ylabel('Incremental Annual Rate (events/yr)', fontweight='bold')
        ax_var.set_title(f'MFD Variability ({window_duration_ky}-ky windows)',
                         fontweight='bold', fontsize=FS(10))
        ax_var.legend(loc='upper right', framealpha=0.9, fontsize=FS(8))
        ax_var.set_xlim(5.45, 8.6)
        ax_var.set_ylim(1e-6, 1.0)
        ax_var.grid(True, which='both', alpha=0.3)

        # ── Right sub-panel: COV ──────────────────────────────────
        # std_rate == 0 at the most sparsely-sampled bins (e.g. only 2/15
        # windows with events) is a sampling artifact, not real zero
        # variability — exclude it rather than plotting a false COV=0.
        valid = (mean_rate > 1e-10) & (std_rate > 0)
        # 2026-11-26: bins with fewer than one rupture per window on average (M8.0-8.1:
        # rupture present in 2 of 14 LA windows, 7 of 14 SF) give a CoV dominated by
        # whether a window holds one rupture or none; leave them out of the CoV panel.
        if 'mean_ruptures_per_window' in mfd_stats.columns:
            valid &= mfd_stats['mean_ruptures_per_window'].values >= 1
        cov   = np.where(valid, std_rate / mean_rate * 100, np.nan)

        ax_cov.plot(mags[valid], cov[valid],
                    'o-', color=COLORS['rsqsim'], linewidth=2.5, markersize=5,
                    label='RSQSim (window-to-window)')
        ax_cov.axhline(y=25, color='gray', linestyle='--', linewidth=1.5,
                       label='COV = 25%', zorder=1)
        # 2026-11-27: per-panel y-axis = next 10% above the panel's largest CoV (when no
        # shared limit is passed), so the curve fills the panel. Draw the 50% line only
        # when it is on the axis.
        _ymax = cov_ylim if cov_ylim is not None else (
            10 * np.ceil(np.nanmax(cov[valid]) / 10 + 0.05) if valid.any() else 60)
        if _ymax >= 50:
            ax_cov.axhline(y=50, color='lightcoral', linestyle='--', linewidth=1.5,
                           label='COV = 50%', zorder=1)

        ax_cov.set_xlabel('Magnitude', fontweight='bold')
        ax_cov.set_ylabel('Coefficient of Variation (%)', fontweight='bold')
        ax_cov.set_title('RSQSim Window-to-Window Variability (COV)', fontweight='bold', fontsize=FS(10))
        ax_cov.legend(framealpha=0.9, fontsize=FS(8))
        ax_cov.set_xlim(5.45, (mags[valid].max() + 0.15) if valid.any() else 8.6)
        ax_cov.set_ylim(0, _ymax)
        ax_cov.grid(True, alpha=0.3)

    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(Path(output_file).with_suffix('.pdf'),
                bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


# ─────────────────────────────────────────────────────────────────────
# Figure 5 — 2×2 RSQSim ÷ NSHM23 Cumulative Rate Ratio
# ─────────────────────────────────────────────────────────────────────

def plot_mfd_ratio_2x2(data_by_region_mode: dict, output_file: Path,
                       window_duration_ky: int = 50):
    """
    2×2 publication figure — RSQSim ÷ NSHM23 cumulative rate ratio.

    Ratio > 1 : RSQSim predicts more events than NSHM23 at that magnitude.
    Ratio < 1 : RSQSim predicts fewer events than NSHM23.
    Reference line at 1.0 marks perfect agreement.

    Parameters
    ----------
    data_by_region_mode : dict[(region, mode)] -> (rsqsim_mfd, nshm_mfd, historical_mfd, mfd_stats)
    output_file : Path
    window_duration_ky : int, optional
    """
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.25, right=0.97)

    for idx, (region, mode) in enumerate(_PANEL_ORDER):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])

        panel_label = _PANEL_LABELS[idx]
        subtitle    = make_label(region, mode)
        rsqsim_label = make_rsqsim_legend_label(mode, window_duration_ky)

        key = (region, mode)
        if key not in data_by_region_mode:
            ax.text(0.5, 0.5, f'No data\n{subtitle}',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{panel_label}  {subtitle}', fontweight='bold')
            continue

        rsqsim_mfd, nshm_mfd, _, _ = data_by_region_mode[key]

        if nshm_mfd.empty:
            ax.text(0.5, 0.5, 'No NSHM23 data',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{panel_label}  {subtitle}', fontweight='bold')
            continue

        # Interpolate NSHM23 cumulative rate onto RSQSim magnitude bins
        rsq_mags  = rsqsim_mfd['magnitude_bin_center'].values
        rsq_rates = rsqsim_mfd['cumulative_annual_rate'].values
        nshm_interp = np.interp(
            rsq_mags,
            nshm_mfd['magnitude'].values,
            nshm_mfd['cumulative_annual_rate'].values,
            left=np.nan, right=np.nan,
        )

        # Only plot bins where both are positive and NSHM23 is defined
        valid = (rsq_rates > 0) & (nshm_interp > 0) & np.isfinite(nshm_interp)
        ratio = np.where(valid, rsq_rates / nshm_interp, np.nan)

        # ±1σ uncertainty band on the ratio using NSHM23 std
        nshm_std_interp = np.interp(
            rsq_mags,
            nshm_mfd['magnitude'].values,
            nshm_mfd['cumulative_std'].values,
            left=np.nan, right=np.nan,
        )
        ratio_upper = np.where(
            valid & (nshm_interp - nshm_std_interp > 0),
            rsq_rates / np.maximum(nshm_interp - nshm_std_interp, 1e-12),
            np.nan,
        )
        ratio_lower = np.where(
            valid,
            rsq_rates / (nshm_interp + nshm_std_interp),
            np.nan,
        )

        ax.fill_between(rsq_mags[valid],
                        ratio_lower[valid], ratio_upper[valid],
                        color=COLORS['nshm23'], alpha=0.12,
                        label='Ratio range (NSHM23 ±1σ)')
        ax.plot(rsq_mags[valid], ratio[valid],
                'o-', color=COLORS['rsqsim'], linewidth=2.5,
                markersize=6, label=rsqsim_label, zorder=3)

        # Reference lines
        ax.axhline(y=1.0, color='black',     linestyle='--', linewidth=1.5,
                   label='RSQSim = NSHM23', zorder=2)
        ax.axhline(y=2.0, color='gray',      linestyle=':',  linewidth=1.2,
                   label='2× / 0.5×',       zorder=1)
        ax.axhline(y=0.5, color='gray',      linestyle=':',  linewidth=1.2,
                   zorder=1)

        ax.set_xlabel('Magnitude', fontweight='bold')
        ax.set_ylabel('RSQSim ÷ NSHM23  (cumulative rate)', fontweight='bold')
        ax.set_title(f'{panel_label}  {subtitle}', fontweight='bold')
        ax.set_xlim(4.9, 8.6)
        ax.set_ylim(0, max(np.nanmax(ratio[valid]) * 1.15 if valid.any() else 4, 4))
        ax.legend(loc='upper left', framealpha=0.9, fontsize=FS(9))
        ax.grid(True, alpha=0.3)

    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


# ─────────────────────────────────────────────────────────────────────
# Figure 6 — RSQSim Sequential ÷ Random consistency check (LA, SF)
# ─────────────────────────────────────────────────────────────────────

def plot_mfd_seq_vs_random(data_by_region_mode: dict, output_file: Path):
    """
    1×2 figure — RSQSim Sequential ÷ Random cumulative rate ratio,
    one panel per region. Quantifies how closely the two windowing
    schemes agree for the same underlying catalog; a stationary process
    should converge to ratio ≈ 1 everywhere. Mean/max %% deviation from
    1.0 is annotated directly on each panel.

    Parameters
    ----------
    data_by_region_mode : dict[(region, mode)] -> (rsqsim_mfd, ...)
        Only element [0] (rsqsim_mfd) is used.
    """
    regions = ['los_angeles', 'san_francisco']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, region in zip(axes, regions):
        subtitle = _REGION_MAP.get(region, region.replace('_', ' ').title())
        seq_key, rand_key = (region, 'sequential'), (region, 'random')

        if seq_key not in data_by_region_mode or rand_key not in data_by_region_mode:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(subtitle, fontweight='bold')
            continue

        seq_mfd  = data_by_region_mode[seq_key][0]
        rand_mfd = data_by_region_mode[rand_key][0]

        seq_mags  = seq_mfd['magnitude_bin_center'].values
        seq_rate  = seq_mfd['cumulative_annual_rate'].values
        rand_interp = np.interp(seq_mags,
                                rand_mfd['magnitude_bin_center'].values,
                                rand_mfd['cumulative_annual_rate'].values,
                                left=np.nan, right=np.nan)

        valid = (seq_rate > 0) & (rand_interp > 0) & np.isfinite(rand_interp)
        ratio = np.where(valid, seq_rate / rand_interp, np.nan)

        ax.plot(seq_mags[valid], ratio[valid],
                'o-', color=COLORS['rsqsim'], linewidth=2.5,
                markersize=6, label='Sequential ÷ Random', zorder=3)
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5,
                   label='Perfect agreement', zorder=2)

        pct_dev  = np.abs(ratio[valid] - 1.0) * 100
        mean_pct = pct_dev.mean()
        max_pct  = pct_dev.max()
        ax.text(0.97, 0.95,
                f'Mean deviation: {mean_pct:.1f}%\nMax deviation:  {max_pct:.1f}%',
                transform=ax.transAxes, ha='right', va='top', fontsize=FS(9),
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85,
                         edgecolor='gray'))

        ax.set_xlabel('Magnitude', fontweight='bold')
        ax.set_ylabel('Sequential ÷ Random  (cumulative rate)', fontweight='bold')
        ax.set_title(subtitle, fontweight='bold')
        ax.set_xlim(4.9, 8.6)
        ax.set_ylim(0, max(np.nanmax(ratio[valid]) * 1.2 if valid.any() else 2, 2))
        ax.legend(loc='upper left', framealpha=0.9, fontsize=FS(9))
        ax.grid(True, alpha=0.3)

    # No figure-level title: captions carry it (BSSA art guidelines).
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


# ─────────────────────────────────────────────────────────────────────
# Figure 2 — Window-to-Window Variability
# ─────────────────────────────────────────────────────────────────────

def plot_mfd_variability(rsqsim_mfd: pd.DataFrame,
                         mfd_stats: pd.DataFrame,
                         nshm_mfd: pd.DataFrame,
                         region: str,
                         mode: str,
                         window_duration_ky: int,
                         output_file: Path):
    """
    Two-panel variability figure:
      (a) Mean ± std across windows vs overall MFD and NSHM23
      (b) Coefficient of Variation (COV) by magnitude bin

    Panel (a) title is built dynamically from window_duration_ky.
    """
    if mfd_stats.empty:
        logger.warning("No statistics data — skipping variability plot.")
        return

    label           = make_label(region, mode)
    panel_a_title   = make_variability_panel_title(window_duration_ky)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    mags      = mfd_stats['magnitude_bin_center'].values
    mean_rate = mfd_stats['mean_annual_rate'].values
    std_rate  = mfd_stats['std_annual_rate'].values

    # ── Panel (a): Mean ± std ─────────────────────────────────────
    ax = axes[0]

    upper = mean_rate + std_rate
    lower = np.maximum(mean_rate - std_rate, 1e-8)
    ax.fill_between(mags, lower, upper,
                    color=COLORS['rsqsim'], alpha=0.20,
                    label='RSQSim ±1σ (windows)')
    ax.semilogy(mags, mean_rate,
                'o-', color=COLORS['rsqsim'], linewidth=2,
                markersize=6, label='RSQSim mean (per window)', zorder=3)
    ax.semilogy(rsqsim_mfd['magnitude_bin_center'],
                rsqsim_mfd['annual_rate'],
                's--', color=COLORS['historical'], linewidth=2,
                markersize=5, alpha=0.8,
                label='RSQSim overall (all windows)', zorder=2)

    if not nshm_mfd.empty:
        ax.semilogy(nshm_mfd['magnitude'],
                    nshm_mfd['incremental_rate'],
                    '-', color=COLORS['nshm23'], linewidth=2,
                    label=nshm_label(nshm_mfd), zorder=3, alpha=0.85)

    ax.set_xlabel('Magnitude', fontweight='bold')
    ax.set_ylabel('Incremental Annual Rate (events/yr)', fontweight='bold')
    ax.set_title(panel_a_title, fontweight='bold')   # ← dynamic
    ax.legend(loc='upper right', framealpha=0.9, fontsize=FS(9))
    ax.set_xlim(4.9, 8.6)
    ax.set_ylim(1e-6, 1.0)
    ax.grid(True, which='both', alpha=0.3)

    # ── Panel (b): COV ────────────────────────────────────────────
    ax = axes[1]

    valid = (mean_rate > 1e-10) & (std_rate > 0)
    cov   = np.where(valid, std_rate / mean_rate * 100, np.nan)

    ax.plot(mags[valid], cov[valid],
            'o-', color=COLORS['rsqsim'], linewidth=2.5, markersize=6,
            label='RSQSim (window-to-window)')
    ax.axhline(y=25, color='gray', linestyle='--', linewidth=1.5,
               label='COV = 25%', zorder=1)
    ax.axhline(y=50, color='lightcoral', linestyle='--', linewidth=1.5,
               label='COV = 50%', zorder=1)

    ax.set_xlabel('Magnitude', fontweight='bold')
    ax.set_ylabel('Coefficient of Variation (%)', fontweight='bold')
    ax.set_title('(b) RSQSim Window-to-Window Variability (COV)', fontweight='bold')
    ax.legend(framealpha=0.9, fontsize=FS(9))
    ax.set_xlim(4.9, 8.6)
    ax.set_ylim(0, max(np.nanmax(cov[valid]) * 1.15 if valid.any() else 60, 60))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"✓ Saved: {output_file.name}")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Plot MFD comparison figures (RSQSim vs NSHM23 vs Historical)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # 50-ky sequential
    python plot_mfd.py --data_dir ./mfd_results/50kyr  --region los_angeles \\
        --mode sequential --window_duration_ky 50  --output_dir ./figures/mfd/50kyr

    # 100-ky random
    python plot_mfd.py --data_dir ./mfd_results/100kyr --region los_angeles \\
        --mode random     --window_duration_ky 100 --output_dir ./figures/mfd/100kyr

    # 200-ky sequential with historical catalog
    python plot_mfd.py --data_dir ./mfd_results/200kyr --region los_angeles \\
        --mode sequential --window_duration_ky 200 --output_dir ./figures/mfd/200kyr \\
        --nshm_region 4   --catalog_path data/wmm_104.c2 \\
        --sites_data analysis_results/los_angeles/sequential/arcgis_data_sequential.csv

    # San Francisco
    python plot_mfd.py --data_dir ./mfd_results/50kyr --region san_francisco \\
        --mode sequential --window_duration_ky 50 --nshm_region 6 \\
        --output_dir ./figures/mfd/50kyr
        """
    )
    parser.add_argument('--data_dir', default='./mfd_results/51kyr',
                        help='Directory with RSQSim MFD CSV files from cluster')
    parser.add_argument('--region', default='los_angeles',
                        help='Region name matching cluster output filenames '
                             '(e.g. los_angeles, san_francisco, full_california)')
    parser.add_argument('--mode', default='sequential',
                        choices=['sequential', 'random', 'all'],
                        help='Window mode: sequential, random, or all. '
                             '"all" loads all four LA/SF × sequential/random '
                             'combinations and produces the 2×2 publication '
                             'figures (default: sequential)')
    parser.add_argument('--window_duration_ky', type=int, default=51,
                        help='Window duration in ky used when running mfd.py '
                             '(e.g. 50, 100, 200). Drives all legend and title '
                             'labels so they match the actual analysis. '
                             'Default: 50')
    parser.add_argument('--nshm_dir', default='./data',
                        help='Directory containing branch_regional_supra_nucl_mfds.csv')
    parser.add_argument('--nshm_region', default='4',
                        help="NSHM23 region index string "
                             "(default: '3' = full UCERF CA; "
                             "use '4' for LA Basin, '6' for SF Bay Area)")
    parser.add_argument('--catalog_path', default=None,
                        help='Path to historical .c2 catalog file (optional)')
    parser.add_argument('--sites_data', default=None,
                        help='Path to arcgis_data_sequential.csv (or random). '
                             'Used to automatically derive the spatial bounding box '
                             'for filtering the historical catalog to the same '
                             'footprint as the RSQSim site grid. '
                             'If omitted, the full catalog extent is used '
                             '(rates will be inflated vs RSQSim/NSHM23).')
    parser.add_argument('--output_dir', default='./figures/mfd/51kyr',
                        help='Output directory for figures')
    args = parser.parse_args()

    data_dir   = Path(args.data_dir)
    nshm_dir   = Path(args.nshm_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    region             = args.region.lower()
    mode               = args.mode.lower()
    window_duration_ky = args.window_duration_ky

    # ── 'all' mode: 2×2 multi-region publication figures ─────────
    if mode == 'all':
        _all_nshm_map = {'los_angeles': '4', 'san_francisco': '6'}

        logger.info("=" * 70)
        logger.info("MFD VISUALIZATION — 2×2 MULTI-REGION")
        logger.info("=" * 70)
        logger.info(f"Window duration:   {window_duration_ky} ky")
        logger.info(f"Data dir:          {data_dir}")
        logger.info(f"NSHM dir:          {nshm_dir}")
        logger.info(f"Output dir:        {output_dir}")

        comparison_data  = {}   # (region, mode) -> (rsqsim_mfd, nshm_mfd, historical_mfd, mfd_stats)
        variability_data = {}   # (region, mode) -> (rsqsim_mfd, mfd_stats, nshm_mfd)

        for r, m in _PANEL_ORDER:
            logger.info(f"\n📂 Loading ({r}, {m}) …")
            try:
                r_mfd = load_rsqsim_mfd(data_dir, r, m)
            except FileNotFoundError as exc:
                logger.warning(f"Skipping ({r}, {m}): {exc}")
                continue
            stats = load_mfd_statistics(data_dir, r, m)
            nshm  = load_nshm23_mfd(nshm_dir, region_index=_all_nshm_map[r])
            comparison_data[(r, m)]  = (r_mfd, nshm, pd.DataFrame(), stats)
            variability_data[(r, m)] = (r_mfd, stats, nshm)

        logger.info("\n🎨 Creating 2×2 figures …")

        if comparison_data:
            plot_mfd_comparison_2x2(
                comparison_data,
                output_file=output_dir / 'mfd_comparison_1x2_sequential.png',
                window_duration_ky=window_duration_ky,
                panels=[('los_angeles', 'sequential'), ('san_francisco', 'sequential')],
            )
            plot_mfd_comparison_2x2(
                comparison_data,
                output_file=output_dir / 'mfd_comparison_2x2.png',
                window_duration_ky=window_duration_ky,
            )
            plot_mfd_ratio_2x2(
                comparison_data,
                output_file=output_dir / 'mfd_ratio_2x2.png',
                window_duration_ky=window_duration_ky,
            )
            plot_mfd_seq_vs_random(
                comparison_data,
                output_file=output_dir / 'mfd_seq_vs_random.png',
            )
        if variability_data:
            cov_ylim = compute_cov_ylim(variability_data)
            plot_mfd_variability_by_region(
                'los_angeles', variability_data,
                output_file=output_dir / 'mfd_variability_LA.png',
                window_duration_ky=window_duration_ky,
                cov_ylim=cov_ylim,
            )
            plot_mfd_variability_by_region(
                'san_francisco', variability_data,
                output_file=output_dir / 'mfd_variability_SF.png',
                window_duration_ky=window_duration_ky,
                cov_ylim=cov_ylim,
            )
            # Sequential-only versions for the main body (random rows move to the appendix/text)
            for _reg, _tag in [('los_angeles', 'LA'), ('san_francisco', 'SF')]:
                plot_mfd_variability_by_region(
                    _reg, variability_data,
                    output_file=output_dir / f'mfd_variability_{_tag}_seq.png',
                    window_duration_ky=window_duration_ky,
                    cov_ylim=None,   # 2026-11-27: each paper figure scales its own CoV axis
                    modes=('sequential',),
                )

        logger.info(f"\n✅ Done. Figures saved to: {output_dir}")
        return

    # ── Single region/mode: existing single-panel figures ─────────
    label        = make_label(region, mode)
    rsqsim_label = make_rsqsim_legend_label(mode, window_duration_ky)

    logger.info("=" * 70)
    logger.info("MFD VISUALIZATION")
    logger.info("=" * 70)
    logger.info(f"Label:             {label}")
    logger.info(f"Window duration:   {window_duration_ky} ky")
    logger.info(f"RSQSim label:      {rsqsim_label}")
    logger.info(f"Data dir:          {data_dir}")
    logger.info(f"NSHM dir:          {nshm_dir}")
    logger.info(f"NSHM region:       {args.nshm_region}")
    logger.info(f"Output dir:        {output_dir}")

    # ── RSQSim ───────────────────────────────────────────────────
    logger.info("\n📂 Loading RSQSim data …")
    rsqsim_mfd = load_rsqsim_mfd(data_dir, region, mode)
    mfd_stats  = load_mfd_statistics(data_dir, region, mode)

    # ── NSHM23 ───────────────────────────────────────────────────
    logger.info("\n📂 Loading NSHM23 data …")
    nshm_mfd = load_nshm23_mfd(nshm_dir, region_index=args.nshm_region)

    # ── Historical catalog (optional) ────────────────────────────
    historical_mfd = pd.DataFrame()
    if args.catalog_path:
        catalog_path = Path(args.catalog_path)

        bbox = None
        if args.sites_data:
            logger.info(f"\n📐 Deriving catalog bbox from: {args.sites_data}")
            bbox = bbox_from_sites_data(Path(args.sites_data))
        else:
            logger.warning(
                "\n⚠️  No --sites_data provided. Historical catalog will NOT be "
                "spatially filtered — rates may be inflated relative to "
                "RSQSim/NSHM23 due to larger catalog footprint.\n"
                "   Add: --sites_data analysis_results/{region}/sequential/"
                "arcgis_data_sequential.csv"
            )

        logger.info(f"\n📂 Loading historical catalog: {catalog_path}")
        hist_df        = load_historical_catalog(catalog_path, min_mag=5.0,
                                                 bbox=bbox)
        historical_mfd = compute_historical_mfd(hist_df, min_mag=5.5)
        if not historical_mfd.empty:
            logger.info(f"✓ Historical MFD: {len(historical_mfd)} bins")
    else:
        logger.info("\nℹ️  No historical catalog (use --catalog_path to add one)")

    # ── Figures ───────────────────────────────────────────────────
    logger.info("\n🎨 Creating figures …")

    plot_mfd_comparison(
        rsqsim_mfd, nshm_mfd, historical_mfd,
        region=region, mode=mode,
        window_duration_ky=window_duration_ky,
        output_file=output_dir / f"mfd_comparison_{region}_{mode}.png",
    )

    plot_mfd_variability(
        rsqsim_mfd, mfd_stats, nshm_mfd,
        region=region, mode=mode,
        window_duration_ky=window_duration_ky,
        output_file=output_dir / f"mfd_variability_{region}_{mode}.png",
    )

    logger.info(f"\n✅ Done. Figures saved to: {output_dir}")


if __name__ == '__main__':
    main()