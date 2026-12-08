#!/usr/bin/env python3
"""
Magnitude-Frequency Distribution (MFD) Analysis  —  CORRECTED VERSION (v2)
Runs on cluster to read RSQSim window catalogs and compute MFD

Similar to Niroula et al. 2025 Figure 4

WHAT CHANGED vs. the previous version (2026-07-02 fix)
-------------------------------------------------------
1. PARTIAL-WINDOW DETECTION IS NOW DURATION-BASED, NOT EVENT-COUNT-BASED.
   The old script flagged a window as "partial" only if it contained fewer
   than MIN_WINDOW_EVENTS (1,000) events. The trailing ~14-kyr remainder of
   the 714.5-kyr catalog contains tens of thousands of events, so it passed
   that filter and was normalised by the full 50-kyr window duration —
   deflating its rates by ~3.5x and contaminating the per-window statistics
   (this is the same partial-15th-window contamination already fixed on the
   hazard side by batch_rerun_sequential.py with max_windows=14).
   Now each window's observed time span (max - min of the occurrence-time
   column) is compared against the nominal window duration; windows spanning
   less than MIN_SPAN_FRACTION (default 0.90) of it are excluded from BOTH
   the per-window statistics AND the sequential overall MFD.

2. SEQUENTIAL OVERALL MFD IS POOLED OVER COMPLETE WINDOWS ONLY and divided
   by (n_complete x window_duration), e.g. 14 x 50,000 = 700,000 yr — the
   same "14 complete windows, tail excluded" convention used everywhere
   else in the dissertation analysis. (The old version pooled all windows,
   including the tail, and divided by CATALOG_DURATION = 715,000 yr.)

3. WINDOW DURATION IS A COMMAND-LINE ARGUMENT (--window_duration, default
   50000 yr to match the dissertation's 50-kyr analysis; the old file was
   hard-wired to 200,000 yr / the windows5 folder).

Output files and columns are IDENTICAL to the previous version, so the
local plot_mfd.py works unchanged.

Usage (dissertation 50-kyr analysis):
    python compute_mfd.py --region los_angeles   --mode sequential
    python compute_mfd.py --region los_angeles   --mode random
    python compute_mfd.py --region san_francisco --mode sequential
    python compute_mfd.py --region san_francisco --mode random

    # other window lengths, e.g. the 200-kyr sensitivity runs:
    python compute_mfd.py --region los_angeles --mode sequential \
        --window_duration 200000 \
        --data_dir /scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows5 \
        --output_dir /home/olawoyiv/rsqsim_mc/mfd_results_200kyr

Output:
    - mfd_overall_{region}_{mode}.csv      (MFD for all/mean windows)
    - mfd_statistics_{region}_{mode}.csv   (per-window variability)
    - catalog_events_{region}_{mode}.parquet
    - mfd_summary_{region}_{mode}.csv

NORMALIZATION NOTES
-------------------
Sequential mode
    Complete windows are non-overlapping. Pooling them and dividing by
    (n_complete_windows x window_duration) gives unbiased annual rates
    with the incomplete tail excluded.

Random mode
    Windows are drawn by sampling overlapping intervals, so the same
    physical event can appear in multiple window CSVs. Pooling all
    windows and dividing by the catalog duration over-counts events.

    FIX (unchanged from previous version): for random mode we compute the
    MFD for each complete window individually (dividing by window_duration
    per window) and then take the mean across windows. This is
    statistically equivalent to the sequential approach and produces
    unbiased annual rates.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

# 5.0 to 9.4 in 0.1 increments. The M5.0 floor is what the 2026-08-13 cluster run
# actually used (its outputs start at bin centre 5.05); this local copy had
# drifted back to 6.0 and would silently truncate Figures 1.4-1.6 if rerun.
MAG_BINS = np.arange(5.0, 9.5, 0.1)

COL_EVENT_ID  = 'Event ID'
COL_TIME      = 'Occurrence Time (s)'   # NOTE: values are in YEARS in the
                                        # window CSVs despite the "(s)" label
COL_MAG       = 'Magnitude'
COL_AREA      = 'Area (m^2)'
COL_SLIP      = 'Average Slip (m)'
COL_N_ELEM    = 'Number of Participating Elements'
COL_HYP_LAT   = 'Hypocenter Latitude'
COL_HYP_LON   = 'Hypocenter Longitude'
COL_HYP_DEP   = 'Hypocenter Depth (km)'

# Default nominal window duration (years). Overridable with --window_duration.
# 714,033.8-yr catalog / 14 non-overlapping windows.
DEFAULT_WINDOW_DURATION = 51002.42

# A window is treated as COMPLETE only if its observed event-time span covers
# at least this fraction of the nominal window duration. Under the 14 x 51,002.42
# yr scheme the windows tile the catalog exactly, so all 14 should pass and none
# should be excluded - if any window is reported partial, that is a bug signal,
# not the old 14-kyr tail (which no longer exists).
MIN_SPAN_FRACTION = 0.90

# Secondary sanity guard only (a truly empty/corrupt file); the primary
# partial-window test is now duration-based.
MIN_WINDOW_EVENTS = 10

# RSQSim catalog total duration — reported in the summary for reference only
# (no longer used for rate normalisation).
# Measured from catalog.csv: (t_max - t_min) over 12,378,131 events, divided by
# seconds_per_year = 31557600.0 (365.25 d, the constant this pipeline uses
# everywhere). Milner et al. (2021) report 714,516 yr under a 365.0-day-year
# convention; the two agree to 0.07%. Use the code's own convention so that
# 714,033.8 / 14 reproduces the window length exactly.
CATALOG_DURATION = 714033.8

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def load_window_catalog(window_file: Path) -> pd.DataFrame:
    """Load a single window catalog CSV."""
    try:
        df = pd.read_csv(window_file)
        logger.info(f"  Loaded {len(df):,} events from {window_file.name}")
        return df
    except Exception as e:
        logger.warning(f"  Failed to load {window_file}: {e}")
        return pd.DataFrame()


def window_time_span(df: pd.DataFrame) -> float:
    """Observed duration of a window (years) from its event times."""
    if COL_TIME not in df.columns or len(df) < 2:
        return 0.0
    return float(df[COL_TIME].max() - df[COL_TIME].min())


def load_all_windows(window_dir: Path, region: str, mode: str,
                     window_duration: float,
                     min_span_fraction: float = MIN_SPAN_FRACTION
                     ) -> Tuple[pd.DataFrame, List[pd.DataFrame], int]:
    """
    Load all window catalogs from directory.

    Returns
    -------
    combined_catalog : pd.DataFrame
        All events from all windows concatenated, INCLUDING partial windows
        (kept for the archived event catalog; includes duplicates for random
        mode — never used directly to compute rates).
    complete_windows : list of pd.DataFrame
        Complete windows only (observed span >= min_span_fraction x nominal
        duration). These are the only inputs used for rate calculations.
    n_partial : int
        Number of windows excluded as partial/truncated.
    """
    logger.info(f"\nLoading windows from: {window_dir}")

    mode_prefix  = 'seq' if mode == 'sequential' else 'rand'
    file_pattern = f"{region}_{mode_prefix}_window_*.csv"
    window_files = sorted(window_dir.glob(file_pattern))

    if not window_files:
        file_pattern_alt = f"{region}_window_*.csv"
        window_files = sorted(window_dir.glob(file_pattern_alt))
        if not window_files:
            raise FileNotFoundError(
                f"No window files found in {window_dir}\n"
                f"Tried patterns: {file_pattern}, {file_pattern_alt}"
            )

    logger.info(f"Found {len(window_files)} window files matching pattern: {file_pattern}")

    min_span = min_span_fraction * window_duration
    complete_windows = []
    all_events       = []
    n_partial        = 0

    for i, window_file in enumerate(window_files):
        df = load_window_catalog(window_file)
        if df.empty:
            continue
        df['window_id'] = i
        all_events.append(df)

        span = window_time_span(df)
        if span < min_span or len(df) < MIN_WINDOW_EVENTS:
            logger.warning(
                f"  PARTIAL: window {i+1} ({window_file.name}) spans only "
                f"{span:,.0f} yr of the nominal {window_duration:,.0f} yr "
                f"({100*span/window_duration:.0f}% < {100*min_span_fraction:.0f}% "
                f"threshold) — EXCLUDED from all rate calculations."
            )
            n_partial += 1
        else:
            logger.info(
                f"  complete: window {i+1} spans {span:,.0f} yr "
                f"({100*span/window_duration:.1f}% of nominal)"
            )
            complete_windows.append(df)

    if not all_events:
        raise ValueError(f"No valid data loaded from {len(window_files)} window files")

    combined = pd.concat(all_events, ignore_index=True)

    logger.info(f"\nLoaded {len(combined):,} total events from {len(all_events)} windows")
    logger.info(f"   Complete windows (used for ALL rate calculations): {len(complete_windows)}")
    logger.info(f"   Partial/truncated windows (excluded): {n_partial}")
    logger.info(f"   {COL_MAG} range: {combined[COL_MAG].min():.2f} - {combined[COL_MAG].max():.2f}")

    if mode == 'random':
        logger.info(
            f"\n   NOTE random mode: combined_catalog contains duplicated events.\n"
            f"   Overall MFD will be computed as mean across {len(complete_windows)} "
            f"complete windows (each normalised by {window_duration:,.0f} yr)."
        )

    return combined, complete_windows, n_partial


def compute_mfd_from_catalog(catalog: pd.DataFrame,
                             duration: float,
                             mag_bins: np.ndarray = MAG_BINS,
                             min_mag: float = 6.5,
                             verbose: bool = True) -> pd.DataFrame:
    """
    Compute incremental and cumulative MFD from a single catalog.

    Parameters
    ----------
    catalog  : DataFrame containing COL_MAG column
    duration : observation period in years (used for rate normalisation)
    """
    catalog_filtered = catalog[catalog[COL_MAG] >= min_mag].copy()

    if verbose:
        logger.info(f"\nComputing MFD:")
        logger.info(f"   Events M>={min_mag}: {len(catalog_filtered):,}")
        logger.info(f"   Duration: {duration:,.0f} years")

    counts, bin_edges = np.histogram(catalog_filtered[COL_MAG], bins=mag_bins)
    bin_centers       = (bin_edges[:-1] + bin_edges[1:]) / 2
    annual_rates      = counts / duration
    cumulative_rates  = np.array([counts[i:].sum() / duration for i in range(len(counts))])

    mfd = pd.DataFrame({
        'magnitude_bin_center': bin_centers,
        'magnitude_bin_min':    bin_edges[:-1],
        'magnitude_bin_max':    bin_edges[1:],
        'count':                counts,
        'annual_rate':          annual_rates,
        'cumulative_annual_rate': cumulative_rates,
    })

    mfd = mfd[mfd['count'] > 0].copy()

    if verbose:
        total_annual_rate = mfd['annual_rate'].sum()
        logger.info(f"   Total annual rate (M>={min_mag}): {total_annual_rate:.4f} events/year")

        valid = mfd['cumulative_annual_rate'] > 0
        if valid.sum() > 3:
            from scipy import stats
            mags      = mfd.loc[valid, 'magnitude_bin_center'].values
            log_rates = np.log10(mfd.loc[valid, 'cumulative_annual_rate'].values)
            slope, intercept, r_value, _, _ = stats.linregress(mags, log_rates)
            b_value = -slope
            logger.info(f"   Estimated b-value: {b_value:.3f} (R2={r_value**2:.3f})")

    return mfd


def compute_overall_mfd(complete_windows: List[pd.DataFrame],
                        mode: str,
                        window_duration: float) -> pd.DataFrame:
    """
    Compute the 'overall' MFD that is saved to mfd_overall_*.csv and used
    in the comparison figure.

    Sequential mode
        Pool the COMPLETE (non-overlapping) windows and divide by
        (n_complete x window_duration). Partial windows are excluded, so
        for the 50-kyr dissertation analysis this is 14 x 50,000 =
        700,000 yr.

    Random mode
        Compute the MFD for each complete window independently (dividing by
        window_duration), then return the mean across windows. This avoids
        the event-duplication bias that occurs when random windows overlap.

    Returns a DataFrame with the same columns as compute_mfd_from_catalog().
    """
    if mode == 'sequential':
        n = len(complete_windows)
        total_duration = n * window_duration
        logger.info(
            f"\nOverall MFD: sequential mode — pooling {n} complete windows "
            f"/ ({n} x {window_duration:,.0f} yr = {total_duration:,.0f} yr)"
        )
        pooled = pd.concat(complete_windows, ignore_index=True)
        return compute_mfd_from_catalog(
            pooled,
            duration=total_duration,
            min_mag=6.5,
        )

    # -- Random mode --------------------------------------------------------
    logger.info(
        f"\nOverall MFD: random mode — mean across {len(complete_windows)} "
        f"complete windows (each {window_duration:,.0f} yr)"
    )

    rate_frames = []
    for i, w_df in enumerate(complete_windows):
        mfd_w = compute_mfd_from_catalog(w_df, duration=window_duration,
                                         min_mag=6.5, verbose=False)
        rate_frames.append(
            mfd_w.set_index('magnitude_bin_center')[['annual_rate', 'count']]
              .rename(columns={'annual_rate': f'rate_{i}', 'count': f'count_{i}'})
        )

    rate_df   = pd.concat(rate_frames, axis=1).fillna(0)
    rate_cols = [c for c in rate_df.columns if c.startswith('rate_')]
    mean_rate = rate_df[rate_cols].mean(axis=1).sort_index()

    # Rebuild a standard MFD DataFrame
    mag_centers = mean_rate.index.values
    rates       = mean_rate.values

    # Cumulative: sum rates from bin i onwards
    cumulative_rates = np.array([rates[i:].sum() for i in range(len(rates))])

    # Reconstruct bin edges from centers (0.1-wide bins)
    bin_min = mag_centers - 0.05
    bin_max = mag_centers + 0.05

    # Mean count (informational only)
    count_cols  = [c for c in rate_df.columns if c.startswith('count_')]
    mean_counts = rate_df[count_cols].mean(axis=1).sort_index().values

    mfd_overall = pd.DataFrame({
        'magnitude_bin_center':   mag_centers,
        'magnitude_bin_min':      bin_min,
        'magnitude_bin_max':      bin_max,
        'count':                  mean_counts,          # mean count per window
        'annual_rate':            rates,
        'cumulative_annual_rate': cumulative_rates,
    })

    # Drop bins where mean rate is effectively zero
    mfd_overall = mfd_overall[mfd_overall['annual_rate'] > 0].copy()

    total = mfd_overall['annual_rate'].sum()
    logger.info(f"   Mean annual rate across windows (M>=6.5): {total:.4f} events/year")

    return mfd_overall


def compute_mfd_statistics_by_window(complete_windows: List[pd.DataFrame],
                                     window_duration: float) -> pd.DataFrame:
    """
    Compute MFD for each complete window to quantify temporal variability.
    Each window is normalised by window_duration. Partial windows never
    reach this function.
    """
    logger.info(f"\nComputing MFD statistics across {len(complete_windows)} complete windows")

    mfd_list = []
    for i, window_df in enumerate(complete_windows):
        mfd_window = compute_mfd_from_catalog(window_df, duration=window_duration,
                                              min_mag=6.5, verbose=False)
        mfd_window['window_id'] = i
        mfd_list.append(mfd_window)

    mfd_all_windows = pd.concat(mfd_list, ignore_index=True)

    stats_list = []
    for mag_bin in MAG_BINS[:-1]:
        bin_data = mfd_all_windows[
            np.abs(mfd_all_windows['magnitude_bin_center'] - mag_bin) < 0.06
        ]
        if len(bin_data) > 0:
            stats_list.append({
                'magnitude_bin_center':  mag_bin,
                'mean_annual_rate':      bin_data['annual_rate'].mean(),
                'std_annual_rate':       bin_data['annual_rate'].std(),
                'median_annual_rate':    bin_data['annual_rate'].median(),
                'min_annual_rate':       bin_data['annual_rate'].min(),
                'max_annual_rate':       bin_data['annual_rate'].max(),
                'n_windows_with_events': len(bin_data),
                'total_complete_windows': len(complete_windows),
            })

    stats_df = pd.DataFrame(stats_list)
    logger.info(f"   Computed statistics for {len(stats_df)} magnitude bins")
    return stats_df


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def run_mfd_analysis(window_dir: Path,
                     output_dir: Path,
                     region: str,
                     region_lower: str,
                     mode: str = 'sequential',
                     window_duration: float = DEFAULT_WINDOW_DURATION,
                     min_span_fraction: float = MIN_SPAN_FRACTION):
    """Main MFD analysis workflow."""
    logger.info("="*80)
    logger.info("MFD ANALYSIS FOR RSQSIM CATALOG  (v2: duration-based partial-window fix)")
    logger.info("="*80)
    logger.info(f"Region:            {region}")
    logger.info(f"Mode:              {mode}")
    logger.info(f"Window duration:   {window_duration:,.0f} yr (nominal)")
    logger.info(f"Complete if span >= {100*min_span_fraction:.0f}% of nominal duration")
    logger.info(f"Window directory:  {window_dir}")
    logger.info(f"Output directory:  {output_dir}")
    logger.info(
        f"\nNormalization:\n"
        f"  sequential -> pool COMPLETE windows, divide by n_complete x window_duration\n"
        f"  random     -> mean MFD across complete windows, each divided by\n"
        f"                window_duration (avoids overlap duplication bias)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # -- STEP 1: Load all windows -------------------------------------------
    combined_catalog, complete_windows, n_partial = load_all_windows(
        window_dir, region_lower, mode, window_duration, min_span_fraction)

    if not complete_windows:
        raise ValueError("No complete windows found — check --window_duration "
                         "against the actual window files.")

    # -- STEP 2: Compute overall MFD ----------------------------------------
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Overall MFD")
    logger.info("="*80)

    mfd_overall = compute_overall_mfd(complete_windows, mode, window_duration)

    output_file = output_dir / f"mfd_overall_{region_lower}_{mode}.csv"
    mfd_overall.to_csv(output_file, index=False)
    logger.info(f"\nSaved: {output_file}")

    # -- STEP 3: Per-window variability statistics ---------------------------
    logger.info("\n" + "="*80)
    logger.info("STEP 2: MFD Variability Across Windows")
    logger.info("="*80)

    mfd_stats = compute_mfd_statistics_by_window(complete_windows, window_duration)

    output_file = output_dir / f"mfd_statistics_{region_lower}_{mode}.csv"
    mfd_stats.to_csv(output_file, index=False)
    logger.info(f"\nSaved: {output_file}")

    # -- STEP 4: Save full catalog -------------------------------------------
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Saving Full Event Catalog")
    logger.info("="*80)

    logger.info(f"   Catalog columns: {list(combined_catalog.columns)}")

    desired_cols = [
        COL_EVENT_ID, COL_TIME, COL_MAG, COL_AREA, COL_SLIP,
        COL_N_ELEM, COL_HYP_LAT, COL_HYP_LON, COL_HYP_DEP,
        'window_id'
    ]
    key_columns = [col for col in desired_cols if col in combined_catalog.columns]

    missing = [col for col in [COL_EVENT_ID, COL_TIME, COL_MAG]
               if col not in combined_catalog.columns]
    if missing:
        logger.warning(f"   Expected core columns not found: {missing}")

    logger.info(f"   Saving columns: {key_columns}")
    catalog_subset = combined_catalog[key_columns].copy()

    try:
        output_file = output_dir / f"catalog_events_{region_lower}_{mode}.parquet"
        catalog_subset.to_parquet(output_file, engine='pyarrow',
                                  compression='snappy', index=False)
        logger.info(f"Saved: {output_file}")
    except ImportError:
        output_file = output_dir / f"catalog_events_{region_lower}_{mode}.csv.gz"
        catalog_subset.to_csv(output_file, index=False, compression='gzip')
        logger.info(f"Saved (pyarrow unavailable, using compressed CSV): {output_file}")

    logger.info(f"   File size: {output_file.stat().st_size / 1024**2:.1f} MB")

    # -- STEP 5: Summary statistics ------------------------------------------
    logger.info("\n" + "="*80)
    logger.info("SUMMARY STATISTICS")
    logger.info("="*80)

    n_complete     = len(complete_windows)
    total_duration = n_complete * window_duration
    pooled_complete = pd.concat(complete_windows, ignore_index=True)

    summary = {
        'region':                  region,
        'mode':                    mode,
        'total_events_all_files':  len(combined_catalog),   # incl. partial windows
        'total_events_complete':   len(pooled_complete),
        'n_windows_total':         len(combined_catalog['window_id'].unique()),
        'n_windows_complete':      n_complete,
        'n_windows_partial':       n_partial,
        'window_duration_years':   window_duration,
        'analysis_duration_years': total_duration,
        'catalog_duration_years':  CATALOG_DURATION,        # reference only
        'min_magnitude':           pooled_complete[COL_MAG].min(),
        'max_magnitude':           pooled_complete[COL_MAG].max(),
        'mean_magnitude':          pooled_complete[COL_MAG].mean(),
        'median_magnitude':        pooled_complete[COL_MAG].median(),
    }

    if mode == 'random':
        summary['normalization_note'] = (
            'random mode: rates computed as mean across complete windows '
            f'(each {window_duration:,.0f} yr), not from pooled catalog'
        )
        def _rate_above(mag_thresh):
            mask = mfd_overall['magnitude_bin_center'] >= mag_thresh
            return mfd_overall.loc[mask, 'annual_rate'].sum()
        for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
            summary[f'annual_rate_M>={mag_threshold}'] = _rate_above(mag_threshold)
    else:
        summary['normalization_note'] = (
            f'sequential mode: pooled {n_complete} complete windows / '
            f'{total_duration:,.0f} yr (partial tail excluded)'
        )
        for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
            n_events    = len(pooled_complete[pooled_complete[COL_MAG] >= mag_threshold])
            annual_rate = n_events / total_duration
            summary[f'n_events_M>={mag_threshold}']    = n_events
            summary[f'annual_rate_M>={mag_threshold}'] = annual_rate

    summary_df  = pd.DataFrame([summary])
    output_file = output_dir / f"mfd_summary_{region_lower}_{mode}.csv"
    summary_df.to_csv(output_file, index=False)
    logger.info(f"\nSaved: {output_file}")

    logger.info(f"\nFINAL SUMMARY:")
    logger.info(f"   Complete windows: {n_complete}   Partial excluded: {n_partial}")
    for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
        rate = summary.get(f'annual_rate_M>={mag_threshold}', float('nan'))
        logger.info(f"   M >= {mag_threshold}: {rate:.4f}/yr")

    logger.info("\n" + "="*80)
    logger.info("MFD ANALYSIS COMPLETE (v2)")
    logger.info("="*80)
    logger.info(f"\nOutput files saved to: {output_dir}")
    logger.info(f"   1. mfd_overall_{region_lower}_{mode}.csv")
    logger.info(f"   2. mfd_statistics_{region_lower}_{mode}.csv")
    logger.info(f"   3. catalog_events_{region_lower}_{mode}.parquet")
    logger.info(f"   4. mfd_summary_{region_lower}_{mode}.csv")
    logger.info("\nNext steps:")
    logger.info("   1. Download the CSV files to the local machine (Results/mfd_results/50kyr)")
    logger.info("   2. Run plot_mfd.py to recreate Figures 4, 6, and 7")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Compute MFD from RSQSim window catalogs (v2, partial-window fix)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (dissertation 50-kyr analysis):
    python compute_mfd.py --region los_angeles   --mode sequential
    python compute_mfd.py --region los_angeles   --mode random
    python compute_mfd.py --region san_francisco --mode sequential
    python compute_mfd.py --region san_francisco --mode random
        """
    )

    parser.add_argument('--region', type=str, required=True,
                        help='Region name (e.g., Full_california, los_angeles). '
                             'Case-insensitive: normalised to lowercase for path matching.')
    parser.add_argument('--mode', type=str, default='sequential',
                        choices=['sequential', 'random'],
                        help='Window mode (default: sequential)')
    parser.add_argument('--window_duration', type=float, default=DEFAULT_WINDOW_DURATION,
                        help='Nominal window duration in years '
                             f'(default: {DEFAULT_WINDOW_DURATION:,} for the 50-kyr analysis)')
    parser.add_argument('--min_span_fraction', type=float, default=MIN_SPAN_FRACTION,
                        help='Window counts as complete only if its event-time span '
                             'covers at least this fraction of the nominal duration '
                             f'(default: {MIN_SPAN_FRACTION})')
    parser.add_argument('--data_dir', type=str,
                        default='/scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows',
                        help='Base directory containing region folders '
                             '(default: the 50-kyr windows directory)')
    parser.add_argument('--output_dir', type=str,
                        default='/home/olawoyiv/rsqsim_mc/mfd_results_50kyr',
                        help='Output directory for MFD results')

    args = parser.parse_args()

    region_lower = args.region.lower()
    base_dir     = Path(args.data_dir)
    window_dir   = base_dir / region_lower / args.mode
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not window_dir.exists():
        logger.error(f"Window directory not found: {window_dir}")
        logger.error(f"\nExpected structure:")
        logger.error(f"  {base_dir}/")
        logger.error(f"    +-- {region_lower}/")
        logger.error(f"        +-- sequential/")
        logger.error(f"        |   +-- {region_lower}_seq_window_*.csv")
        logger.error(f"        +-- random/")
        logger.error(f"            +-- {region_lower}_rand_window_*.csv")

        if base_dir.exists():
            logger.error(f"\nAvailable regions in {base_dir}:")
            for item in sorted(base_dir.iterdir()):
                if item.is_dir():
                    logger.error(f"  - {item.name}/")

        raise FileNotFoundError(f"Window directory not found: {window_dir}")

    run_mfd_analysis(window_dir, output_dir, args.region, region_lower,
                     mode=args.mode,
                     window_duration=args.window_duration,
                     min_span_fraction=args.min_span_fraction)


if __name__ == '__main__':
    main()
