#!/usr/bin/env python3
"""
Magnitude-Frequency Distribution (MFD) Analysis
Runs on cluster to read RSQSim window catalogs and compute MFD

Similar to Niroula et al. 2025 Figure 4

Usage:
    python compute_mfd.py --region Full_california --mode sequential
    python compute_mfd.py --region Full_california --mode random
    
Output:
    - mfd_overall_{region}_{mode}.csv      (MFD for all/mean windows)
    - mfd_statistics_{region}_{mode}.csv   (per-window variability)
    - catalog_events_{region}_{mode}.parquet
    - mfd_summary_{region}_{mode}.csv

NORMALIZATION NOTES
-------------------
Sequential mode
    Windows are non-overlapping and partition the catalog. Concatenating
    them reconstructs the original catalog exactly. The combined event
    count divided by CATALOG_DURATION (715 ky) gives the correct rate.

Random mode
    Windows are drawn by sampling overlapping intervals, so the same
    physical event can appear in multiple window CSVs. Pooling all
    windows and dividing by CATALOG_DURATION over-counts events by
    roughly (n_windows * window_duration / CATALOG_DURATION).

    FIX: for random mode we compute the MFD for each complete window
    individually (dividing by WINDOW_DURATION = 200 ky per window) and
    then take the mean across windows.  This is statistically equivalent
    to the sequential approach and produces unbiased annual rates.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Dict
import glob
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

DEFAULT_RSQSIM_DATA_DIR = Path('/scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows')

MAG_BINS = np.arange(6.0, 9.5, 0.1)  # 6.0 to 9.4 in 0.1 increments

COL_EVENT_ID  = 'Event ID'
COL_TIME      = 'Occurrence Time (s)'
COL_MAG       = 'Magnitude'
COL_AREA      = 'Area (m^2)'
COL_SLIP      = 'Average Slip (m)'
COL_N_ELEM    = 'Number of Participating Elements'
COL_HYP_LAT   = 'Hypocenter Latitude'
COL_HYP_LON   = 'Hypocenter Longitude'
COL_HYP_DEP   = 'Hypocenter Depth (km)'

WINDOW_DURATION = {
    'sequential': 200000,  # years per window
    'random':     200000,
}

# RSQSim catalog total duration — used ONLY for sequential mode overall MFD
CATALOG_DURATION = 715000  # years (Milner et al. 2021)

# Windows with fewer events than this are treated as partial/truncated
MIN_WINDOW_EVENTS = 1000

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def load_window_catalog(window_file: Path) -> pd.DataFrame:
    """Load a single window catalog CSV."""
    try:
        df = pd.read_csv(window_file)
        logger.info(f"  ✓ Loaded {len(df):,} events from {window_file.name}")
        return df
    except Exception as e:
        logger.warning(f"  ✗ Failed to load {window_file}: {e}")
        return pd.DataFrame()


def load_all_windows(window_dir: Path, region: str, mode: str) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    """
    Load all window catalogs from directory.

    Returns
    -------
    combined_catalog : pd.DataFrame
        All events from all windows concatenated (includes duplicates for
        random mode — do NOT use directly to compute rates in random mode).
    individual_windows : list of pd.DataFrame
        Complete (non-truncated) windows only.  These are the correct
        inputs for per-window statistics and for the random-mode overall MFD.
    """
    logger.info(f"\n📂 Loading windows from: {window_dir}")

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

    individual_windows = []
    all_events         = []
    n_partial          = 0

    for i, window_file in enumerate(window_files):
        df = load_window_catalog(window_file)
        if df.empty:
            continue
        df['window_id'] = i
        all_events.append(df)

        if len(df) < MIN_WINDOW_EVENTS:
            logger.warning(
                f"  ⚠️  Window {i+1} ({window_file.name}) has only {len(df):,} events "
                f"(< {MIN_WINDOW_EVENTS:,} threshold) — treating as partial, "
                f"excluded from per-window statistics."
            )
            n_partial += 1
        else:
            individual_windows.append(df)

    if not all_events:
        raise ValueError(f"No valid data loaded from {len(window_files)} window files")

    combined = pd.concat(all_events, ignore_index=True)

    logger.info(f"\n✅ Loaded {len(combined):,} total events from {len(all_events)} windows")
    logger.info(f"   Complete windows (used for statistics): {len(individual_windows)}")
    logger.info(f"   Partial/truncated windows (excluded from statistics): {n_partial}")
    logger.info(f"   {COL_MAG} range: {combined[COL_MAG].min():.2f} - {combined[COL_MAG].max():.2f}")

    if mode == 'random':
        logger.info(
            f"\n   ⚠️  Random mode: combined_catalog contains duplicated events.\n"
            f"   Overall MFD will be computed as mean across {len(individual_windows)} "
            f"complete windows (each normalised by {WINDOW_DURATION['random']:,} yr)."
        )

    return combined, individual_windows


def compute_mfd_from_catalog(catalog: pd.DataFrame,
                             duration: float,
                             mag_bins: np.ndarray = MAG_BINS,
                             min_mag: float = 6.5) -> pd.DataFrame:
    """
    Compute incremental and cumulative MFD from a single catalog.

    Parameters
    ----------
    catalog  : DataFrame containing COL_MAG column
    duration : observation period in years (used for rate normalisation)
    """
    catalog_filtered = catalog[catalog[COL_MAG] >= min_mag].copy()

    logger.info(f"\n📊 Computing MFD:")
    logger.info(f"   Events M≥{min_mag}: {len(catalog_filtered):,}")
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

    total_annual_rate = mfd['annual_rate'].sum()
    logger.info(f"   Total annual rate (M≥{min_mag}): {total_annual_rate:.4f} events/year")

    valid = mfd['cumulative_annual_rate'] > 0
    if valid.sum() > 3:
        from scipy import stats
        mags     = mfd.loc[valid, 'magnitude_bin_center'].values
        log_rates = np.log10(mfd.loc[valid, 'cumulative_annual_rate'].values)
        slope, intercept, r_value, _, _ = stats.linregress(mags, log_rates)
        b_value = -slope
        logger.info(f"   Estimated b-value: {b_value:.3f} (R²={r_value**2:.3f})")

    return mfd


def compute_overall_mfd(combined_catalog: pd.DataFrame,
                        individual_windows: List[pd.DataFrame],
                        mode: str) -> pd.DataFrame:
    """
    Compute the 'overall' MFD that is saved to mfd_overall_*.csv and used
    in the comparison figure.

    Sequential mode
        Pool all (non-overlapping) windows and divide by CATALOG_DURATION.
        This is equivalent to treating the entire 715-ky run as one catalog.

    Random mode
        Compute the MFD for each complete window independently (dividing by
        WINDOW_DURATION), then return the mean across windows.  This avoids
        the event-duplication bias that occurs when random windows overlap.

    Returns a DataFrame with the same columns as compute_mfd_from_catalog().
    """
    if mode == 'sequential':
        logger.info("\n📊 Overall MFD: sequential mode → pooling all windows / CATALOG_DURATION")
        return compute_mfd_from_catalog(
            combined_catalog,
            duration=CATALOG_DURATION,
            min_mag=6.5,
        )

    # ── Random mode ───────────────────────────────────────────────────────
    logger.info(
        f"\n📊 Overall MFD: random mode → mean across {len(individual_windows)} "
        f"complete windows (each {WINDOW_DURATION['random']:,} yr)"
    )

    window_duration = WINDOW_DURATION['random']
    rate_frames = []

    for i, w_df in enumerate(individual_windows):
        mfd_w = compute_mfd_from_catalog(w_df, duration=window_duration, min_mag=6.5)
        rate_frames.append(
            mfd_w.set_index('magnitude_bin_center')[['annual_rate', 'count']]
              .rename(columns={'annual_rate': f'rate_{i}', 'count': f'count_{i}'})
        )

    rate_df  = pd.concat(rate_frames, axis=1).fillna(0)
    rate_cols = [c for c in rate_df.columns if c.startswith('rate_')]
    mean_rate = rate_df[rate_cols].mean(axis=1)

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
    mean_counts = rate_df[count_cols].mean(axis=1).values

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
    logger.info(f"   Mean annual rate across windows (M≥6.5): {total:.4f} events/year")

    return mfd_overall


def compute_mfd_statistics_by_window(individual_windows: List[pd.DataFrame],
                                     window_duration: float) -> pd.DataFrame:
    """
    Compute MFD for each complete window to quantify temporal variability.
    Each window is normalised by window_duration (not CATALOG_DURATION).
    """
    logger.info(f"\n📈 Computing MFD statistics across {len(individual_windows)} complete windows")

    mfd_list = []
    for i, window_df in enumerate(individual_windows):
        mfd_window = compute_mfd_from_catalog(window_df, duration=window_duration, min_mag=6.5)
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
                'total_complete_windows': len(individual_windows),
            })

    stats_df = pd.DataFrame(stats_list)
    logger.info(f"   Computed statistics for {len(stats_df)} magnitude bins")
    return stats_df


def compute_fault_specific_mfd(catalog: pd.DataFrame,
                               duration: float,
                               fault_column: str = 'Parent_Section_Name') -> pd.DataFrame:
    """Compute MFD for individual faults (optional)."""
    if fault_column not in catalog.columns:
        logger.warning(f"Column '{fault_column}' not found, skipping fault-specific MFD")
        return pd.DataFrame()

    logger.info(f"\n🔍 Computing fault-specific MFD")
    fault_mfds = []

    for fault_name in catalog[fault_column].unique():
        fault_events = catalog[catalog[fault_column] == fault_name]
        if len(fault_events) >= 10:
            mfd = compute_mfd_from_catalog(fault_events, duration, min_mag=6.5)
            mfd['fault_name'] = fault_name
            fault_mfds.append(mfd)

    if fault_mfds:
        result = pd.concat(fault_mfds, ignore_index=True)
        logger.info(f"   Computed MFD for {len(fault_mfds)} faults")
        return result
    return pd.DataFrame()


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def run_mfd_analysis(window_dir: Path,
                     output_dir: Path,
                     region: str,
                     region_lower: str,
                     mode: str = 'sequential'):
    """Main MFD analysis workflow."""
    logger.info("="*80)
    logger.info("🎯 MFD ANALYSIS FOR RSQSIM CATALOG")
    logger.info("="*80)
    logger.info(f"Region:           {region}")
    logger.info(f"Mode:             {mode}")
    logger.info(f"Window directory: {window_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(
        f"\nNormalization:\n"
        f"  sequential → pool all windows, divide by CATALOG_DURATION = {CATALOG_DURATION:,} yr\n"
        f"  random     → mean MFD across windows, each divided by WINDOW_DURATION = "
        f"{WINDOW_DURATION['random']:,} yr  (avoids overlap duplication bias)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── STEP 1: Load all windows ──────────────────────────────────────────
    combined_catalog, individual_windows = load_all_windows(window_dir, region_lower, mode)

    # ── STEP 2: Compute overall MFD ───────────────────────────────────────
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Overall MFD")
    logger.info("="*80)

    mfd_overall = compute_overall_mfd(combined_catalog, individual_windows, mode)

    output_file = output_dir / f"mfd_overall_{region_lower}_{mode}.csv"
    mfd_overall.to_csv(output_file, index=False)
    logger.info(f"\n💾 Saved: {output_file}")

    # ── STEP 3: Per-window variability statistics ─────────────────────────
    logger.info("\n" + "="*80)
    logger.info("STEP 2: MFD Variability Across Windows")
    logger.info("="*80)

    # Always normalise per-window statistics by WINDOW_DURATION, not CATALOG_DURATION
    window_duration = WINDOW_DURATION.get(mode, 200000)
    mfd_stats = compute_mfd_statistics_by_window(individual_windows, window_duration)

    output_file = output_dir / f"mfd_statistics_{region_lower}_{mode}.csv"
    mfd_stats.to_csv(output_file, index=False)
    logger.info(f"\n💾 Saved: {output_file}")

    # ── STEP 4: Save full catalog ─────────────────────────────────────────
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
        logger.warning(f"   ⚠️  Expected core columns not found: {missing}")

    logger.info(f"   Saving columns: {key_columns}")
    catalog_subset = combined_catalog[key_columns].copy()

    try:
        output_file = output_dir / f"catalog_events_{region_lower}_{mode}.parquet"
        catalog_subset.to_parquet(output_file, engine='pyarrow',
                                  compression='snappy', index=False)
        logger.info(f"💾 Saved: {output_file}")
    except ImportError:
        output_file = output_dir / f"catalog_events_{region_lower}_{mode}.csv.gz"
        catalog_subset.to_csv(output_file, index=False, compression='gzip')
        logger.info(f"💾 Saved (pyarrow unavailable, using compressed CSV): {output_file}")

    logger.info(f"   File size: {output_file.stat().st_size / 1024**2:.1f} MB")

    # ── STEP 5: Summary statistics ────────────────────────────────────────
    logger.info("\n" + "="*80)
    logger.info("SUMMARY STATISTICS")
    logger.info("="*80)

    # For summary counts: use the MFD overall rates (already correctly normalised)
    # rather than raw combined_catalog counts (which are inflated for random mode).
    if mode == 'random':
        # Derive annual rates from the already-corrected mfd_overall
        def _rate_above(mag_thresh):
            mask = mfd_overall['magnitude_bin_center'] >= mag_thresh
            return mfd_overall.loc[mask, 'annual_rate'].sum()

        summary = {
            'region':                  region,
            'mode':                    mode,
            'total_events_raw':        len(combined_catalog),  # includes duplicates
            'n_windows_total':         len(combined_catalog['window_id'].unique()),
            'n_windows_complete':      len(individual_windows),
            'catalog_duration_years':  CATALOG_DURATION,
            'window_duration_years':   window_duration,
            'min_magnitude':           combined_catalog[COL_MAG].min(),
            'max_magnitude':           combined_catalog[COL_MAG].max(),
            'mean_magnitude':          combined_catalog[COL_MAG].mean(),
            'median_magnitude':        combined_catalog[COL_MAG].median(),
            'normalization_note':      (
                'random mode: rates computed as mean across windows '
                f'(each {window_duration:,} yr), not from pooled catalog'
            ),
        }
        for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
            annual_rate = _rate_above(mag_threshold)
            summary[f'annual_rate_M>={mag_threshold}'] = annual_rate

    else:
        summary = {
            'region':                  region,
            'mode':                    mode,
            'total_events':            len(combined_catalog),
            'n_windows_total':         len(combined_catalog['window_id'].unique()),
            'n_windows_complete':      len(individual_windows),
            'catalog_duration_years':  CATALOG_DURATION,
            'window_duration_years':   window_duration,
            'min_magnitude':           combined_catalog[COL_MAG].min(),
            'max_magnitude':           combined_catalog[COL_MAG].max(),
            'mean_magnitude':          combined_catalog[COL_MAG].mean(),
            'median_magnitude':        combined_catalog[COL_MAG].median(),
            'normalization_note':      (
                f'sequential mode: pooled catalog / CATALOG_DURATION {CATALOG_DURATION:,} yr'
            ),
        }
        for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
            n_events    = len(combined_catalog[combined_catalog[COL_MAG] >= mag_threshold])
            annual_rate = n_events / CATALOG_DURATION
            summary[f'n_events_M>={mag_threshold}']   = n_events
            summary[f'annual_rate_M>={mag_threshold}'] = annual_rate

    summary_df  = pd.DataFrame([summary])
    output_file = output_dir / f"mfd_summary_{region_lower}_{mode}.csv"
    summary_df.to_csv(output_file, index=False)
    logger.info(f"\n💾 Saved: {output_file}")

    logger.info(f"\n📊 FINAL SUMMARY:")
    for mag_threshold in [6.5, 7.0, 7.5, 8.0]:
        rate = summary.get(f'annual_rate_M>={mag_threshold}', float('nan'))
        logger.info(f"   M ≥ {mag_threshold}: {rate:.4f}/yr")

    logger.info("\n" + "="*80)
    logger.info("✅ MFD ANALYSIS COMPLETE!")
    logger.info("="*80)
    logger.info(f"\nOutput files saved to: {output_dir}")
    logger.info(f"   1. mfd_overall_{region_lower}_{mode}.csv")
    logger.info(f"   2. mfd_statistics_{region_lower}_{mode}.csv")
    logger.info(f"   3. catalog_events_{region_lower}_{mode}.parquet")
    logger.info(f"   4. mfd_summary_{region_lower}_{mode}.csv")
    logger.info("\n💡 Next steps:")
    logger.info("   1. Download these CSV files to your local machine")
    logger.info("   2. Run plot_mfd.py to create figures")
    logger.info("   3. Compare with USGS NSHM 2023 MFD")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Compute MFD from RSQSim window catalogs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python compute_mfd.py --region Full_california --mode sequential
    python compute_mfd.py --region Full_california --mode random
    python compute_mfd.py --region los_angeles --mode sequential
    python compute_mfd.py --region san_francisco --mode random
    python compute_mfd.py --region full_california --output_dir ./my_results
        """
    )

    parser.add_argument('--region', type=str, required=True,
                        help='Region name (e.g., Full_california, los_angeles). '
                             'Case-insensitive: normalised to lowercase for path matching.')
    parser.add_argument('--mode', type=str, default='sequential',
                        choices=['sequential', 'random'],
                        help='Window mode (default: sequential)')
    parser.add_argument('--data_dir', type=str,
                        default='/scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows5',
                        help='Base directory containing region folders')
    parser.add_argument('--output_dir', type=str,
                        default='/home/olawoyiv/rsqsim_mc/mfd_results_200kyr',
                        help='Output directory for MFD results')

    args = parser.parse_args()

    region_lower = args.region.lower()
    base_dir     = Path(args.data_dir)
    window_dir   = base_dir / region_lower / args.mode
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not window_dir.exists():
        logger.error(f"❌ Window directory not found: {window_dir}")
        logger.error(f"\nExpected structure:")
        logger.error(f"  {base_dir}/")
        logger.error(f"    └── {region_lower}/")
        logger.error(f"        ├── sequential/")
        logger.error(f"        │   └── {region_lower}_seq_window_*.csv")
        logger.error(f"        └── random/")
        logger.error(f"            └── {region_lower}_rand_window_*.csv")

        if base_dir.exists():
            logger.error(f"\nAvailable regions in {base_dir}:")
            for item in sorted(base_dir.iterdir()):
                if item.is_dir():
                    logger.error(f"  - {item.name}/")

        raise FileNotFoundError(f"Window directory not found: {window_dir}")

    run_mfd_analysis(window_dir, output_dir, args.region, region_lower, mode=args.mode)


if __name__ == '__main__':
    main()