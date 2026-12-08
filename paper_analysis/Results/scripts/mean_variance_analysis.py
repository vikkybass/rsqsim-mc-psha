# src/analysis/mean_variance_analysis.py
"""
Mean and variance analysis across multiple windows.
Supports any intensity measure (PGA, SA(0.2), SA(1.0), etc.)
by passing intensity_measure= at construction time.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import re
from scipy.spatial import cKDTree


class MeanVarianceAnalysis:
    """
    Analyze mean and variance of hazard estimates across multiple time windows.

    Key metrics:
    - Mean: Our best estimate (center of probability distribution)
    - Variance: Width of distribution (uncertainty from temporal sampling)
    - USGS position: Is USGS within our variance? Above or below our mean?

    The intensity_measure parameter controls:
    - Output file naming  (arcgis_data_sequential_SA0P2.csv etc.)
    - Summary table labels
    - USGS column lookup (must match columns in your USGS CSV)

    Example
    -------
    >>> ana = MeanVarianceAnalysis(
    ...     results_dir='Results/los_angeles/sequential',
    ...     mode='sequential',
    ...     usgs_file='data/SA0P2/NSHM_SA0P2.csv',
    ...     intensity_measure='SA0P2',           # label only
    ...     usgs_col_prefix='',                  # USGS columns are bare '475', '975', '2475'
    ... )
    """

    # Return periods we care about and their exceedance probability label
    RETURN_PERIODS = {475: '10%', 975: '5%', 2475: '2%'}

    def __init__(
        self,
        results_dir: str,
        mode: str,
        usgs_file: str,
        intensity_measure: str = 'PGA',
        usgs_col_prefix: str = '',
        max_windows: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        results_dir : str
            Path to Results/{region}/{mode}/ directory.
        mode : str
            'sequential' or 'random'.
        usgs_file : str
            Path to USGS NSHM CSV file.
        intensity_measure : str
            Label for the IM being analysed, e.g. 'PGA', 'SA0P2', 'SA1P0'.
            Used only for output file naming and printed labels.
        usgs_col_prefix : str
            Prefix for USGS return-period columns.
            If your USGS CSV has columns '475', '975', '2475' → pass ''.
            If it has columns 'pga_475', 'pga_975', 'pga_2475' → pass 'pga_'.
        max_windows : int or None
            If set, load only the first max_windows GIS files (sorted
            alphabetically by filename).  Use max_windows=14 for sequential
            mode to exclude the partial 15th window (~14.5 ky out of 50 ky)
            that the 714.5-ky catalog produces.  That partial window inflates
            the ±1σ envelope by ~73 % median (up to 270 % at some sites)
            without contributing meaningful epistemic variance; the mean shift
            is −2.4 % (negligible).  Dropping it restores strict 14×50-ky
            methodology.  See dissertation §3.x for quantitative justification.
        """
        self.results_dir = Path(results_dir)
        self.mode = mode
        self.usgs_file = usgs_file
        self.intensity_measure = intensity_measure
        self.usgs_col_prefix = usgs_col_prefix
        self.max_windows = max_windows

        # GIS CSV column names for each return period
        # These match what your pipeline writes for any IM.
        self.gis_col_mapping = {
            475:  'GM at 10.0% in 50yr (g)',
            975:  'GM at 5.0% in 50yr (g)',
            2475: 'GM at 2.0% in 50yr (g)',
        }

        self.all_windows: Optional[pd.DataFrame] = None
        self.usgs_data:   Optional[pd.DataFrame] = None
        self.results:     Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_all_windows(self) -> pd.DataFrame:
        """Load all window GIS CSV files and concatenate."""
        print(f"\nLoading {self.mode} windows [{self.intensity_measure}] from {self.results_dir}")

        gis_dir = self.results_dir / 'visualizations' / 'gis'
        pattern = "hazard_results_for_gis_window_*.csv"

        files = sorted(gis_dir.glob(pattern)) if gis_dir.exists() else \
                sorted(self.results_dir.glob(pattern))

        if not files:
            raise FileNotFoundError(
                f"No GIS CSV files matching '{pattern}' found under {self.results_dir}"
            )

        if self.max_windows is not None and len(files) > self.max_windows:
            n_dropped = len(files) - self.max_windows
            print(f"max_windows={self.max_windows}: dropping {n_dropped} trailing file(s) "
                  f"(partial window exclusion)")
            files = files[:self.max_windows]

        print(f"Found {len(files)} window files")

        window_dfs = []
        for i, filepath in enumerate(files, 1):
            match = re.search(r'window_(\d+)', filepath.name)
            window_num = match.group(1) if match else str(i)
            print(f"  Loading window {window_num} ({i}/{len(files)})")

            df = pd.read_csv(filepath)

            # Verify expected columns exist
            missing = [c for c in self.gis_col_mapping.values() if c not in df.columns]
            if missing:
                raise ValueError(
                    f"Window file {filepath.name} is missing columns: {missing}\n"
                    f"Available columns: {df.columns.tolist()}"
                )

            n_before = len(df)
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            if (dropped := n_before - len(df)):
                print(f"    Dropped {dropped} rows with inf/NaN values")

            df['window'] = window_num
            window_dfs.append(df)

        self.all_windows = pd.concat(window_dfs, ignore_index=True)

        print(f"\nTotal rows   : {len(self.all_windows):,}")
        print(f"Unique sites : {self.all_windows.groupby(['Longitude', 'Latitude']).ngroups:,}")
        print(f"Windows      : {self.all_windows['window'].nunique()}")
        print(f"Lon range    : {self.all_windows['Longitude'].min():.2f} "
              f"→ {self.all_windows['Longitude'].max():.2f}")
        print(f"Lat range    : {self.all_windows['Latitude'].min():.2f} "
              f"→ {self.all_windows['Latitude'].max():.2f}")

        return self.all_windows

    def load_usgs_data(self) -> pd.DataFrame:
        """Load and region-filter USGS NSHM reference data."""
        print(f"\nLoading USGS data [{self.intensity_measure}] from {self.usgs_file}")

        usgs = pd.read_csv(self.usgs_file)

        # Verify USGS return-period columns
        expected_usgs_cols = [f"{self.usgs_col_prefix}{rp}" for rp in self.RETURN_PERIODS]
        missing = [c for c in expected_usgs_cols if c not in usgs.columns]
        if missing:
            raise ValueError(
                f"USGS file is missing columns: {missing}\n"
                f"Available columns: {usgs.columns.tolist()}\n"
                f"Adjust usgs_col_prefix= if your columns have a different prefix."
            )

        print(f"Total USGS sites : {len(usgs):,}")
        print(f"USGS Lon range   : {usgs['lon'].min():.2f} → {usgs['lon'].max():.2f}")
        print(f"USGS Lat range   : {usgs['lat'].min():.2f} → {usgs['lat'].max():.2f}")

        # Filter to RSQSim region with 1° buffer
        if self.all_windows is not None:
            lon_min = self.all_windows['Longitude'].min() - 1.0
            lon_max = self.all_windows['Longitude'].max() + 1.0
            lat_min = self.all_windows['Latitude'].min() - 1.0
            lat_max = self.all_windows['Latitude'].max() + 1.0
            usgs = usgs[
                (usgs['lon'] >= lon_min) & (usgs['lon'] <= lon_max) &
                (usgs['lat'] >= lat_min) & (usgs['lat'] <= lat_max)
            ].copy()
            print(f"USGS sites in region : {len(usgs):,}")

        self.usgs_data = usgs
        return usgs

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def compute_statistics(self) -> pd.DataFrame:
        """Compute per-site mean, variance, std, min, max across windows."""
        print("\nComputing statistics across windows...")

        grouped = self.all_windows.groupby(['Longitude', 'Latitude'])
        records = []

        for (lon, lat), grp in grouped:
            rec: dict = {'Longitude': lon, 'Latitude': lat, 'n_windows': len(grp)}

            for rp, col in self.gis_col_mapping.items():
                vals = grp[col].values
                rec[f'mean_{rp}yr']     = np.mean(vals)
                rec[f'variance_{rp}yr'] = np.var(vals, ddof=1)
                rec[f'std_{rp}yr']      = np.std(vals, ddof=1)
                rec[f'min_{rp}yr']      = np.min(vals)
                rec[f'max_{rp}yr']      = np.max(vals)

            records.append(rec)

        results_df = pd.DataFrame(records)

        # Drop sites with too few windows (variance would be NaN)
        min_windows = 2
        n_before = len(results_df)
        results_df = results_df[results_df['n_windows'] >= min_windows].copy()
        if (dropped := n_before - len(results_df)):
            print(f"Dropped {dropped} sites with fewer than {min_windows} windows")

        print(f"Statistics computed for {len(results_df):,} sites")

        print(f"\nCoefficient of Variation ({self.intensity_measure}, window-to-window):")
        for rp, prob in self.RETURN_PERIODS.items():
            cov = (results_df[f'std_{rp}yr'] / results_df[f'mean_{rp}yr']).mean()
            print(f"  {prob} in 50yr ({rp} yr RP): {cov:.2%}")

        self.results = results_df
        return results_df

    # ------------------------------------------------------------------
    # USGS comparison
    # ------------------------------------------------------------------

    def compare_with_usgs(self, max_distance_km: float = 20.0) -> pd.DataFrame:
        """
        Nearest-neighbour spatial match to USGS, then compute bias metrics.

        Parameters
        ----------
        max_distance_km : float
            Sites farther than this from any USGS grid point are dropped.
        """
        print(f"\nComparing {self.intensity_measure} with USGS (max match dist = {max_distance_km} km)...")

        usgs_coords    = self.usgs_data[['lon', 'lat']].values
        rsqsim_coords  = self.results[['Longitude', 'Latitude']].values

        tree = cKDTree(usgs_coords)
        distances, indices = tree.query(rsqsim_coords)
        distances_km = distances * 100  # degree → rough km

        print(f"Match distances  →  mean {distances_km.mean():.2f} km, "
              f"median {np.median(distances_km):.2f} km, "
              f"max {distances_km.max():.2f} km")

        comparison = self.results.copy()
        comparison['usgs_distance_km'] = distances_km

        for rp in self.RETURN_PERIODS:
            usgs_col = f"{self.usgs_col_prefix}{rp}"
            comparison[f'usgs_{rp}yr'] = self.usgs_data.iloc[indices][usgs_col].values

        # Distance filter
        n_before = len(comparison)
        comparison = comparison[comparison['usgs_distance_km'] <= max_distance_km].copy()
        print(f"Matched {len(comparison)}/{n_before} sites "
              f"({100*len(comparison)/n_before:.1f}%) within {max_distance_km} km")

        # Derived comparison columns
        for rp in self.RETURN_PERIODS:
            mean_col = f'mean_{rp}yr'
            usgs_col = f'usgs_{rp}yr'
            std_col  = f'std_{rp}yr'

            comparison[f'diff_{rp}yr']                = comparison[mean_col] - comparison[usgs_col]
            comparison[f'ratio_{rp}yr']               = comparison[mean_col] / comparison[usgs_col]
            comparison[f'usgs_sigma_{rp}yr']          = (
                (comparison[usgs_col] - comparison[mean_col]) / comparison[std_col]
            )
            comparison[f'usgs_within_1sigma_{rp}yr']  = np.abs(comparison[f'usgs_sigma_{rp}yr']) <= 1.0
            comparison[f'usgs_within_2sigma_{rp}yr']  = np.abs(comparison[f'usgs_sigma_{rp}yr']) <= 2.0
            comparison[f'usgs_position_{rp}yr']       = np.where(
                comparison[usgs_col] > comparison[mean_col], 'above', 'below'
            )

        self.results = comparison
        return comparison

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def save_for_arcgis(self, output_file: str):
        """Write ArcGIS-ready CSV with all comparison columns."""
        print(f"\nSaving ArcGIS export → {output_file}")

        cols = ['Longitude', 'Latitude', 'n_windows', 'usgs_distance_km']
        for rp in self.RETURN_PERIODS:
            cols += [
                f'mean_{rp}yr', f'std_{rp}yr', f'variance_{rp}yr',
                f'min_{rp}yr',  f'max_{rp}yr',
                f'usgs_{rp}yr', f'diff_{rp}yr', f'ratio_{rp}yr',
                f'usgs_sigma_{rp}yr',
                f'usgs_within_1sigma_{rp}yr', f'usgs_within_2sigma_{rp}yr',
                f'usgs_position_{rp}yr',
            ]

        self.results[cols].to_csv(output_file, index=False)
        print(f"Saved {len(self.results):,} sites")

    def create_summary_table(self) -> pd.DataFrame:
        """One-row-per-return-period summary of bias and variance metrics."""
        rows = []
        for rp, prob in self.RETURN_PERIODS.items():
            rows.append({
                'IM':                       self.intensity_measure,
                'Probability in 50yr':      prob,
                'Return Period (yr)':        rp,
                'Our Mean (g)':             self.results[f'mean_{rp}yr'].mean(),
                'USGS Mean (g)':            self.results[f'usgs_{rp}yr'].mean(),
                'Mean Difference (g)':      self.results[f'diff_{rp}yr'].mean(),
                'Mean Ratio (ours/USGS)':   self.results[f'ratio_{rp}yr'].mean(),
                'Median Ratio':             self.results[f'ratio_{rp}yr'].median(),
                '% USGS within ±1σ':        100 * self.results[f'usgs_within_1sigma_{rp}yr'].mean(),
                '% USGS within ±2σ':        100 * self.results[f'usgs_within_2sigma_{rp}yr'].mean(),
                '% USGS above our mean':    100 * (self.results[f'usgs_position_{rp}yr'] == 'above').mean(),
                'Mean Variance':            self.results[f'variance_{rp}yr'].mean(),
                'Mean Std Dev (g)':         self.results[f'std_{rp}yr'].mean(),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Top-level runner
    # ------------------------------------------------------------------

    def run_complete_analysis(self, output_dir: str) -> pd.DataFrame:
        """Load data, compute statistics, compare with USGS, save all outputs."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 70)
        print(f"MEAN AND VARIANCE ANALYSIS  |  {self.mode.upper()}  |  {self.intensity_measure}")
        print("=" * 70)

        self.load_all_windows()
        self.load_usgs_data()
        self.compute_statistics()
        self.compare_with_usgs()

        # IM-tagged output file names so PGA and SA0P2 outputs never collide
        tag = f"{self.mode}_{self.intensity_measure}"
        self.save_for_arcgis(str(output_path / f'arcgis_data_{tag}.csv'))

        summary = self.create_summary_table()
        summary.to_csv(output_path / f'summary_statistics_{tag}.csv',
                       index=False, float_format='%.4f')

        print("\n" + "=" * 70)
        print("SUMMARY STATISTICS")
        print("=" * 70)
        print(summary.to_string(index=False))

        print("\n" + "=" * 70)
        print("KEY FINDINGS")
        print("=" * 70)

        for _, row in summary.iterrows():
            print(f"\n{row['IM']}  |  {row['Probability in 50yr']} in 50yr  "
                  f"({row['Return Period (yr)']} yr RP):")
            print(f"  Our mean  : {row['Our Mean (g)']:.3f} g")
            print(f"  USGS mean : {row['USGS Mean (g)']:.3f} g")
            ratio = row['Mean Ratio (ours/USGS)']
            direction = "LOWER" if ratio < 1.0 else "HIGHER"
            pct = abs(1 - ratio) * 100
            print(f"  Ratio     : {ratio:.3f}  (RSQSim is {pct:.1f}% {direction} than USGS)")
            print(f"  USGS within ±1σ : {row['% USGS within ±1σ']:.1f}% of sites")
            print(f"  USGS within ±2σ : {row['% USGS within ±2σ']:.1f}% of sites")
            print(f"  Mean variance   : {row['Mean Variance']:.6f}")

        print("\n" + "=" * 70)
        print(f"Outputs saved to: {output_path}")
        print("=" * 70 + "\n")

        return self.results


if __name__ == '__main__':
    print("mean_variance_analysis module loaded")