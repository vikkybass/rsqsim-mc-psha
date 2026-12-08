# scripts/run_mean_variance_analysis.py
"""
Run mean and variance analysis for RSQSim PSHA windows.

Supports any intensity measure — just set IM and USGS_FILE below.
Outputs are tagged with the IM name so PGA and SA(0.2) results
never overwrite each other.

Directory structure expected on disk:
  Results/
    {region}/
      {region}_{IM_folder}/     ← e.g. los_angeles_pga, los_angeles_SA(0.2)
        {mode}/                  ← sequential | random
          visualizations/gis/
            hazard_results_for_gis_window_*.csv

Quick reference
---------------
  IM = 'PGA'   → IM_FOLDER = 'los_angeles_pga'
  IM = 'SA0P2' → IM_FOLDER = 'los_angeles_SA(0.2)'

USGS column prefix
------------------
If your USGS CSV has bare return-period columns ('475', '975', '2475')
leave USGS_COL_PREFIX = ''.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.mean_variance_analysis import MeanVarianceAnalysis


# ──────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit here
# ──────────────────────────────────────────────────────────────────────

REGION = 'san_francisco'    # 'los_angeles' | 'san_francisco'
MODE   = 'sequential'       # 'sequential' | 'random'
IM     = 'SA1P0'            # 'PGA' | 'SA0P2' | 'SA1P0' | etc.

# Optional command-line override, so all 12 runs need no hand edits:
#   python scripts/run_mean_variance_analysis.py los_angeles random PGA
if len(sys.argv) == 4:
    REGION, MODE, IM = sys.argv[1], sys.argv[2], sys.argv[3].upper()

# USGS reference file for this IM.
# Default (2026-09-17): NSHM 2023 computed at the exact RSQSim sites
# (nshm2023_run/fetch_exact_site_nshm.py). The old gridded file matched each site to the
# nearest 0.2-degree node, 8-16 km away; set USE_EXACT_SITE_NSHM = False to reproduce that.
USE_EXACT_SITE_NSHM = True
if USE_EXACT_SITE_NSHM:
    USGS_FILE = str(Path(__file__).resolve().parent.parent.parent
                    / 'nshm2023_run' / 'exact_sites' / f'NSHM_exact_{REGION}_{IM}.csv')
else:
    USGS_FILE = f'data/{IM}/NSHM_{IM}.csv'


# Prefix on USGS return-period columns (usually '' for bare '475' etc.)
USGS_COL_PREFIX = ''

# ──────────────────────────────────────────────────────────────────────
# Subfolder name mapping: IM token → folder name under Results/{region}/
# Matches your actual directory names on disk exactly.
# Add a new entry here whenever you add a new IM.
# ──────────────────────────────────────────────────────────────────────
IM_SUBFOLDERS = {
    'PGA':   f'{REGION}_pga',
    'SA0P2': f'{REGION}_SA0.2',
    'SA1P0': f'{REGION}_SA1.0',
    'SA0P3': f'{REGION}_SA0.3',
    'SA0P5': f'{REGION}_SA0.5',
    'SA2P0': f'{REGION}_SA2.0',
    'SA3P0': f'{REGION}_SA3.0',
}

# ──────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent

# Resolve the IM subfolder — falls back to {region}_{IM} if not in the map
_im_subfolder = IM_SUBFOLDERS.get(IM.upper(), f'{REGION}_{IM}')
RESULTS_DIR   = BASE_DIR / 'raw_hazard_data' / REGION / _im_subfolder / MODE
OUTPUT_DIR    = f'analysis_results/{REGION}/{MODE}/{IM}'


def main():
    print(f"\n{'='*60}")
    print(f"  Region      : {REGION}")
    print(f"  IM folder   : {_im_subfolder}")
    print(f"  Mode        : {MODE}")
    print(f"  IM          : {IM}")
    print(f"  Results dir : {RESULTS_DIR}")
    print(f"  USGS file   : {USGS_FILE}")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print(f"{'='*60}")

    # Validate that the results directory actually exists before proceeding
    if not RESULTS_DIR.exists():
        print(f"\n❌ Results directory not found: {RESULTS_DIR}")
        print(f"   Check that IM_SUBFOLDERS['{IM}'] = '{_im_subfolder}' matches your folder name.")
        sys.exit(1)

    # Sequential mode: the 714.5-ky catalog produces 14 complete 50-ky windows
    # plus a partial 15th window (~14.5 ky, 29% complete).  That partial window
    # inflates the ±1σ envelope by ~73% median (up to 270% at some sites) while
    # shifting the mean by only −2.4%.  Cap at 14 to enforce strict methodology.
    # Random mode draws full 50-ky windows so no cap is needed.
    _max_windows = 14 if MODE == 'sequential' else None

    analysis = MeanVarianceAnalysis(
        results_dir=str(RESULTS_DIR),
        mode=MODE,
        usgs_file=USGS_FILE,
        intensity_measure=IM,
        usgs_col_prefix=USGS_COL_PREFIX,
        max_windows=_max_windows,
    )

    analysis.run_complete_analysis(OUTPUT_DIR)

    tag = f"{MODE}_{IM}"
    print("\n✅ Analysis complete!")
    print(f"\nOutput files in  {OUTPUT_DIR}/")
    print(f"  arcgis_data_{tag}.csv        ← spatial data for ArcGIS Pro")
    print(f"      columns: mean_*yr, variance_*yr, ratio_*yr, usgs_sigma_*yr")
    print(f"  summary_statistics_{tag}.csv ← one-row-per-RP summary table")


if __name__ == '__main__':
    main()