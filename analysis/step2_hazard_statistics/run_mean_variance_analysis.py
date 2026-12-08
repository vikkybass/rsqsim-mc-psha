"""
Step 2. Window mean, variance, and coefficient of variation of the hazard at every site.

Reads the per-window hazard results that the cluster run writes
($RSQSIM_WORK/raw_hazard_data/<region>/<region>_<im folder>/<mode>/visualizations/gis/
hazard_results_for_gis_window_*.csv), compares them with the NSHM 2023 hazard at the
same sites (step 3, $RSQSIM_WORK/nshm2023/sites/NSHM_exact_<region>_<IM>.csv), and writes
$RSQSIM_WORK/analysis_results/<region>/<mode>/<IM>/
    arcgis_data_<mode>_<IM>.csv          one row per site (mean_*yr, variance_*yr, ratio_*yr, ...)
    summary_statistics_<mode>_<IM>.csv   one row per return period

Usage:
    python analysis/step2_hazard_statistics/run_mean_variance_analysis.py REGION MODE IM
    python analysis/step2_hazard_statistics/run_mean_variance_analysis.py --all
e.g.  ... los_angeles sequential PGA
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P
from mean_variance_analysis import MeanVarianceAnalysis


def run(region, mode, im):
    results_dir = P.raw_hazard_dir(region, im, mode)
    usgs_file = P.NSHM_SITES / f"NSHM_exact_{region}_{im}.csv"
    output_dir = P.ANALYSIS_RESULTS / region / mode / im
    print(f"\n{'='*60}\n  {region}  {mode}  {im}\n  hazard : {results_dir}\n"
          f"  NSHM   : {usgs_file}\n  output : {output_dir}\n{'='*60}")
    if not results_dir.exists():
        sys.exit(f"Results directory not found: {results_dir}")
    analysis = MeanVarianceAnalysis(
        results_dir=str(results_dir),
        mode=mode,
        usgs_file=str(usgs_file),
        intensity_measure=im,
        usgs_col_prefix="",
        # 14 sequential windows tile the catalog. The cap guards against a stray extra file.
        max_windows=P.N_SEQUENTIAL if mode == "sequential" else None,
    )
    analysis.run_complete_analysis(str(output_dir))


if __name__ == "__main__":
    if sys.argv[1:] == ["--all"]:
        for region in P.REGIONS:
            for mode in ("sequential", "random"):
                for im in P.IMS:
                    run(region, mode, im)
    elif len(sys.argv) == 4:
        run(sys.argv[1], sys.argv[2], sys.argv[3].upper())
    else:
        sys.exit(__doc__)
