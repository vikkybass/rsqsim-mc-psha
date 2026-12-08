# analysis/

Every step before and after the cluster hazard run. All scripts read and write inside one working
directory, `$RSQSIM_WORK` (default `<repo>/work`). `paths.py` defines its layout, the study-area
sites and polygons, and the window scheme (14 sequential windows of 51,002.42 yr, 100 random
windows, seed 42).

Run the steps in order from the repository root. `reproduce/reproduce_paper.ipynb` lists them
with their run times and the paper tables each one feeds.

| Step | Script | Needs |
|---|---|---|
| 1 | `step1_windows/build_windows.py --selection hazard \| hazard_M6p5 \| mfd` | RSQSim catalog in `$RSQSIM_WORK/rsqsim/` |
| 2 | cluster run (`scripts/`), then `step2_hazard_statistics/run_mean_variance_analysis.py --all` | step 1, step 3 |
| 3 | `step3_nshm2023/fetch_site_hazard.py` | internet |
| 4a | `step4_comparisons/gridded_share.py` | steps 2, 3 |
| 4b | `step4_comparisons/fetch_fault_disagg.py` | 4a, internet |
| 4c | `step4_comparisons/fault_M6p5_hazard.py` | 4b |
| 4d | `step4_comparisons/offfault_comparison.py` | 4a |
| 4e | `step4_comparisons/M6p5_comparison.py` | 4a, 4c, cluster run on the `hazard_M6p5` windows |
| 4f | `step4_comparisons/deaggregation_by_magnitude.py` | step 1 |
| 4g | `step4_comparisons/pallett_creek_recurrence.py` | RSQSim catalog |
| 5 | `step5_figures/run_plot_suite.sh`, `plot_mfd.py`, `plot_study_area.py` | steps 2, 3, `scripts/compute_mfd.py` |

Window CSVs keep the column names of `catalog.csv`, but their `Occurrence Time (s)` column holds
years, which is what the hazard code expects.
