# Cluster run: M >= 6.5 only (Shaw et al. 2018-style comparison), 2026-12-06

## Why
Shaw et al. (2018) compared hazard from on-fault M >= 6.5 ruptures only. The BSSA comparison
uses every M >= 5.0 rupture. This run recomputes the RSQSim-based hazard from the M >= 6.5
ruptures alone, so that it can be compared with the NSHM 2023 fault-system hazard from
M >= 6.5 ruptures (USGS disaggregation, `fetch_nshm_fault_M6p5.py`). It tests the
Discussion hypothesis that the larger 475-yr difference comes from M < 6.5 ruptures.

## Input
`windows/{los_angeles,san_francisco}/sequential/*.csv` (43 MB in total). These are the
14 sequential 300-km windows of `window_rework_2026-11_300km` with only the rows with
`Magnitude >= 6.5` kept. They have the same file names, columns, and mechanism columns.
LA has about 8,400 ruptures per window (5.6% of the full windows), and SF about 8,800 (2.9%).
`build_summary.csv` gives the counts.

## How to run
1. Do NOT put these files in the production windows folder. They have the same names, and the
   outputs would overwrite the 300-km results. Use a separate data dir, e.g.
   `$RSQSIM_WORK_DIR/data/Catalog_4983/windows_M6p5/{los_angeles,san_francisco}/sequential/`,
   and a separate output dir, e.g. `results_M6p5/`.
2. Use the same code (the 300-km pre-filter and the per-rupture mechanism) and the same configs.
   Change only the window and output paths.
3. Run the sequential windows only: 2 study areas x 3 IMTs (PGA, SA0.2, SA1.0) x 14 = 84 jobs.
   Jobs should be about 10-30x faster than the 300-km run.
4. Copy back the same outputs as before (`hazard_results_*`, `summary_*`, `window_metadata_*`,
   and `regional_summary`) to `Results/cluster_run_2026-12_M6p5/`.

## Check
The window duration in `window_metadata_*.txt` comes from the first and last rupture time.
With the M >= 6.5 filter it should still be about 51,000 yr (it changes by < 0.1%).
Compare it with the 300-km metadata.

## Exact steps (added 2026-12-06)
The job script hard-sets RSQSIM_WORK_DIR, and every job also copies its output to
/projects/ebelseismo/$USER/rsqsim_results/<region>/sequential/, which is NOT IMT-specific.
So the safe route is to move the 300-km folders aside, run, and then swap back.
`cluster_prepare_M6p5.sh` and `cluster_restore_M6p5.sh` do this.

1. Upload the two helper scripts (Mac): `scp cluster_*_M6p5.sh olawoyiv@<cluster>:~/rsqsim_mc/`
2. On the cluster: `cd ~/rsqsim_mc && ./cluster_prepare_M6p5.sh`
3. Upload the windows (Mac):
   `scp windows/los_angeles/sequential/*.csv   olawoyiv@<cluster>:/scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows/los_angeles/sequential/`
   `scp windows/san_francisco/sequential/*.csv olawoyiv@<cluster>:/scratch/olawoyiv/rsqsim_data/data/Catalog_4983/windows/san_francisco/sequential/`
4. Check (cluster): 14 files each, minimum magnitude >= 6.5.
5. Submit (cluster): `./scripts/submit_all_imts.sh los_angeles sequential` and the same for `san_francisco`.
6. When `squeue -u $USER` is empty: `./cluster_restore_M6p5.sh`
7. Download (Mac) into `Results/cluster_run_2026-12_M6p5/<region>_<imt>/sequential/`.
