#!/usr/bin/env python3
"""
Re-partition the RSQSim Catalog 4983 window catalogs into 14 equal sequential
windows that tile the FULL catalog span, plus 100 random windows of the same
length.

Replaces the old 14 x 50,000 yr scheme, which covered only 700,000 yr and
discarded the trailing ~14 kyr.

    old:  14 x 50,000.00 yr  -> 700,000 yr, 14,034 yr discarded
    new:  14 x 51,002.42 yr  -> 714,034 yr, nothing discarded

Two things about the input data that are easy to get wrong:

1. The `Occurrence Time (s)` column in the per-window CSVs is MISLABELED - the
   values are already in YEARS. Do not divide by seconds_per_year. (The
   statewide catalog.csv IS in seconds; that asymmetry is the trap.)
2. Window boundaries are defined on a COMMON time axis across regions, taken
   from the statewide catalog, not from each region's own first/last event.
   That is what keeps LA and SF directly comparable.

Usage:
    python repartition_windows.py                 # both regions, writes CSVs
    python repartition_windows.py --dry-run       # validate only, no writes
    python repartition_windows.py --region los_angeles
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# --- Statewide catalog span -------------------------------------------------
# Measured from Results/data/RSQSim/catalog.csv over all 12,378,131 events.
# That file is genuinely in seconds; converted here once, with the pipeline's
# own constant (rsqsim_api/io/rsqsim_constants.py).
SECONDS_PER_YEAR = 31557600.0
T_MIN_SECONDS = 2.0503082798829338e12
T_MAX_SECONDS = 2.4583502521416797e13

T_START = T_MIN_SECONDS / SECONDS_PER_YEAR      # 64,970.35 yr
T_END = T_MAX_SECONDS / SECONDS_PER_YEAR        # 779,004.19 yr
CATALOG_SPAN = T_END - T_START                  # 714,033.80 yr

N_SEQUENTIAL = 14
N_RANDOM = 100
RANDOM_SEED = 42
WINDOW_LENGTH = CATALOG_SPAN / N_SEQUENTIAL     # 51,002.42 yr

TIME_COL = "Occurrence Time (s)"                # values are YEARS despite label

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(REPO, "data", "RSQSim")
OUT_ROOT = os.path.join(REPO, "window_rework_2026-08", "windows")

REGIONS = ["los_angeles", "san_francisco"]
PREFIX = {"los_angeles": "los_angeles", "san_francisco": "san_francisco"}


def load_full_region_catalog(region):
    """Concatenate sequential windows 1-15, which together hold every event."""
    pattern = os.path.join(SRC_ROOT, region, "sequential", f"*_seq_window_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no window files matched {pattern}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    return df, len(files)


def sequential_edges():
    edges = T_START + np.arange(N_SEQUENTIAL + 1) * WINDOW_LENGTH
    edges[-1] = T_END          # kill float drift so the last window closes exactly
    return edges


def random_starts(rng):
    return rng.uniform(T_START, T_END - WINDOW_LENGTH, size=N_RANDOM)


def slice_window(df, t0, t1, inclusive_end):
    t = df[TIME_COL].to_numpy()
    mask = (t >= t0) & (t <= t1) if inclusive_end else (t >= t0) & (t < t1)
    return df.loc[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=REGIONS, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    regions = [args.region] if args.region else REGIONS

    print(f"catalog span : {T_START:,.2f} -> {T_END:,.2f} yr  ({CATALOG_SPAN:,.2f} yr)")
    print(f"scheme       : {N_SEQUENTIAL} x {WINDOW_LENGTH:,.2f} yr sequential"
          f"  +  {N_RANDOM} x {WINDOW_LENGTH:,.2f} yr random (seed {RANDOM_SEED})")
    print(f"old scheme   : {N_SEQUENTIAL} x 50,000.00 yr -> discarded "
          f"{CATALOG_SPAN - N_SEQUENTIAL * 50000:,.0f} yr\n")

    edges = sequential_edges()
    failures = []

    for region in regions:
        df, n_src = load_full_region_catalog(region)
        total = len(df)
        tmin, tmax = df[TIME_COL].min(), df[TIME_COL].max()
        print(f"=== {region} ===")
        print(f"  source      : {n_src} window files, {total:,} events")
        print(f"  event range : {tmin:,.1f} -> {tmax:,.1f} yr")

        if tmin < T_START - 1 or tmax > T_END + 1:
            failures.append(f"{region}: events fall outside the statewide span")

        # ---- sequential ----
        seq_dir = os.path.join(OUT_ROOT, region, "sequential")
        if not args.dry_run:
            os.makedirs(seq_dir, exist_ok=True)
        assigned = 0
        print(f"  {'win':>3} {'start_yr':>12} {'end_yr':>12} {'events':>9}")
        for k in range(N_SEQUENTIAL):
            last = k == N_SEQUENTIAL - 1
            w = slice_window(df, edges[k], edges[k + 1], inclusive_end=last)
            assigned += len(w)
            if not args.dry_run:
                out = os.path.join(seq_dir, f"{PREFIX[region]}_seq_window_{k+1:04d}.csv")
                w.to_csv(out, index=False)
            if k < 3 or last:
                print(f"  {k+1:>3} {edges[k]:>12,.1f} {edges[k+1]:>12,.1f} {len(w):>9,}")
            elif k == 3:
                print(f"  {'...':>3}")

        # every event must land in exactly one window
        if assigned != total:
            failures.append(f"{region}: {total - assigned:,} events unassigned "
                            f"({assigned:,} of {total:,})")
            print(f"  ✗ event conservation FAILED: {assigned:,} of {total:,}")
        else:
            print(f"  ✓ event conservation: all {total:,} events assigned exactly once")

        # ---- random ----
        rng = np.random.default_rng(RANDOM_SEED)
        starts = random_starts(rng)
        rnd_dir = os.path.join(OUT_ROOT, region, "random")
        if not args.dry_run:
            os.makedirs(rnd_dir, exist_ok=True)
        counts = []
        for i, s in enumerate(starts):
            w = slice_window(df, s, s + WINDOW_LENGTH, inclusive_end=False)
            counts.append(len(w))
            if not args.dry_run:
                out = os.path.join(rnd_dir, f"{PREFIX[region]}_rand_window_{i+1:04d}.csv")
                w.to_csv(out, index=False)
        counts = np.array(counts)
        print(f"  random      : {N_RANDOM} windows, events/window "
              f"min {counts.min():,} med {int(np.median(counts)):,} max {counts.max():,}")

        # a random window should hold about the same as a sequential one
        exp = total / N_SEQUENTIAL
        if abs(counts.mean() - exp) / exp > 0.10:
            failures.append(f"{region}: random windows average "
                            f"{counts.mean():,.0f} events vs sequential {exp:,.0f}")
        else:
            print(f"  ✓ random mean {counts.mean():,.0f} vs sequential {exp:,.0f} "
                  f"({100*(counts.mean()-exp)/exp:+.1f}%)")
        print()

    if failures:
        print("VALIDATION FAILURES:")
        for f in failures:
            print("  ✗", f)
        return 1
    print("all checks passed" + (" (dry run - nothing written)" if args.dry_run
                                 else f"\nwritten to {OUT_ROOT}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
