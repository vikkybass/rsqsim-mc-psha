"""
Shared paths for the analysis pipeline.

Every analysis script reads and writes inside one working directory, WORK.
Set it with the environment variable RSQSIM_WORK (default: <repo>/work):

    export RSQSIM_WORK=/path/to/work

Layout of WORK (each folder is created by the step named on the right):

    rsqsim/                       RSQSim catalog files (input, see analysis/README.md)
    windows/hazard/               step 1  ruptures within 300 km of a hazard site
    windows/hazard_M6p5/          step 1  the same windows, M >= 6.5 only
    windows/mfd/                  step 1  ruptures nucleating inside the study-area polygon
    raw_hazard_data/              cluster per-window hazard results (hazard windows)
    raw_hazard_data_M6p5/         cluster per-window hazard results (M >= 6.5 windows)
    mfd_results/                  cluster scripts/compute_mfd.py output (mfd windows)
    analysis_results/             step 2  window mean, variance, CoV per site
    nshm2023/                     step 3  NSHM 2023 hazard from the USGS web service
    tables/                       step 4  comparison tables
    figures/                      step 5  figures
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("RSQSIM_WORK", REPO / "work")).expanduser().resolve()

RSQSIM = WORK / "rsqsim"                    # catalog.csv, geometry.flt, catalog.eList/pList/dList
WINDOWS = WORK / "windows"
RAW_HAZARD = WORK / "raw_hazard_data"
RAW_HAZARD_M6P5 = WORK / "raw_hazard_data_M6p5"
MFD_RESULTS = WORK / "mfd_results"
ANALYSIS_RESULTS = WORK / "analysis_results"
NSHM = WORK / "nshm2023"
NSHM_SITES = NSHM / "sites"                 # NSHM_exact_<region>_<IM>.csv, json_cache/, cities/
NSHM_DISAGG = NSHM / "disagg"
TABLES = WORK / "tables"
FIGURES = WORK / "figures"

REGIONS = ["los_angeles", "san_francisco"]
IMS = ["PGA", "SA0P2", "SA1P0"]
# Folder names the cluster run uses for each intensity measure
RAW_IM_FOLDER = {"PGA": "pga", "SA0P2": "SA0.2", "SA1P0": "SA1.0"}

# Catalog time span and windows (catalog.csv times are seconds)
SECONDS_PER_YEAR = 31557600.0
T_START = 2.0503082798829338e12 / SECONDS_PER_YEAR      # 64,970.35 yr
T_END = 2.4583502521416797e13 / SECONDS_PER_YEAR        # 779,004.19 yr
N_SEQUENTIAL, N_RANDOM, RANDOM_SEED = 14, 100, 42
WINDOW_YR = (T_END - T_START) / N_SEQUENTIAL            # 51,002.42 yr


def raw_hazard_dir(region, im, mode="sequential"):
    """Cluster output for one study area, intensity measure, and windowing mode."""
    return RAW_HAZARD / region / f"{region}_{RAW_IM_FOLDER[im]}" / mode


def raw_hazard_M6p5_dir(region, im):
    return RAW_HAZARD_M6P5 / f"{region}_{im.lower()}" / "sequential"


def arcgis_file(region, im, mode="sequential"):
    """Step 2 output, one row per hazard site."""
    return ANALYSIS_RESULTS / region / mode / im / f"arcgis_data_{mode}_{im}.csv"


def _region_config(region):
    import logging, sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    logging.disable(logging.INFO)
    try:
        return __import__(f"configs.{region}_config", fromlist=["x"])
    finally:
        logging.disable(logging.NOTSET)


def hazard_sites(region):
    """(lat, lon) arrays of the hazard sites: the 0.1-degree grid inside the study-area
    polygon, generated exactly as the cluster run generates it (189 LA, 233 SF)."""
    import numpy as np
    s = np.array(_region_config(region).generate_grid_sites(0.1))
    return s[:, 0], s[:, 1]


# WGCEP study-area polygons ([lat, lon] vertices): the Los Angeles Basin region of WGCEP (2007)
# and the San Francisco Bay region of WGCEP (2002). The earthquake-rate (MFD) comparison counts
# ruptures whose hypocenter lies inside them. (The hazard-site grid uses the polygons in
# configs/<region>_config.py, which cover the onshore part of each study area.)
WGCEP_POLYGON = {
    "los_angeles": [
        [33.043, -116.303], [32.498, -117.104], [33.577, -117.971], [33.649, -118.429],
        [33.973, -118.658], [34.328, -119.974], [34.619, -119.974], [34.557, -117.132],
        [33.043, -116.303]],
    "san_francisco": [
        [36.890, -121.148], [36.546, -121.422], [36.535, -122.099], [38.489, -123.207],
        [38.652, -123.090], [38.692, -122.243], [38.987, -121.344], [38.376, -121.005],
        [37.503, -121.461], [36.859, -121.135], [36.890, -121.148]],
}
