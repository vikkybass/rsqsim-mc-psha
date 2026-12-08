# RSQSim Monte Carlo Probabilistic Seismic Hazard Assessment

[![DOI](https://zenodo.org/badge/github/1130580081.svg)](https://doi.org/10.5281/zenodo.24960983)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A physics-based probabilistic seismic hazard assessment framework that integrates RSQSim earthquake catalogs with ground motion prediction equations (GMPEs) using Monte Carlo sampling methods.

![2,475-year PGA for Los Angeles: RSQSim vs. USGS NSHM 2023](docs/images/LA_PGA_2475yr_RSQSim_vs_NSHM2023.png)

*2,475-year return-period PGA for the Los Angeles study area: (a) RSQSim-based hazard, (b) USGS NSHM 2023, (c–d) absolute and percent difference.*

## 📌 Key Results

- **Benchmarked against the USGS 2023 National Seismic Hazard Model** for Los Angeles (189 sites) and the San Francisco Bay Area (233 sites), for PGA, SA(0.2 s), and SA(1.0 s) at 475-, 975-, and 2475-yr return periods.
- **2475-yr PGA** from the RSQSim catalog is on average 13% below NSHM 2023 in LA and 8% below in the Bay Area. Against the NSHM 2023 fault sources alone (no gridded seismicity) it is 6% lower in LA and 2% higher in the Bay Area.
- **Like-for-like with Shaw et al. (2018):** with only M ≥ 6.5 ruptures in both models, the mean absolute natural-log difference in 2475-yr PGA is 0.12 (LA) and 0.11 (Bay Area), close to the 0.10 they found against UCERF3.
- **Window-to-window uncertainty** of the hazard (14 sequential 51-kyr windows of the 714-kyr catalog) is below 8% at every site, intensity measure, and return period.
- **Runs at scale:** every M ≥ 5 rupture with a slipped patch within 300 km of a site (2.1 million for LA, 4.2 million for the Bay Area over the 14 windows), each with its own faulting mechanism, run as parallel SLURM jobs on an HPC cluster.

📄 Paper in preparation for *BSSA* · 🖼️ Presented at SSA 2026 and ES-SSA 2026

## 🎯 Overview

This project implements a Monte Carlo-based PSHA framework that:

- Uses physics-based RSQSim synthetic earthquake catalogs
- Calculates ground motions using NSHM 2023 compliant GMPE ensembles
- Performs regional seismic hazard analysis with spatial optimization
- Provides comprehensive visualization and statistical analysis tools

**Key Features:**

- ✅ NSHM 2023 standard GMPE ensemble (ASK14, BSSA14, CB14, CY14)
- ✅ Finite-rupture distance calculations (Rrup, Rjb, Rx, Ry0)
- ✅ Optimized spatial indexing for large catalogs (100k+ events)
- ✅ HPC-ready parallel processing with memory management
- ✅ Multi-window temporal analysis for hazard validation

## 📋 Requirements

### Core Dependencies

```text
python >= 3.8
numpy >= 1.20
pandas >= 1.3
scipy >= 1.7
```

### Ground Motion Libraries

```text
pygmm >= 2.0  # Ground Motion Prediction Equations
```

### Spatial & Scientific Computing

```text
pyproj >= 3.0
shapely >= 1.8
```

### HPC & Performance

```text
psutil >= 5.8  # Memory management
joblib >= 1.0  # Parallel processing
```

### Visualization (Optional)

```text
matplotlib >= 3.3
seaborn >= 0.11
cartopy >= 0.20  # For map projections
```

## 🚀 Installation

### Option 1: Clone and Install (Recommended)

```bash
# Clone repository
git clone https://github.com/vikkybass/rsqsim-mc-psha.git
cd rsqsim-mc-psha

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Option 2: Direct Installation

```bash
pip install git+https://github.com/vikkybass/rsqsim-mc-psha.git
```

### Option 3: HPC Cluster Setup

```bash
# Load modules on your HPC system
module load python/3.8
module load gcc/9.3.0

# Create environment in scratch space
cd /scratch/$USER
python -m venv rsqsim_env
source rsqsim_env/bin/activate

# Install with --break-system-packages flag if needed
pip install --break-system-packages -r requirements.txt
```

## 📁 Project Structure

```text
rsqsim-mc-psha/
├── src/                     Hazard calculation (runs on the cluster)
│   ├── gm_simulator_main.py     window-by-window exceedance counting
│   ├── gmpe_adapter.py          per-rupture inputs to the ground motion models
│   ├── gmpe_calculator.py       NGA-West2 ensemble (pygmm)
│   ├── unified_gmpe.py          NSHM 2023 ensemble weights and sigma
│   ├── openquake_adapter.py     optional OpenQuake GMPE backend
│   ├── rupture_geometry.py      finite-rupture distances from RSQSim fault patches
│   ├── scenario_builder.py      earthquake scenario construction
│   ├── new_Ran.py               random sampling of ground-motion residuals
│   ├── memory_manager.py        memory monitoring for large jobs
│   └── aggregate_patch_stats.py fault-patch rupture statistics (Figure 3)
├── scripts/                 Cluster drivers (SLURM) and the MFD calculation
├── configs/                 Study areas, hazard-site grids, ground motion model settings
├── analysis/                Everything before and after the cluster run, in order
│   ├── paths.py                 one working directory ($RSQSIM_WORK) for all steps
│   ├── step1_windows/           window catalogs from the RSQSim catalog
│   ├── step2_hazard_statistics/ window mean, variance, CoV at every site
│   ├── step3_nshm2023/          NSHM 2023 hazard at the same sites (USGS web service)
│   ├── step4_comparisons/       Tables 4 and 5, deaggregation, Pallett Creek
│   └── step5_figures/           all figures
├── reproduce/               Notebook that rebuilds Tables 1–7 from small summary files
├── utility_files/coefficients/  GMPE coefficient tables
└── docs/images/             README figure
```

## 🔧 Configuration

### Basic Regional Configuration

Create a region-specific config file (e.g., `configs/my_region_config.py`):

```python
from configs.config import load_gmpe_config

def load_config(mode="sequential"):
    base_config = load_gmpe_config()
    
    region_config = {
        "region": {
            "name": "my_region",
            "polygon": [...],  # Regional boundary
            "bounds": {...}
        },
        "gmpe": {
            "use_ensemble": True,
            "models": ["ASK14", "BSSA14", "CB14", "CY14"],
            "ensemble_weights": {
                "ASK14": 0.25, "BSSA14": 0.25,
                "CB14": 0.25, "CY14": 0.25
            }
        }
    }
    
    return {**base_config, **region_config}
```

## 📖 Usage

Set one working directory for all data and outputs and put the RSQSim catalog files in it:

```bash
export RSQSIM_WORK=/path/to/work
# $RSQSIM_WORK/rsqsim/: catalog.csv, geometry.flt, catalog.eList, catalog.pList, catalog.dList
```

### 1. Build the window catalogs

```bash
python analysis/step1_windows/build_windows.py --selection hazard   # ruptures within 300 km of a site
python analysis/step1_windows/build_windows.py --selection mfd      # ruptures nucleating in the WGCEP polygon
```

Copy `$RSQSIM_WORK/windows/hazard/<region>/<mode>/` to the windows directory that
`configs/<region>_config.py` names on the cluster.

### 2. Run the hazard calculation on the cluster

```bash
export RSQSIM_MAIL_USER=you@example.edu        # SLURM notifications (optional)
./scripts/submit_all_imts.sh los_angeles sequential
./scripts/resubmit_failed.sh los_angeles sequential --imt SA0P2 --queue long --dry-run
squeue -u $USER
```

Each window is one job. Copy the results back to `$RSQSIM_WORK/raw_hazard_data/<region>/<region>_<pga|SA0.2|SA1.0>/<mode>/`.

### 3. Analyse

Steps 2 to 5 in `analysis/` run on a laptop. `reproduce/reproduce_paper.ipynb` lists every
command in order.

## 📄 Reproducing the BSSA manuscript

`reproduce/reproduce_paper.ipynb` rebuilds Tables 1–7 of the manuscript (*Physics-Based
Probabilistic Seismic Hazard Analysis Using RSQSim Synthetic Catalogs: Comparison with the USGS
National Seismic Hazard Model 2023 for Los Angeles and San Francisco*) in a few seconds from the
summary files in `reproduce/data/`, and checks every value against the printed paper. It also
lists the full pipeline, step by step.

To check a full rerun, run the pipeline, then `python reproduce/collect_summary_data.py`, then the
notebook.

| Step | Script | Paper item |
|---|---|---|
| 1 | `analysis/step1_windows/build_windows.py` (`hazard`, `hazard_M6p5`, `mfd`) | Table 1, all inputs |
| 2a | `scripts/submit_all_imts.sh` → `src/gm_simulator_main.py` (cluster) | all hazard results |
| 2b | `scripts/compute_mfd.py` | Table 2, Figures 4–6 |
| 2c | `analysis/step2_hazard_statistics/run_mean_variance_analysis.py --all` | Tables 3, 6, 7 |
| 3 | `analysis/step3_nshm2023/fetch_site_hazard.py` | NSHM 2023 comparison values |
| 4a–c | `analysis/step4_comparisons/gridded_share.py`, `fetch_fault_disagg.py`, `fault_M6p5_hazard.py` | Tables 4, 5 |
| 4d–e | `analysis/step4_comparisons/offfault_comparison.py`, `M6p5_comparison.py` | Tables 4, 5 |
| 4f–g | `analysis/step4_comparisons/deaggregation_by_magnitude.py`, `pallett_creek_recurrence.py` | Discussion |
| 5 | `analysis/step5_figures/run_plot_suite.sh`, `plot_mfd.py`, `plot_study_area.py`; `src/aggregate_patch_stats.py` (Figure 3) | Figures |

## 🔬 Scientific Background

### Monte Carlo PSHA Framework

This implementation follows the methodology of:

- **Shaw et al. (2025)**: RSQSim-based Monte Carlo hazard assessment
- **Ebel & Kafka (1999)**: Monte Carlo seismic hazard framework
- **USGS NSHM 2023**: Ground motion model ensemble weighting

### Ground Motion Prediction Equations

Four NGA-West2 models are used in ensemble:

- **ASK14** (Abrahamson, Silva & Kamai, 2014)
- **BSSA14** (Boore, Stewart, Seyhan & Atkinson, 2014)
- **CB14** (Campbell & Bozorgnia, 2014)
- **CY14** (Chiou & Youngs, 2014)

Equal weights (0.25 each) follow NSHM 2023 standard practice.

### Distance Metrics

Finite-rupture distance calculations include:

- **Rrup**: Closest distance to rupture plane
- **Rjb**: Joyner-Boore distance (surface projection)
- **Rx**: Site coordinate along strike
- **Ry0**: Site coordinate perpendicular to strike

## ⚡ Performance Optimization

- Window-level parallelization: one SLURM job per window, 100+ concurrent jobs
- Site-level parallelization within a window
- Per-rupture distance pre-filter before the exact rupture-distance calculation
- Memory monitoring with psutil and adaptive batch processing

## 📊 Output Files

The cluster run writes, for each window, the ground motion at three return periods at every site:

```text
<output_dir>/visualizations/gis/hazard_results_for_gis_window_NNNN.csv
    Longitude, Latitude, GM at 2.0% in 50yr (g), GM at 5.0% in 50yr (g), GM at 10.0% in 50yr (g)
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@software{rsqsim_mc_psha,
  author = {Victor Olawoyin},
  title = {RSQSim Monte Carlo Probabilistic Seismic Hazard Assessment},
  year = {2025},
  url = {https://github.com/vikkybass/rsqsim-mc-psha}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Boston College Weston Observatory**: Research support
- **SCEC RSQSim**: Earthquake simulation framework
- **USGS**: National Seismic Hazard Model standards
- **PyGMM**: Ground motion prediction equation library

## 📧 Contact

**Victor T. Olawoyin** · PhD Candidate, Earth and Environmental Sciences, Boston College (Weston Observatory)

[LinkedIn](https://www.linkedin.com/in/victor-olawoyin-87b164a0/) · [GitHub](https://github.com/vikkybass)

Project Link: [https://github.com/vikkybass/rsqsim-mc-psha](https://github.com/vikkybass/rsqsim-mc-psha)

---

**Note**: This is research software under active development. For production use, please validate results against established seismic hazard models.
