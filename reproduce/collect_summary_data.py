"""
Copy the small summary files that reproduce_paper.ipynb reads from a full pipeline run
($RSQSIM_WORK) into reproduce/data/. The files shipped in reproduce/data/ were made this way.

    python reproduce/collect_summary_data.py
"""
import shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import paths as P

OUT = Path(__file__).resolve().parent / "data"
files = []
for region in P.REGIONS:
    for mode in ("sequential", "random"):
        for im in P.IMS:
            files.append((P.arcgis_file(region, im, mode), f"site_hazard/{region}_{mode}_{im}.csv"))
    files.append((P.MFD_RESULTS / f"mfd_statistics_{region}_sequential.csv", f"mfd_statistics_{region}.csv"))
    files.append((P.TABLES / f"mechanism_share_{region}.csv", f"mechanism_share_{region}.csv"))
files.append((P.TABLES / "gridded_share_by_site.csv", "gridded_share_by_site.csv"))
files.append((P.TABLES / "M6p5_comparison_by_site.csv", "M6p5_comparison_by_site.csv"))

for src, dst in files:
    d = OUT / dst
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d)
    print(f"{src}  ->  reproduce/data/{dst}")
