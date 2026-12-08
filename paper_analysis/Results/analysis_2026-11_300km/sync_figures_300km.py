#!/usr/bin/env python3
"""Copy the 300-km-run figures from figures/pubs into the chapter and BSSA folders.

Mapping derived 2026-11-25 by md5-matching every chapter/BSSA figure against the archived
polygon-run figures (_archive_2026-11-25_polygon_run/figures_pubs). The files being replaced
are byte-identical to those archive files, so the old versions remain available there.
MFD figures (chapter 4-7, A9; BSSA 4-6, S13-S14), maps of the study area, patch stats and the
methodology figure use the polygon nucleation catalogs or no hazard data and are not touched.
Map PDFs are not copied into the chapter folder (size, see figure conventions).
Run from Results/:  python3 analysis_2026-11_300km/sync_figures_300km.py [--dry-run]
"""
import os, shutil, sys

P = 'figures/pubs'
LA, SF = f'{P}/sequential_los_angeles', f'{P}/sequential_san_francisco'
CH = 'write_up/chapter_1/PhD_Dissertation_Figures '
BS = 'write_up/BSSA_manuscript'

src = {
    'la_curves': f'{LA}/PGA/hazard_curves/hazard_curves_combined',
    'la_map2475': f'{LA}/PGA/hazard_grid_2475yr',
    'la_var2475': f'{LA}/PGA/variance_grid_2475yr',
    'la_scatter': f'{LA}/combined_scatter',
    'la_spec': f'{LA}/spectral_hazard_curve_DowntownLA',
    'la_map475': f'{LA}/PGA/hazard_grid_475yr',
    'la_map975': f'{LA}/PGA/hazard_grid_975yr',
    'la_sa02': f'{LA}/SA0P2/hazard_grid_2475yr',
    'la_sa10': f'{LA}/SA1P0/hazard_grid_2475yr',
    'la_svr': f'{P}/seq_vs_random_los_angeles/PGA/seq_vs_random_variance_2475yr',
    'sf_curves': f'{SF}/PGA/hazard_curves/hazard_curves_combined',
    'sf_map2475': f'{SF}/PGA/hazard_grid_2475yr',
    'sf_var2475': f'{SF}/PGA/variance_grid_2475yr',
    'sf_scatter': f'{SF}/combined_scatter',
    'sf_spec': f'{SF}/spectral_hazard_curve_SanFrancisco',
    'sf_map475': f'{SF}/PGA/hazard_grid_475yr',
    'sf_map975': f'{SF}/PGA/hazard_grid_975yr',
    'sf_sa02': f'{SF}/SA0P2/hazard_grid_2475yr',
    'sf_sa10': f'{SF}/SA1P0/hazard_grid_2475yr',
    'sf_svr': f'{P}/seq_vs_random_san_francisco/PGA/seq_vs_random_variance_2475yr',
    'deagg': 'analysis_results/deaggregation_by_magnitude/deaggregation_by_magnitude',
}

copies = []  # (source file, destination file)
# Chapter: PNG always, PDF only for line art that already has a PDF there
chapter = {
    'Figure8_hazard_curves_combined': ('la_curves', True),
    'Figure9_hazard_grid_2475yr': ('la_map2475', False),
    'Figure11_variance_grid_2475yr': ('la_var2475', False),
    'Figure12_combined_scatter': ('la_scatter', True),
    'Figure14_spectral_hazard_curve_DowntownLA': ('la_spec', True),
    'Figure15_hazard_grid_2475yr': ('sf_map2475', False),
    'Figure17_variance_grid_2475yr': ('sf_var2475', False),
    'Figure18_hazard_curves_combined': ('sf_curves', True),
    'Figure19_combined_scatter': ('sf_scatter', True),
    'Figure21_spectral_hazard_curve_SanFrancisco': ('sf_spec', True),
    'Figure23_seq_vs_random_variance_2475yr': ('la_svr', False),
    'Figure25_seq_vs_random_variance_2475yr': ('sf_svr', False),
    'Figure26_deaggregation_by_magnitude': ('deagg', False),
    'FigureA1_LA_pga_hazard_grid_475yr': ('la_map475', False),
    'FigureA2_LA_pga_hazard_grid_975yr': ('la_map975', False),
    'FigureA3_SF_pga_hazard_grid_475yr': ('sf_map475', False),
    'FigureA4_SF_pga_hazard_grid_975yr': ('sf_map975', False),
    'FigureA5_LA_sa0p2_hazard_grid_2475yr': ('la_sa02', False),
    'FigureA6_LA_sa1p0_hazard_grid_2475yr': ('la_sa10', False),
    'FigureA7_SF_sa0p2_hazard_grid_2475yr': ('sf_sa02', False),
    'FigureA8_SF_sa1p0_hazard_grid_2475yr': ('sf_sa10', False),
}
for name, (k, pdf) in chapter.items():
    copies.append((src[k] + '.png', f'{CH}/{name}.png'))
    if pdf:
        copies.append((src[k] + '.pdf', f'{CH}/{name}.pdf'))

bssa = {
    'fig07_LA_hazard_curves': ('la_curves', 'Fig07'),
    'fig08_LA_pga_maps_2475yr': ('la_map2475', 'Fig08'),
    'fig09_LA_variance_2475yr': ('la_var2475', 'Fig09'),
    'fig10_LA_scatter': ('la_scatter', 'Fig10'),
    'fig12_SF_pga_maps_2475yr': ('sf_map2475', 'Fig12'),
    'fig13_SF_variance_2475yr': ('sf_var2475', 'Fig13'),
    'fig11_SF_hazard_curves': ('sf_curves', 'Fig11'),
    'fig14_SF_scatter': ('sf_scatter', 'Fig14'),
}
for name, (k, final) in bssa.items():
    copies.append((src[k] + '.png', f'{BS}/{name}.png'))
    copies.append((src[k] + '.pdf', f'{BS}/final_figure_files/{final}.pdf'))

supp = {
    'figS01_LA_pga_475yr': 'la_map475', 'figS02_LA_pga_975yr': 'la_map975',
    'figS03_SF_pga_475yr': 'sf_map475', 'figS04_SF_pga_975yr': 'sf_map975',
    'figS05_LA_sa0p2_2475yr': 'la_sa02', 'figS06_LA_sa1p0_2475yr': 'la_sa10',
    'figS07_SF_sa0p2_2475yr': 'sf_sa02', 'figS08_SF_sa1p0_2475yr': 'sf_sa10',
    'figS09_spectral_curves_DowntownLA': 'la_spec',
    'figS10_spectral_curves_SanFrancisco': 'sf_spec',
    'figS11_LA_seq_vs_random_variance': 'la_svr',
    'figS12_SF_seq_vs_random_variance': 'sf_svr',
}
for name, k in supp.items():
    copies.append((src[k] + '.png', f'{BS}/supplement/{name}.png'))

# MFD figures (polygon nucleation rates; regenerated 2026-11-26 after the CoV binning fix)
M = 'figures/mfd/51kyr'
for s, d in [('mfd_comparison_1x2_sequential.png', f'{BS}/fig04_mfd_comparison.png'),
             ('mfd_comparison_1x2_sequential.pdf', f'{BS}/final_figure_files/Fig04.pdf'),
             ('mfd_variability_LA_seq.png', f'{BS}/fig05_mfd_variability_LA.png'),
             ('mfd_variability_LA_seq.pdf', f'{BS}/final_figure_files/Fig05.pdf'),
             ('mfd_variability_SF_seq.png', f'{BS}/fig06_mfd_variability_SF.png'),
             ('mfd_variability_SF_seq.pdf', f'{BS}/final_figure_files/Fig06.pdf'),
             ('mfd_comparison_2x2.png', f'{BS}/supplement/figS13_mfd_comparison_seq_random.png'),
             ('mfd_comparison_2x2.png', f'{CH}/Figure4_mfd_comparison_2x2.png'),
             ('mfd_comparison_2x2.pdf', f'{CH}/Figure4_mfd_comparison_2x2.pdf'),
             ('mfd_variability_LA_seq.png', f'{CH}/Figure6_mfd_variability_LA.png'),
             ('mfd_variability_LA_seq.pdf', f'{CH}/Figure6_mfd_variability_LA.pdf'),
             ('mfd_variability_SF_seq.png', f'{CH}/Figure7_mfd_variability_SF.png'),
             ('mfd_variability_SF_seq.pdf', f'{CH}/Figure7_mfd_variability_SF.pdf')]:
    copies.append((f'{M}/{s}', d))

dry = '--dry-run' in sys.argv
missing = [s for s, _ in copies if not os.path.exists(s)]
if missing:
    sys.exit('missing sources:\n' + '\n'.join(missing))
for s, d in copies:
    if not os.path.exists(d):
        sys.exit(f'destination does not exist (mapping error?): {d}')
    if os.path.getsize(s) > 10e6 and '/final_figure_files/' in d:
        sys.exit(f'over BSSA 10 MB limit: {s}')
    if not dry:
        shutil.copy2(s, d)
print(f'{"would copy" if dry else "copied"} {len(copies)} files')
