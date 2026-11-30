# Spatial density

Motif density, tissue density, and spatial point-null sensitivity.

For S18, use the standalone [tumor-removal density workflow](README-s18.md):
[pn_tumor_removal_density.py](pn_tumor_removal_density.py). It accepts raw cells
and uses explicit FOV-then-patient averaging with a single pixel calibration.

Run commands from the repository root. Data and generated results are not included.

- [generate_edge_corrected_motif_density.py](generate_edge_corrected_motif_density.py)
- [generate_motif_density_complementary_report.py](generate_motif_density_complementary_report.py)
- [generate_motif_density_report.py](generate_motif_density_report.py)
- [generate_patient_tissue_density.py](generate_patient_tissue_density.py)
- [motif_density_analysis.py](motif_density_analysis.py)
- [motif_density_settings.md](motif_density_settings.md)
- [plot_corrected_point_null_density.py](plot_corrected_point_null_density.py)
- [remake_100px_density_039um.py](remake_100px_density_039um.py)
- [test_motif_point_null_wilcoxon.py](test_motif_point_null_wilcoxon.py)
