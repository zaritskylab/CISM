# Crc characterization

CRC analyses with no counterpart in `figures/scripts`: motif instances drawn on the tissue, cell-type label
schematics, and the 14 groups + Unidentified run.

Run commands from the repository root. Data and generated results are not included.

- [CRC_DATA_PROVENANCE.md](CRC_DATA_PROVENANCE.md)
- [export_crc_selected_motifs.py](export_crc_selected_motifs.py): writes the 4-node motif selection at 0.55 (119
  motifs, the same set figures/scripts selects) and the patient labels. Run it before the next script, which reads its
  output.
- [create_crc_clr_motif_panels.py](create_crc_clr_motif_panels.py): top-three CLR motifs drawn on a centroid map.
  Its motifs are ranked by pooled CLR count, and the top three are each selected in only 1 of 35 folds.
- [make_crc_cell_type_hierarchy.py](make_crc_cell_type_hierarchy.py) and
  [make_crc_14_to_17_mapping.py](make_crc_14_to_17_mapping.py): hand-coded schematics
- [run_crc_original_14plus_pipeline.py](run_crc_original_14plus_pipeline.py) and
  [create_crc_original_14plus_report.py](create_crc_original_14plus_report.py): need the 14 groups + Unidentified
  dataset (`analysis._paths.CRC_ORIGINAL_14PLUS_GRAPHS`), which is not in the repository

On 2026-12-01, 11 scripts were deleted:
- **9 that figures/scripts reproduces:** motif counts vs stringency, the cell-type singleton classifier (moved to
  `cism_robustness_revision/`, which reads its outputs), pairwise and motif-induced heatmaps, per-patient motif
  counts, the CLR motif scatter, cell-type frequency, and the dominant-motif panel.
- **2 misfiled melanoma scripts.**

Their pickle reader is now `analysis/_legacy_artifact.py`. The motif-induced cell-type distribution became
`figures/scripts/motif_induced_cell_type_distribution.py` (generic over datasets; same numbers on CRC). Renders of the kept figures are in
`figures/results/Omri-crc-characterization/`.
