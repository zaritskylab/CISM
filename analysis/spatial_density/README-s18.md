# S18: tumor removal and patient-level density

`pn_tumor_removal_density.py` is a standalone raw-cell-to-figure workflow. It
replaces the external visualization scripts with explicit input paths, pixel
calibration, aggregation and provenance. It needs no serialized CISM object or
historical notebook outputs. Install with Python 3.9 or newer:

```bash
python -m pip install -r analysis/spatial_density/requirements-s18.txt
```

From the repository root:

```bash
python -m analysis.spatial_density.pn_tumor_removal_density \
  --cells-csv /groups/assafza_group/assafza/Datasets/Melanoma/Melanona_MIBI_TOF_18_7_2024.csv \
  --output-dir analysis/outputs/s18_density \
  --group PN --alpha 0.01 --max-distance-px 100 \
  --patch-size-px 100 --microns-per-pixel 0.39 \
  --expected-patients 13 \
  --example-patient 86 --example-fov FOV156
```

Direct execution of the Python file works from other working directories. The
cell table must have `Group`, `patient number`, `fov`, `cell_id`, `centroid-0`,
`centroid-1` and `meta_pred`. Coordinates are nonnegative pixel positions;
`meta_pred == Tumor` identifies tumor cells by default. `--tumor-column` and
`--tumor-label` can change those choices. Cell keys must be unique within a
patient/FOV. No raw data is included in Git.

## Computation

1. Triangulate **all cells within each FOV** and keep edges at most 100 pixels
   long. Tumor clusters are components of the tumor-induced graph, not a
   separate triangulation of tumor cells alone.
2. Construct an alpha shape for each tumor cluster with more than two cells,
   using alpha 0.01 in pixel coordinates. Remove all tumor cells and non-tumor
   cells strictly inside those shapes. Non-tumor boundary cells remain, matching
   the original `within` rule. There is no shape buffer.
3. Count cells on the same origin-zero, 100-by-100-pixel grid before and after
   removal. Patch area is `(100 * 0.39) ** 2` square microns. Grid dimensions
   come from the original cell-coordinate maxima; final bins are full-size
   patches. These are grid areas, not segmentation-based occupied tissue areas.
4. Select nonempty patches **independently in each condition**, average their
   densities within each FOV, then equally average FOV means within each patient.
   A FOV with no retained nonempty patches raises an error rather than being
   silently dropped.
5. Run a two-sided paired Wilcoxon signed-rank test on patient means, using
   `zero_method=wilcox` and the normal approximation. Differences are rounded to
   12 decimal places before ranking to avoid floating-point pseudo-ties. If all
   differences are zero, statistic 0 and p-value 1 are reported.

This differs from pooling patches within a patient, which weights FOVs by patch
count. Units are computed directly from counts and pixel size; there is no
legacy density-rescaling step. The separate historical 0.45-micron scale-bar
overlay is not used. Example panels use pixel axes.

## Outputs and replay

Outputs include patch counts, a cell-removal audit, FOV and patient mean tables,
a paired patient plot, and JSON protocol/test metadata, input SHA-256 and
software versions. An optional example generates tumor/alpha-shape/convex-hull
panels and matched before/after density maps. No example is chosen automatically.

To rerun only aggregation and plotting from existing counts:

```bash
python -m analysis.spatial_density.pn_tumor_removal_density \
  --patch-counts-csv /path/to/pn_patch_counts_50micron.csv \
  --patch-size-px 100 --microns-per-pixel 0.39 \
  --expected-patients 13 --output-dir analysis/outputs/s18_density_replay
```

The legacy `50micron` filename referred to 100-pixel patches at an earlier
calibration. Replay uses integer counts and patch origins, ignoring saved
density columns. The caller must verify patch size and tumor-removal protocol;
replay cannot verify geometry and records that limit in metadata. Use a fresh
output directory for a different configuration.

Generated files belong under `analysis/outputs/` and are not committed. No
manuscript text is edited. Tests:
`python -m pytest tests/test_pn_tumor_removal_density.py`.
