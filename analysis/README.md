# Paper revision analyses

This directory groups the revision analysis code by scientific topic. Only source code, cleared notebooks, requirements, and usage documentation are included. Input datasets, serialized CISM objects, caches, intermediate tables, generated plots, and reports remain external. Shell scripts and scheduler launchers are excluded.

Standalone final-figure workflows:

- [S18 alpha-shape tumor removal and patient-level density](spatial_density/README-s18.md).
- [Macrophage subtype enrichment using original annotations](marker_ownership/README-macrophage.md).

Run Python modules from the repository root, for example:

```bash
python -m analysis.permutation_controls.crc_label_permutation --help
python -m analysis.smore_comparison.evaluate_smore_matched --help
python -m analysis.noise_robustness.cism_noise_robustness --help
```

Use [INPUTS.md](INPUTS.md) to configure input/output roots, inspect required
files and follow each analysis's preparation chain. A shared runner applies
configuration before imports, including worker processes:

```bash
python -m analysis.run --paths-config /path/to/paths.local.json --list-inputs
python -m analysis.run --paths-config /path/to/paths.local.json \
  analysis.cism_robustness_revision.analyze --help
```

Existing per-script path arguments remain available. Plotting/report builders
consume separately stored results. Notebooks retain their own path settings;
legacy notebook-output readers require a separate executed original copy.

## Topics

| Topic | Code |
| --- | --- |
| Absent motifs | [absent_motifs/](absent_motifs/) |
| CISM robustness revision | [cism_robustness_revision/](cism_robustness_revision/) |
| Cohort imbalance | [cohort_imbalance/](cohort_imbalance/) |
| CosMx preparation | [cosmx_preparation/](cosmx_preparation/) |
| CRC characterization | [crc_characterization/](crc_characterization/) |
| Marker ownership | [marker_ownership/](marker_ownership/) |
| Melanoma characterization | [melanoma_characterization/](melanoma_characterization/) |
| Motif clustering | [motif_clustering/](motif_clustering/) |
| Noise robustness | [noise_robustness/](noise_robustness/) |
| Patient level validation | [patient_level_validation/](patient_level_validation/) |
| Permutation controls | [permutation_controls/](permutation_controls/) |
| SMORE: 10% and full paths | [smore_comparison/](smore_comparison/) |
| Spatial density | [spatial_density/](spatial_density/) |
| Spatial scale | [spatial_scale/](spatial_scale/) |

## Related analysis code

- [Multiclass melanoma classification](../multi_class/): one-vs-one and one-vs-all confidence stacking, motif panels, evaluation, and report builders.
- [Melanoma tutorial notebooks](../melanoma_tutorials/): preparation, FANMOD, selection, motif refinement, and motif frequencies.
- [General tutorial notebooks](../tutorials/): data preparation, initialization, and hard/soft motif selection.
- [GCN comparison](../GCN/): graph neural network preparation and classification.
- [CRC analysis notebook](../CISM_on_CRC.ipynb), [motif cell-type distribution](../in_motif_cell_type_distribution.ipynb), [melanoma classification](../melanoma%20classification.ipynb), and [unidentified-cell post-processing](../unidentified_post_process.ipynb).
- [Regression tests](../tests/) and [shared CISM library](../cism/).

[source_layout.json](source_layout.json) maps every included workspace source path to its location in this branch. Existing topic packages for parameter robustness and patient-level validation retain their layouts.

## Validation

Install with `python -m pip install -e ".[analysis,dev]"` from the checkout
root, then run `python -m pytest tests`. Optional UMAP and notebook dependencies
are documented in [INSTALL.md](../INSTALL.md). Raw-data and historical-artifact
checks require separately stored source data.

The S18 workflow and its geometry tests require Shapely 2 or newer; install
[spatial_density/requirements-s18.txt](spatial_density/requirements-s18.txt).
The standalone macrophage workflow needs only the packages in
[marker_ownership/requirements-macrophage.txt](marker_ownership/requirements-macrophage.txt).
