# Inputs and execution paths

Install the [analysis dependencies](../INSTALL.md) first. Data, CISM pickles,
FANMOD caches, motif instances and generated results are stored separately from
this repository. This guide describes their connections; it does not supply
private data or replace a missing historical preprocessing step.

## Configure a machine once

Copy [paths.example.json](paths.example.json) to `paths.local.json` and edit it.
Files ending in `.local.json` are ignored by Git. Point the profile at existing
folders; copying datasets into the checkout is unnecessary. For example:

```json
{
  "input_root": "/storage/cism-inputs",
  "output_root": "/storage/cism-work",
  "inputs": {
    "melanoma": "/datasets/Melanoma",
    "melanoma_graphs": "/prepared/Melanoma",
    "melanoma_processed": "/prepared/processed_melanoma",
    "historical_runs": "/archive/repeated_fanmod_runs",
    "motif_instances": "/exports/melanoma_motif_instances",
    "crc": "/datasets/CRC",
    "crc_revision": "/prepared/CRC_revision"
  }
}
```

Use the Python runner to apply this profile **before** a workflow imports:

```bash
python -m analysis.run --paths-config /path/to/paths.local.json --list-inputs
python -m analysis.run --paths-config /path/to/paths.local.json \
  --check-input melanoma_processed --check-input historical_runs \
  analysis.cism_robustness_revision.analyze --stage new --workers 4
```

The second command starts an analysis and also needs the historical summary
artifacts described below. `--check-input NAME` checks only that a configured
location exists; it is not validation of the contents, cohort or protocol.
Use `MODULE --help` through the runner for commands that implement argument
parsing. Some older figure/report modules execute immediately and have no help
parser: provide their inputs before running them.

The runner works from another working directory after installing CISM. It also
supports old report modules that import sibling scripts. Processes it launches
inherit the configuration. For direct module/script execution, set the absolute
profile filename in `CISM_PATHS` before starting Python instead.

Path rules:

- Relative `input_root` and `output_root` values resolve against the JSON file's
  directory. Relative entries in `inputs` and `outputs` resolve against their
  respective roots. Absolute entries stay absolute.
- `CISM_INPUT` / `CISM_OUTPUT` override the roots. Runner `--input-root` /
  `--output-root` set these variables, resolving relative arguments against the
  invocation directory. Per-input absolute overrides still take precedence.
- Existing workflow arguments such as `--artifact`, `--data-dir` and
  `--output-dir` override that workflow's configured defaults. Arguments after
  the module name belong to that module, including its own `--output-root`.
- `CISM_FANMOD_BINARY`, or profile `fanmod_binary`, selects the full executable
  path for the multiclass workflow. The default is the bundled Linux executable;
  see [platform requirements](../INSTALL.md#fanmod).
- Without a profile, inputs default to `<checkout>/data/` and outputs to
  `<checkout>/analysis/outputs/`. Wheel installations should configure a writable
  output root outside the installation.

Topic outputs use their configured names, such as `robustness`, `multiclass`,
`multiclass_reports`, `melanoma_tutorials`, `tutorials`, `smore_matched` and
`patient_level_validation`. Other names follow the directory basename used by
`output_path(...)` in that script. For an existing tutorial artifact, for example:

```json
{
  "output_root": "/storage/cism-work",
  "outputs": {
    "melanoma_tutorials": "/old/checkout/melanoma_tutorials/melanoma_tutorials/runtime"
  }
}
```

This explicitly reuses that artifact directory. There is no automatic choice
between several historical runtime directories. Cohort-imbalance aggregate
files still live directly under the configured output root. Plot/report commands
must use the same profile and any explicit path overrides as their producer.
Notebooks and the tutorial scripts retain their own configuration cells/arguments;
the runner does not rewrite notebook paths.

## Input registry

Only configure the inputs required by the chosen analysis. Names omitted from
the profile use these defaults relative to `input_root`.

| Name | Default | Required contents / origin |
| --- | --- | --- |
| `melanoma` | `melanoma` | `mapped_cell_types.csv`; microscopy/protein analyses additionally need the original expression table and `raw_data/FOV*.zip`. Coordinate columns and annotations must match the graph preparation. |
| `melanoma_graphs` | `melanoma/graphs` | Original `Patient_*_FOV*.txt` graphs and headerless `patient_class.csv`; historical density code additionally expects `raw_cells.csv`. See graph preparation below. |
| `melanoma_processed` | `melanoma/processed` | Protocol-specific `patient_class.csv`, `data/melanoma_distance_100_XX/` graphs and `parse_cache/melanoma_distance_100_XX/<size>/*.df_cache`. Keep the original cell codebook and tumor-removal protocol. |
| `historical_runs` | `melanoma/historical_runs` | Original repeated-run tree, including `output/parse_cache/run_<N>/` and `output/Melanoma/Motifs/`; produced by the historical repeated FANMOD runs. |
| `motif_instances` | `melanoma/motif_instances` | `<ID>.txt` definitions and `<ID>_hits_wide.csv` tables exported for the selected CISM motifs; exact cell-ID mapping is essential. |
| `crc` | `crc` | Historical 35-region `CRC_cells.csv` and `CRC_patient_class.csv`; see [CRC provenance](crc_characterization/CRC_DATA_PROVENANCE.md). |
| `crc_revision` | `crc/revision` | `cism_CRC.pkl`, `cism_CRC_4.pkl`, `CRC_graphs/`, `discriminative_motifs_counts_CRC_4.csv` and/or `CRC_cell_type_frequency.csv`, depending on the command. These are upstream CRC analysis exports, not provided datasets. |
| `tnbc` | `tnbc` | TNBC graphs and headerless `patient_class.csv` containing survival days for the original cohort. |
| `hnscc_cosmx` | `hnscc_cosmx` | Source CosMx exports consumed by the exploratory RNA-subtype reconstruction command. Other exploratory preparation scripts have explicit input arguments. |
| `legacy_repository` | `legacy/CISM` | Separate historical checkout, including the executed melanoma notebook and matching helpers, for `crc_characterization/replot_original.py` only. |
| `protein_dotplot_reference` | `reference_figures/protein_dotplot.png` | Optional historical image reference for channel annotation. |
| `marker_ownership_reference` | `reference_figures/marker_ownership.png` | Historical reference image used by the corresponding figure layout. |

The registry describes expected file interfaces, not permission to substitute
another dataset. The original fine subtype table needed by the macrophage
workflow is supplied with `--cells-csv`, independently of `melanoma`.

## Preparation chain

1. Obtain the annotated source cell table, patient labels and original codebook.
   Preserve patient/FOV identifiers, coordinate units, annotation version and
   filtering rules. Do not silently replace the historical cohort with a larger
   available cohort.
2. Use [tutorial 01](../melanoma_tutorials/01_data_preparation.ipynb) and the
   `cism.data_preparation.prepare_from_centroids`, `prepare_from_edge_annotations`
   or `prepare_from_graphs`
   APIs to build the selected graph representation. CISM edge files contain
   source node, target node, source type and target type; labels use the matching
   dataset-prefixed patient IDs in headerless `patient_class.csv`.
3. [Tutorial 02](../melanoma_tutorials/02_fanmod_and_cism_initialization.ipynb)
   runs FANMOD+ and serializes an initialized CISM/discriminator artifact. Set
   graph distance, motif size, randomizations, label mapping, significance and
   selected cohort explicitly. Retain raw FANMOD exports, settings and hashes.
   A fresh generic tutorial run is not automatically the paper's historical run.
4. Selection/refinement notebooks in [melanoma_tutorials](../melanoma_tutorials/)
   produce selected motif definitions, counts and instance exports. Export the
   **same IDs and node order** used by downstream commands. Generic graph
   construction enumerates graph nodes; graph vertex numbers are not guaranteed
   to equal segmentation `cell_id`. Verify the graph-to-original-cell mapping
   when producing hit tables rather than renaming graph indices as cell IDs.
5. Run analysis first, then its plotting/report builders against those saved
   outputs. Keep outputs outside version control.

Use the dataset-specific CRC/TNBC preparation and clinical-label rules for those
cohorts. The public CRC table's alternative 140-region, 14-plus-unidentified
reconstruction is a separate route; it does not recreate the historical
35-region, 17-class CRC input. Its missing historical transformation is recorded
in [CRC_DATA_PROVENANCE.md](crc_characterization/CRC_DATA_PROVENANCE.md).

## Which analysis needs which preparation?

| Analysis / entry points | Inputs and upstream step |
| --- | --- |
| Melanoma characterization | Matching tutorial-02 artifact, label-permutation exports and selected motif counts; run the corresponding selection/permutation commands before figure builders. |
| CRC characterization | Historical `crc` and `crc_revision` exports above. Singleton classification uses the raw table; motif panels require the size-matched CISM artifact and counts. The alternative `run_crc_original_14plus_pipeline.py` has explicit inputs and a separate cohort. |
| Patient composition and interactions | `melanoma`, `melanoma_graphs` and `melanoma_processed`; `composition.py` / `interactions.py`, then independent validation and report builders. No image files are needed. |
| CISM parameter robustness | Size-matched parsed FANMOD caches in `melanoma_processed` and `historical_runs`, plus `motif_noise_summary/final_analysis/runs/raw/run_*.json` and `software_versions.json` under the output root. Prepare the repeated-run evaluations with `noise_robustness/cism_noise_robustness.py`; `analyze.py` then prepares/evaluates data, and native sweep/report scripts consume its `robustness` outputs. |
| Additional uncertainty / CRC and TNBC extensions | Above robustness preparation; matching CRC/TNBC artifacts and labels; saved permutation summaries and multiclass stack outputs for the selected stages. Stage dependencies remain explicit in these scripts. |
| Repeated-run stability and noise | Original run hierarchy in `historical_runs`, including raw graphs, motif exports and caches. Summary/evaluation scripts consume these; they do not create missing historical FANMOD repetitions. |
| Cohort imbalance | Tutorial-02 melanoma artifact; run `imbalanced_bootstrap_stringency.py`, then plotting/report commands. Split/fold stability scripts additionally read the original split analysis under `melanoma_tutorials`. |
| Permutation controls | Melanoma tutorial artifact, CRC revision artifact or TNBC tutorial artifact and corresponding labels; run original and shuffled evaluations before aggregate/report commands. Never mix permutation outputs from different artifacts. |
| Absent / anti-motifs | Full raw FANMOD CSV output tree. `build_underrepresented_motif_matrices.py` builds directional matrices; subsequent classifiers and plots consume the matching exports. An enriched-only cache cannot recover depleted motifs. |
| Motif PCA and clustering | Either the tutorial artifact or raw FANMOD output plus matching labels, selected by command arguments. Generate the patient-by-motif matrix before PCA/k-means figure builders; all-motif PCA needs the all-motif matrix. |
| Spatial scale / cropping | `melanoma` centroids, `melanoma_graphs` labels and tutorial artifact; spatial-scale table, crop/split preparation, FANMOD/evaluation, then summaries. Preserve original FOV ownership and graph cell-type mapping. |
| Historical motif density | Raw cells, graphs, motif occurrences and crop/scale outputs; optional tissue-area correction needs original image archives. Read [density settings](spatial_density/motif_density_settings.md) and pass the matching inputs. |
| S18 tumor-removal density | Raw original cell table via `--cells-csv`; no CISM pickle needed. Or replay patch counts with the recorded geometry/calibration. See [S18 instructions](spatial_density/README-s18.md). |
| Macrophage subtypes | Original fine subtype table, motif definitions and mapped hit tables via explicit arguments. A coarse `mac` annotation cannot recover the five original subtypes. See [workflow](marker_ownership/README-macrophage.md). |
| Unidentified-cell / marker ownership | `melanoma`, `motif_instances`; expression profiles need the matching protein table, microscopy needs original FOV archives and segmentation masks. Generate clustering/ownership tables before layouts. Coordinate and cell-key joins must validate; do not approximate them with nearby cells. |
| Multiclass melanoma | Original graphs/labels and optionally tutorial artifact; tumor-removal variants need raw centroids or protocol-matched `melanoma_processed`. `multi_class.run_analysis` prepares artifacts, evaluates models and writes `multiclass`; reporting reads the same profile. See [multiclass guide](../multi_class/README.md). |
| SMORE comparison | Prepared matched melanoma manifest and cells; pinned upstream SMORE checkout and MATLAB. Use the [sampled/full workflow](smore_comparison/README.md). A comparison also needs an explicitly matched CISM run. |
| Exploratory CosMx preparation | Source exports and clinical metadata through each script's arguments; these are exploratory dataset routes. They are not replacements for Barak's glioma/Alzheimer's/GNN/Ki-67 integrations. |

## Historical artifacts and remaining limits

The profile changes locations, not provenance or scientific settings. Some old
pickles embed absolute paths. Regenerate their prepared artifacts using the
configured inputs if relocated; the runner does not rewrite pickle contents.
Strict historical fingerprints include path/size/mtime information in addition
to other recorded checks. Moving files can invalidate those identities: retain
the original snapshot for a historical audit or regenerate the relevant derived
artifacts and record a new provenance chain. Do not edit stored hashes or disable
validation to make an unrelated cache pass.

Some legacy plots extract tables from an **executed original notebook**. The
published notebooks have cleared outputs; use a separately archived executed
copy (for example `--notebook` for the unidentified motif cluster plot). Raw
inputs and missing historical preprocessing cannot be inferred from a plot.
Successful fixture tests validate software behavior, not recovery of unpublished
inputs or numerical agreement with every paper figure.
