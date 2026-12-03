# analysis/ review: bugs and fix checklist

Review date: 2026-11-29. Scope: everything under `analysis/`, plus a full comparison with Omri's branch `origin/omri-revision` (commit `42e4dcc`). Your local `omri-revision` branch is 2 commits behind it, so run `git fetch` first.

Each item has an ID, a location, what is wrong, why it breaks, and a suggested fix. Tick the box when it's fixed.
**[Omri branch]** means the comparison in Part 0 explains the item. **Confirmed** means a reviewer saw it happen, by running the code or checking it against the data. **Plausible** means it comes from reading the code only.

Current status (re-swept 2026-12-01): Parts 0 and 1 are done (O7 deferred; O4, O5, R6 skipped). All 146 remaining modules import, and `python -m pytest tests` gives 66 passed, 2 skipped. Every open item below was re-checked against the current code and is still present unless marked otherwise.

## Suggested order (2026-12-01)

**Step 0: decide which folders the submission needs.** Deleting `permutation_controls/`, `melanoma_characterization/` and `cosmx_preparation/` closed or mooted 8 items at once. *`smore_comparison/` is decided (2026-12-01): it was replaced by Omri's published pipeline (O11), which closed S5, O7 and the SMORE crashes, plus the SMORE half of S4.*

**Step 1: one-line silent-result fixes** (minutes each, change numbers without any error):
1. **S1:** the absent-motif pairwise matrices count edges in one direction; symmetrize like `figures/helpers/motifs.py`.
2. **S4 + S17:** `>=` vs CISM's `>` in the SMORE evaluators and `cohort_imbalance.select_motifs_by_label`.
3. **S9:** `shared_fractionage` typo in the cohort-imbalance notebook.
4. **S15:** the Optuna row label is overwritten in `split_fov_scale_experiment.py`.
5. **S16:** filter split tiles on (patient, FOV), not FOV alone.
6. **S10:** the sorted cell-type codebook in `composition.py` (the R3 fix made this path reachable).

**Step 2: larger fixes to analyses that report numbers:**

7. **S7:** tissue density assumes 2048 px, while 7 NN FOVs are 1024 px, so NN density is biased down.
8. **S8:** density statistics: p-values against single null draws, the point null leaves out the motif's own cells, non-induced matching, and mixed pixel sizes.
9. **S12:** absent motifs: tumor dropped, a z<0 leftover set, and `--alpha` capped at 0.05.
10. **S5:** SMORE: dropped folds change the patient set, 1-based codes, and reversed motifs counted twice.
11. **S13, S14:** motif_clustering cache reuse and the inferred cluster make-up.

**Step 3: design decisions, not code fixes:** **S6** leakage (multi_class panels and stacking, noise AUC, cohort `optimal_auc`, CRC 14+ comparison, absent-motif AUC envelope). Either nest the selection inside the folds, or report these numbers as optimistic.

**Step 4: crashes, only in scripts you'll run** (Part 3). Do one first: `patient_level_validation/build_report.py` overwrites its committed README every time it runs.

**Step 5: docs and cleanup** (Part 4 and "Found in the 2026-12-01 sweep").

---

## Part 0: Comparison with Omri's branch (`origin/omri-revision`)

### What the branch is
- **No shared history with your branch.** `git merge-base HEAD origin/omri-revision` returns nothing. The branch is Omri's separate `Naharda/CISM_paper_revision` repo pushed as a branch: its first commit is "Initial commit", 2025-09-08.
- **It never had your later work,** so a diff makes it look as if he deleted it. That covers `baselines/` (GNN, pairwise, cell_type_distribution, utils), `figures/`, `LICENSE`, `README_parameters.md`, and `tutorial/` (he has `tutorials/` and `melanoma_tutorials/`).
- **Don't merge it.** It would need `--allow-unrelated-histories` and would conflict almost everywhere. Copy the specific pieces listed below instead.
- **Its `.gitignore` ignores** `*.sh`, `*.sbatch`, `*.png`, `*.pdf`, `*.svg`, `*.pkl`, `**/runtime/`, `**/serialized/` and `/data/`. Adopting it would hide your `tutorial/*.sbatch` and figure outputs.
- **Two binary quirks:**
  - His `cism/FANMOD_binaries/LocalFANMOD` is byte-identical to yours (same md5), but his commit drops the execute bit (mode 100644).
  - His Windows binary's filename starts with two invisible U+200F (right-to-left mark) characters: `\u200F\u200FLocalFANMOD - Windows`.

### Your `analysis/` compared with his
`analysis/` is identical to his, except that you dropped his docstring in `analysis/__init__.py` and the "Related analysis code" section of `analysis/README.md`, and you put `multi_class/` under `analysis/` where he has it at the repo root. `tests/` is identical.

**The "old layout" default paths in the analysis code are really Omri's layout.** His data folders were never committed (gitignored) and only exist on his disk:

| Path the analysis code expects | Where it is in Omri's branch | Where it is in yours |
| --- | --- | --- |
| `REPO_ROOT/multi_class/` | repo root | `analysis/multi_class/` |
| `REPO_ROOT/pairwise/` (`GraphReader`, `PairwiseAnalysis`) | repo root | `baselines/pairwise/` (same logic, see O6) |
| `melanoma_tutorials/pet_data/Melanoma/...` | `melanoma_tutorials/` (notebooks committed, data gitignored) | `pet_data/Melanoma/` |
| `melanoma_tutorials/melanoma_tutorials/runtime/...` | gitignored `**/runtime/` on his disk | `tutorial/runtime/serialized/<DS>/<size>/` |
| `tutorials/runtime/serialized/TNBC_cism_ready.pkl` | `tutorials/` (plural) | `tutorial/runtime/serialized/TNBC/3/` |
| `REPO_ROOT/data/...` | gitignored `/data/` | doesn't exist |
| `REPO_ROOT/motif_hits_from_csv.py` | repo root | `cism/analysis/motif_hits.py` |
| `REPO_ROOT/unidentified_post_process.ipynb` | repo root | missing |
| `REPO_ROOT/FANMOD_binaries` | **not in his branch either** | `cism/FANMOD_binaries` |
| `/home/omriavit/research/...`, `auxiliary.smore_adapter`, `result.get_roc_auc_score_failed_equal()` etc. | **not in his branch either**: his private fork `/home/omriavit/research/CISM` | missing; ask Omri |

### `cism/` differences (whitespace and line endings ignored; most of the raw diff is CRLF/LF noise)

Your commit `99427e6` (2026-11-19) brought his core over. Omri then changed `cism/` again on **2026-11-22** (`6f0b696`), so those changes are missing from your branch:

- [x] **O1. `cism/fanmod_postprocess.py` is missing** (new on 11-22). *Fixed 2026-11-29; `test_fanmod_postprocess.py` passes.*
  - Provides `normal_two_tailed_p_value`, `direction_from_z_score`, `add_normal_significance_columns`, `parse_fanmod_output_csv`, `load_fanmod_output_tree`, `filter_by_normal_significance`, `build_patient_motif_matrix_from_fanmod` and `summarize_directional_motifs`.
  - Needed by [absent_motifs/build_underrepresented_motif_matrices.py:22](absent_motifs/build_underrepresented_motif_matrices.py#L22) and `tests/test_fanmod_postprocess.py`, the only failing test.
  - **Fix:** copy the file over (`git show origin/omri-revision:cism/fanmod_postprocess.py > cism/fanmod_postprocess.py`).
- [x] **O2. `helpers.parse_csv` doesn't create the `p_value_direction` column** (11-22). *Fixed 2026-11-29: Omri's `infer_p_value_direction` and `parse_csv` changes ported. `analyze_file` fills the column for older parse caches with a vectorized fallback, which also works on an empty frame (Omri's `df.apply(axis=1)` raises there). Serialized `*_cism_ready.pkl` artifacts still lack the column until `add_dataset` is re-run.*
  - His version adds `infer_p_value_direction()`: `Freq > Mean_Freq` gives "proliferation", `<` gives "absence", otherwise "neutral".
  - It also accepts 8-field FANMOD records and returns an empty frame on truncated files instead of looping forever.
  - **This causes a silent bug in your branch.** Several absent-motif scripts only filter to absent motifs `if "p_value_direction" in columns`. Without the column they skip the filter and treat **every** motif (almost all enriched) as "absent":
    - [report_class_absent_motifs.py:62](absent_motifs/report_class_absent_motifs.py#L62)
    - [plot_absent_antimotif_overview_no_filter.py:92](absent_motifs/plot_absent_antimotif_overview_no_filter.py#L92)
    - [build_absent_motif_induced_pairwise.py:77](absent_motifs/build_absent_motif_induced_pairwise.py#L77)
    - [plot_optimal_absent_3node_interactions.py:55](absent_motifs/plot_optimal_absent_3node_interactions.py#L55)
    - [plot_absent_3node_motif_count_vs_p_value.py:29](absent_motifs/plot_absent_3node_motif_count_vs_p_value.py#L29) requires the column and will raise.
  - The spatial_scale "proliferation" filters are skipped the same way, which matters less.
  - **Fix:** port those changes into `cism/helpers.py`. Old serialized artifacts won't have the column, so recompute it or add a fallback.
- [x] **O3. The FANMOD cache-rerun rule differs** (`helpers.analyze_file`). *Fixed 2026-11-29, but with neither rule. All 5 outputs under 2048 B in the repo were header-only partial runs (killed during enumeration), and none was a small complete one. Omri's `== 0` would never re-run them, and since O2 they would parse as empty, so those FOVs would silently drop out. The new `helpers.fanmod_output_is_complete()` re-runs any output missing the `N motifs were found.` line (always line ~28). Of 2,664 existing outputs, exactly those 5 (`old_melanoma_amos_runs/.../102_FOV8x/9x`) would re-run.*
  - Yours re-runs FANMOD when the result file is `< 2048` bytes. His (11-22) only re-runs when it is `== 0` bytes.
  - So with your rule, small but valid FANMOD outputs get recomputed every run, and the two branches can produce different caches.
  - **Fix:** decide which rule you want; his is the newer one.
- [x] **O4. `cism/motif_selection.py`: soft-selection changes** (11-22). *Skipped on purpose: soft discrimination is future work and stays out of this repo.*
  - `MotifSelectionWeights` defaults change from 1.0 to 0.2 each, and the weights must now sum to 1 (otherwise ValueError).
  - New `final_score_cutoff` and new `evaluate_soft_motif_score_cutoff_sweep_loocv`.
  - `optimize_soft_motif_weights` normalizes the raw weights, adds `weight_range` (0, 1), and adds `storage`/`study_name`/`load_if_exists` and `optimize_gate` with `tau_range`/`gamma_range`.
  - `cism/__init__.py` also exports `SoftMotifWeightTuningResult`.
  - Soft-selection results computed with your version won't match his (different weights).
  - **Fix:** port this if you use soft selection (notebook 03b); otherwise just note it.
- [x] **O5. `cism/data_preparation/common.py`: three new column aliases** *Skipped 2026-11-29 (not needed; see check below).* (11-22): `"patient number"` becomes patient_id, and `"pred_mapped"` and `"pred"` become cell_type. These are probably needed for the TNBC/CRC prepared tables (`pred_mapped`). **Fix:** port.
  - *Checked 2026-11-29, not applied, waiting for your decision.*
  - *Aliases only translate the **keys** of a `column_mapping`; they never rename DataFrame columns on their own.*
  - *Safe: a mapping keyed by these names currently raises "Unknown canonical columns", so no working call would change.*
  - *Unneeded: every mapping in both branches uses canonical keys (`"cell_type": "pred_mapped"`), including multi_class, the tutorials and Omri's notebooks.*
  - *Downside: `pred` and `pred_mapped` would both map to `cell_type`, so passing both silently keeps the last instead of raising.*
  - *Recommendation: don't port.*
- [x] **O6. `pairwise` package compared with your `baselines/pairwise`.**
  - *Fixed 2026-11-29: the 3 scripts now import `from baselines.pairwise import ...`. The plain import swap was not enough.*
  - *Why: your `Columns` is a plain `Enum`, so `get_graphs` stores pairwise counts under the key `Columns.PAIRWISE_COUNT`, not the string `"pairwise_count"`. Two lookups by string worked only with Omri's `str` mixin (KeyError / AttributeError otherwise). They now use `Columns.PAIRWISE_COUNT`: `run_cism_label_permutation_test.py` (`general_pairwise_distribution`) and `run_crc_original_14plus_pipeline.py` (per-patient pair features). `baselines/` is unchanged.*
  - *Your stricter `NETWORK_FILE_PATTERN` filter is fine: every graph writer uses `Patient_{p}_FOV{f}.txt`.*
  - *Checks: all 20 affected modules import, including all 16 melanoma_characterization scripts. Both changed paths ran on real melanoma graphs, with the pairwise total equal to 2× the edges. 66 tests pass.*
  - Same logic. His `Columns` is `Columns(str, enum.Enum)`, yours is `Columns(enum.Enum)`.
  - His `reader.py` filters files by `startswith("Patient_") and endswith(".txt")`; yours uses `NETWORK_FILE_PATTERN`.
  - **Fix for R2:** change `from pairwise import ...` to `from baselines.pairwise import ...` in the 3 analysis scripts. Don't add a second copy of the package.

These are newer **on your side**. Keep them when porting (his versions are older, Apr–Jun 2026):
- **The zero-weight guard in `create_weight_matrix_from_motifs`.** His divides by `np.matrix(...).sum()`, which gives NaN for a class with no motifs.
- **`df.Patient.astype('int64')` in `analyze_file`.** His uses `int16`.
- **`discover()`:** `.copy()` plus `cat.remove_unused_categories()`. Also `tune_stringency(study_name=...)`.
- **`motif_visualization_export.py`:** `rank_discriminative_motifs` and the `motif_ids_by_class` / `max_distance` / `fov_whitelist` arguments, plus `motif_hits` living in `cism/analysis/motif_hits.py`. His version imports `motif_hits_from_csv` from the repo root.
- **`cism/analysis/__init__.py`:** his imports `from pairwise.pairwise_model import PairwiseAnalysis`, which would make `cism` depend on a baseline. Don't bring that over.

**Old leftovers in his branch** that you removed on purpose (`52a7bce`, `0516c60`), and that nothing in `analysis/` uses: `cism/benchmark.py`, `cism/graph/graph_tool.py`, `cism/dotmotif/` (needs the `dotmotif` package), `cism/structure_gain.py` and `cism/initialization/`. No action needed.

**Dependencies.** His `requirements.txt` and `setup.py` are unpinned. They add `dotmotif` and `optuna` and drop `seaborn`, `pyarrow`, `torch`'s pins and others. Neither branch lists `umap-learn` or `numba`, and his drops `pyarrow`, though all three are used by `analysis/` (see R7).

### Not explained by the branch (needs Omri, or comes from the data)
- [x] **O7. Private-fork APIs.** *(moot 2026-12-01: every script that needed them was removed when `smore_comparison/` was replaced by Omri's published version)* These exist only in `/home/omriavit/research/CISM`, which your account can't read: `auxiliary.smore_adapter`, plus `AnalyzeMotifsResult.get_roc_auc_score_failed_equal/_failed_false/get_failed_fold_count/_positive_probability_vector` and `results.fold_failed`, used in [smore_comparison/plot_smore_cism_pipeline_auc.py:136](smore_comparison/plot_smore_cism_pipeline_auc.py#L136). `max_failed_folds=5` is silently swallowed by `**kwargs`. **Fix:** ask Omri for that code, or rewrite the script against the current API.
- [x] **O8. The `FOVFOV` naming** *(resolved by R3, 2026-11-29)* is the same in both branches' `create_formatted_graph.py`. It comes from his old graph sets, so it's a data convention (see R3).

---

### Ported from Omri's 2026-11-30 commits (`origin/omri-revision` at `be04c30`)
- [x] **O9.** `cism/cism.py` `DiscoverResult._plot_clustermap` imported `fastcluster`, which is not installed or listed in any requirements file, so `plot_clustermap` crashed. It now uses `scipy.cluster.hierarchy.linkage` (Omri's fix); checked with the same custom metric.
- [x] **O10.** `cism/helpers.run_fanmod` split one command string with `shlex`, which breaks paths containing spaces. It now passes an argument list (Omri's fix); checked by running FANMOD with spaces in the input and output folders.
- [x] **O11.** `analysis/smore_comparison/` replaced by Omri's published SMORE pipeline: two presets (`sampled`, `full`), `settings.py`, requirements, third-party notice, and `tests/test_smore_pipeline.py`. His 19 removed scripts and `README-smore-default-pilot.md` were deleted here too, along with `tests/test_smore_matched_cohort.py`, whose module is gone. Adapted to this branch: output to `SMORE_DIR / "smore_matched"`, upstream checkout at `SMORE_SOURCE_DIR`, prepare-input defaults from `_paths.py`, and the `>` selection rule (S4). His path API (`input_path`/`output_path`) was not ported.

- [x] **O12.** Omri's new analyses were ported 2026-12-01:
  - **Standalone, unchanged:** S18 tumor-removal density (`spatial_density/pn_tumor_removal_density.py`, `README-s18.md`, `requirements-s18.txt`) and macrophage subtype enrichment (`marker_ownership/macrophage_subtype_enrichment.py`, `macrophage_motifs.json`, `README-macrophage.md`, `requirements-macrophage.txt`), with `tests/test_pn_tumor_removal_density.py` and `tests/test_macrophage_subtype_enrichment.py`.
  - **Build on your marker_ownership modules:** `rank_dc_marker_intensity_centrality.py`, `export_all_channel_ownership_review.py`.
  - **Dot-plot scripts:** `plot_unidentified_cluster_protein_dotplot.py`, `annotate_protein_dotplot_channels.py`, `restore_original_cluster_dotplot.py`.
  - **Adapted:** his `output_path`/`output_root`/`input_path` became `analysis/outputs/...`, the same place the rest of marker_ownership writes. Missing inputs stop with `require_path` and a hint: the executed `unidentified_post_process.ipynb` (only in his branch, with cleared outputs), the label reference PNG (expected at `datasets/melanoma/reference_figures/protein_dotplot.png`), and the clustering run. Three scripts got the R5 argparse guard. Both READMEs now give the real shared input paths.
  - **Checks:** all 7 scripts pass `--help` without writing files, and tests pass (110 passed, 2 skipped). Real runs on the shared data completed: S18 with 13 PN patients (paired Wilcoxon p = 0.917; 6 up, 7 down), and macrophage enrichment with 10 motifs and 45,156 background cells.

## Part 1: Root causes (fix once, unblocks many scripts)

- [x] **R1. Default paths point to Omri's local disk layout.** **[Omri branch]** This affects 30+ files.
  - *Fixed 2026-11-29. Every default now comes from [_paths.py](_paths.py):*
    - *`RUNTIME = tutorial/runtime` for all outputs. Omri's `runtime/<subfolder>` names are kept, so one script's output is still another's input.*
    - *Melanoma: `MELANOMA_ARTIFACT` (`serialized/Melanoma/4`; Omri's artifact was 4-node), `MELANOMA_GRAPHS`, `MELANOMA_PATIENT_CLASS`, and `MELANOMA_MAPPED_CELLS`. The last is the shared `mapped_cell_types.csv`, because `datasets/melanoma/melanoma_cells.csv` lacks `cell_id`/`pred_mapped`.*
    - *`TNBC_ARTIFACT` (`serialized/TNBC/3`).*
    - *CRC in the same layout as other datasets: `serialized_artifact("CRC", 3|4)`, `CRC_GRAPHS = pet_data/CRC`, `CRC_RUNTIME`. The shared CRC files point to `datasets/crc` (byte-identical). CRC loaders accept the tutorial dict or Omri's bare CISM object.*
    - *CosMx: prepared graphs in `pet_data/<name>`, raw data in `COSMX_SOURCE`, outputs in `COSMX_RUNTIME`.*
    - *SMORE: `SMORE_DIR = tutorial/runtime/smore`, source checkout in `SMORE_SOURCE_DIR`.*
    - *`MULTI_CLASS_RUNTIME`; `multi_class/config.py` now takes all its locations from `_paths`. Also `FANMOD_BINARIES`.*
  - *Missing inputs: any default that doesn't exist yet goes through `require_path()`, which stops with what's missing and the producing script or the flag to pass. Readers that used to return empty frames (density and split reports) now fail instead.*
  - *Left alone: shared `/groups/assafza_group/...` paths (all exist and are readable), and existing `analysis/outputs/...` defaults. Three Omri-only inputs keep their `/home/omriavit` path behind a `require_path` explanation: `replot_original.py`'s old notebook and helpers.py, and `figure_marker_ownership.py`'s pasted PNG.*
  - *Checks: everything compiles; 134 of 137 guarded modules import (the other 3 are R2/R4); producer and consumer paths across folders resolve to the same files; tests pass; no stray outputs.*
  - **Old locations used:** `melanoma_tutorials/...`, `tutorials/...`, `data/...`, `REPO_ROOT/FANMOD_binaries`, `REPO_ROOT/multi_class/runtime`, plus about 20 defaults under `/home/omriavit/...`, which you can't read.
  - **Real locations:** `pet_data/Melanoma`, `tutorial/runtime/serialized/<DS>/<size>/` and `cism/FANMOD_binaries`.
  - **Some readers fail silently instead of raising.** For example, `generate_motif_density_report.read_csv` returns an empty frame, so the report comes out empty.
  - **Fix:** put the canonical locations in [_paths.py](_paths.py) (e.g. `PET_DATA`, `SERIALIZED`, `FANMOD_BIN`, `RUNTIME`) and use them everywhere.
- [x] **R2. Missing modules.** **[Omri branch]** *Fixed 2026-11-29 (except `auxiliary.smore_adapter`, which is O7 and skipped for now).*
  - **`multi_class`:** 6 scripts import it as a top-level package, but it lives at `analysis/multi_class/`. Separately, [multi_class/config.py:7](multi_class/config.py#L7) uses `PROJECT_ROOT = parents[1]`, which now means `analysis/`, so all of its data paths are wrong. **Fix:** `git mv analysis/multi_class multi_class` to match Omri, then repoint its config to `pet_data/Melanoma` and `cism/FANMOD_binaries`. *(The config paths are fixed by R1: `config.py` now takes every location from `analysis._paths` and works whether imported as `analysis.multi_class.config` or `multi_class.config`. Only the package location and imports remain.)*
    - *Fixed 2026-11-29. The package stays in `analysis/multi_class/` (your choice, not moved to the repo root like Omri's). Every import now uses `analysis.multi_class.*`: the 5 scripts (draw_shared_split_stable_motifs, run_absent_3node_melanoma, crop/split_fov_scale_experiment, additional_uncertainty), `run_analysis.py` (its path fix now adds the repo root, so both `python -m analysis.multi_class.run_analysis` and `python analysis/multi_class/run_analysis.py` work) and `tests/test_multi_class.py`. The test used to pass only because other test files put `analysis/` on `sys.path`; it now passes on its own (7 passed). README command updated. `multi_class` now loads under a single module name.*
  - **`pairwise`:** *fixed by O6.* Because of it, `permutation_controls/run_cism_label_permutation_test.py` fails on import, and so do **10 of the 16 melanoma_characterization scripts** that import its `DEFAULT_*` constants.
  - **`cism.fanmod_postprocess`:** *fixed by O1.*
  - **`auxiliary.smore_adapter`:** see O7.
- [x] **R3. Two FOV naming styles.** (Confirmed)
  - *Fixed 2026-11-29. One naming style: FOV labels are `FOV<id>` (`FOV10`, `FOV10_p02_r00_c01`, `FOV10_crop090_b03`) and graph files are `Patient_<p>_FOV<id>.txt`, never `FOVFOV`. No `FOVFOV` file exists in `pet_data` or on the shared storage.*
  - *New helper module [_fov.py](_fov.py): `graph_filename()` builds file names from either form; `with_fov_labels()` turns the bare ids CISM stores in artifacts (`"10"`, parsed from the file name) into labels. It is applied where artifact FOVs are joined with cell-table, scale-table or split/crop-metadata labels.*
  - *Changed files:*
    - *spatial_scale: `fov_spatial_scale_by_class` and `audit_melanoma_fov_patient_mapping` (regexes), split/crop graph writers, and artifact loads in `fov_scale_motif_counts`, `split_fov_scale_experiment`, `crop_fov_scale_experiment`, `split_resolution_stringency_and_retention`, `final_fov_scale_tests`, `compile_cropped_fov_report`, `plot_original_19_motif_patient_crop_heatmaps`, `generate_fov_scale_reports`.*
    - *`cohort_imbalance/correct_split_fold_union_stability`, `spatial_density/motif_density_analysis` (graph path), `patient_level_validation/composition` (graph path).*
    - *`multi_class/data_artifacts` (strips the `FOV` prefix from the cell table before the core builder adds its own).*
    - *`crc_characterization/create_crc_clr_motif_panels` (artifact FOV vs `FOV{n}`).*
  - *Verified on real data: joining the Melanoma 3-node artifact with the FOV scale table gave counts for 0/76 FOVs before and 76/76 (mean 706 motifs) after. Split/crop labels survive the round trip file name → CISM parse → label. The audit regex matches 118/118 graph files, and the multi_class builder names match 118/118 existing graphs. Tests pass; 136/137 modules import (the remaining one is R4).*
  - *Unchanged (already consistent): marker_ownership (the motif-instance hits use `FOV10` like the cell tables), motif_clustering (groups by FOV only), and the `multi_class` FANMOD cache names.*
  - Current graphs are named `Patient_3_FOV10.txt`, and the current artifact stores FOV as `"116"`. Some scripts expect `FOVFOV10` or `"FOV116"`.
  - **FileNotFoundError, or "no FOVs found":**
    - [spatial_scale/fov_spatial_scale_by_class.py:40](spatial_scale/fov_spatial_scale_by_class.py#L40)
    - [spatial_scale/audit_melanoma_fov_patient_mapping.py:24](spatial_scale/audit_melanoma_fov_patient_mapping.py#L24)
    - [patient_level_validation/composition.py:122](patient_level_validation/composition.py#L122)
    - `spatial_density/motif_density_analysis.py` (`graph_path_for_fov`)
  - **Empty or zero results with no error:**
    - [spatial_scale/fov_scale_motif_counts.py:117](spatial_scale/fov_scale_motif_counts.py#L117): a left join plus `fillna(0)` makes every count 0.
    - [generate_fov_scale_reports.py:76](spatial_scale/generate_fov_scale_reports.py#L76): the native sets are empty.
    - [compile_cropped_fov_report.py:124](spatial_scale/compile_cropped_fov_report.py#L124): the native mean is NaN.
    - [plot_original_19_motif_patient_crop_heatmaps.py:96](spatial_scale/plot_original_19_motif_patient_crop_heatmaps.py#L96): the 100% column is 0.
    - [split_fov_scale_experiment.py:371](spatial_scale/split_fov_scale_experiment.py#L371): Jaccard is 0.
  - **The reverse case:** [multi_class/data_artifacts.py:265](multi_class/data_artifacts.py#L265) builds `FOVFOV10` names, because the `fov` column in `mapped_cell_types.csv` already contains "FOV10".
  - **Fix:** normalize FOV to the bare number in one helper (strip a leading "FOV") and use it everywhere.
- [x] **R4. `python -m` (as the README says) breaks bare sibling imports.**
  - *Fixed 2026-11-29:*
    - *`cism_robustness_revision/` now has an `__init__.py`. Its 11 files import `analysis.cism_robustness_revision.analyze` / `.additional_uncertainty`, with the same path boilerplate as the rest of `analysis/`.*
    - *`validate_independently.py` imports `analysis.patient_level_validation.interactions`.*
    - *`run_analysis.py` was done in R2.*
  - *Nothing in `analyze.py` defines a class, so pickles written under the old module name still load.*
  - *Checks: all 180 modules import; `--help` works both with `-m` and by file path from another folder; the README's unittest command passes (6 tests).*
  - **Affected files:**
    - All of `cism_robustness_revision/`: `from analyze import ...` and `from additional_uncertainty import ...`. The folder also has no `__init__.py`.
    - [patient_level_validation/validate_independently.py:139](patient_level_validation/validate_independently.py#L139): `import interactions`.
    - [multi_class/run_analysis.py:12](multi_class/run_analysis.py#L12): only works as `python analysis/multi_class/run_analysis.py`.
  - **Fix:** use package-relative imports and add `__init__.py`.
- [x] **R5. Scripts with no argument parser, or code that runs on import.** `--help` actually runs them, and so does importing.
  - *Fixed 2026-11-29:*
    - *61 guarded scripts without a parser now call `argparse.ArgumentParser(description=__doc__).parse_args()` first in their main guard: `--help` prints the docstring and exits, unknown flags are rejected, behaviour is otherwise unchanged. `plot_cropped_fov_compact_summary.py` declares the `--force` flag it reads from `sys.argv`. `test_analysis.py` is left alone, because `unittest.main()` handles its own flags.*
    - *Four scripts did their work on import: `compile_report.py`, `create_crc_original_14plus_report.py`, `make_crc_cell_type_hierarchy.py`, `plot_cluster4_hev_profiles.py`. Their work now sits under `if __name__ == "__main__":`, from the first side-effecting line on, with the parser line added. Names stay module-global; string literals were verified unchanged.*
    - *Output folders are now created just before the first write, after inputs load, so a failed run leaves nothing behind: `correct_split_fold_union_stability.py`, `generate_imbalance_report.py` (also creates the missing `OUTPUT_DIR`), and `find_central_marker_examples.py` (also uses `parents=True` and gets the parser line).*
  - *Checks: `-m … --help` works for all 171 entry scripts; all 180 modules import; neither run modified any file in the repo; tests pass.*
  - **They create folders or write output before failing:**
    - `cohort_imbalance/correct_split_fold_union_stability.py` creates the `melanoma_tutorials/...` folder tree at the repo root.
    - `cohort_imbalance/generate_imbalance_report.py` creates `analysis/reports/`, then crashes because it never creates `OUTPUT_DIR`.
    - `cohort_imbalance/plot_imbalance_figures.py`.
    - `multi_class/reporting/make_confidence_panels.py` writes 9 figures.
    - `crc_characterization/make_crc_cell_type_hierarchy.py` writes to `analysis/outputs` and calls `rsvg-convert`.
  - **Everything runs at import time:** `crc_characterization/create_crc_original_14plus_report.py` (also reads `REPO_ROOT/data/...`) and `marker_ownership/plot_cluster4_hev_profiles.py`.
  - The review's `--help` runs triggered these and the stray outputs were deleted.
  - **Fix:** add `if __name__ == "__main__":` and argparse.
- [x] **R6. CosMx patient IDs must be integers.** *Skipped 2026-11-29: the CosMx data will probably be removed from this repo.*
  - `cism/helpers.py` (`analyze_file`) does `df.Patient.astype('int64')`, which crashes **after** FANMOD has run.
  - HNSCC IDs are letters (A–Z) ([prepare_hnscc_cosmx_rna_cism.py:201](cosmx_preparation/prepare_hnscc_cosmx_rna_cism.py#L201)). cSCC uses `SU001`, `Nontrial1` or `slide1-fov3` ([prepare_cscc_cosmx_cism.py:223](cosmx_preparation/prepare_cscc_cosmx_cism.py#L223)). `prepare_cscc_cosmx_labeled_candidate.py --no-numeric-patient-ids` has the same problem.
  - Omri's `int16` has the same limitation.
  - **Fix:** map IDs to integers in the preparers and write a lookup CSV.
- [x] **R7. Dependencies.**
  - *Fixed 2026-11-29:*
    - *`requirements.txt`: `matplotlib==3.10.6` (matches `myenv310`; has `tick_labels=`), plus `optuna==4.9.0`, `numba==0.62.1`, `umap-learn==0.5.7` and `pytest==9.1.1`. A header notes it needs Python ≥ 3.10, since matplotlib 3.10 dropped 3.9.*
    - *`umap-learn` 0.5.7 is the newest release compatible with the pinned `scikit-learn==1.3.2` (0.5.8+ needs ≥1.6).*
  - *Checks: pip's resolver installs the whole file from scratch for Python 3.10 (dry run, 157 packages, no conflicts).*
  - *Installed `umap-learn` and `pytest` into `myenv310`. This only added 5 packages (umap-learn, pynndescent, pytest, iniconfig, pluggy); nothing existing was upgraded or removed. A UMAP fit runs, and `python -m pytest tests` now works directly (66 passed, 2 skipped).*
  - *`analysis/README.md` updated.*
  - *Without `umap`, `fanmod_patient_motif_clustering.py` skipped its UMAP view silently (the report said "UMAP available: False"), so earlier runs in this env had no UMAP panel.*
  - *Not changed: the other pins are older than `myenv310` (e.g. numpy 1.24.4 vs 2.2.5, scikit-learn 1.3.2 vs 1.7.2). Re-pinning everything would touch the tutorials and the torch baselines, so it's left for a separate decision.*
  - `umap-learn` (motif_clustering), `optuna` and `numba` are used but not in `requirements.txt`. `umap` isn't installed in `myenv310`. `pytest` is missing too.
  - The `matplotlib==3.7.0` pin is stale (the env has 3.10.6, and `noise_robustness` needs ≥3.9 for `tick_labels=`).

---

## Part 2: Silent wrong results (most important for the paper)

- [ ] **S1. Motif-induced pairwise matrices count each edge in one direction only.** (Confirmed by reading)
  - **What happens:** each motif edge adds to `M[type(left), type(right)]`, and node order is arbitrary, so the A–B mass is split at random between (A,B) and (B,A).
  - **Where the core fits in:** `cism/helpers.create_weight_matrix_from_motifs` works the same way in **both** branches. [figures/helpers/motifs.py:77](../figures/helpers/motifs.py#L77) fixes it afterwards with `(M + M.T)/2`. The analysis scripts never do.
  - **Affected files:**
    - [absent_motifs/build_absent_motif_induced_pairwise.py:160](absent_motifs/build_absent_motif_induced_pairwise.py#L160)
    - [absent_motifs/plot_absent_antimotif_overview_no_filter.py:208](absent_motifs/plot_absent_antimotif_overview_no_filter.py#L208)
  - **Why it's wrong:** the tissue baseline (`baselines/pairwise/reader.py:36`) counts both directions. So the JS distances against the baseline are inflated, the chi-square/G p-values go to ~0 as an artifact, and the "top interactions" ranking lists A→B and B→A as separate rows. `noise_robustness/cism_noise_robustness.py:307` does this correctly.
  - **Fix:** add each edge to both directions (or symmetrize afterwards), the same way the baseline does.
- [x] **S2. The chi-square and G tests are on the wrong scale.** *(moot: `permutation_controls/` deleted 2026-12-01)*
- [x] **S3. The permutation test's observed AUC isn't comparable to its null.** *(moot: `permutation_controls/` deleted 2026-12-01; `figures/scripts/permutation_control.py` runs the original and the shuffles through the same search)*
- [ ] **S4. CISM and SMORE use different stringency cutoffs.** (Confirmed by reading) *(2026-12-01: SMORE part fixed. The new `evaluate_smore_matched.py` selects with `prevalence > threshold`; `build_clean_stringency_csvs.py` and `plot_smore_matched_auc.py` were removed. Still open: `select_motifs_by_label` in cohort_imbalance, the same fix as S17.)*
  - The core (both branches) keeps a motif if `patient_percentage > shared_percentage`. The SMORE evaluators use `>=`: [evaluate_smore_matched.py:133](smore_comparison/evaluate_smore_matched.py#L133), [build_clean_stringency_csvs.py:250](smore_comparison/build_clean_stringency_csvs.py#L250), and `select_motifs_by_label` in cohort_imbalance.
  - Every grid value (0.20, 0.25, …, 0.50) is exactly n/20 for NN, and 0.50 is 9/18 for NP, so the two rules select different motifs at the same nominal setting.
  - `plot_smore_matched_auc.py` mixes CISM benchmark AUCs (`>`, failed folds scored 0.5) with a `>=` point into one "FANMOD+" line. *(2026-12-01: the AUCs are no longer hardcoded; they now come from `cism_benchmark_smore_provisional_auc.csv` plus the clean-grid 0.50 point, but the two rules are still mixed.)*
  - **Fix:** use `>` everywhere, matching the core.
- [x] **S5. SMORE: AUCs over different patient subsets, and overlay from the wrong cohort.** *(fixed 2026-12-01 by taking Omri's published SMORE pipeline. The scripts below were removed. The new evaluator keeps all 38 patients, scores folds without motifs 0.5 / absent-neutral / forced-wrong, and reports `failed_folds`, `valid_folds` and `auc_reportable`. A motif and its reverse count as one (`canonical_consensus`). The 1-based cell codes are intentional: SMORE reserves 0, and nothing maps them back to names any more.)*
  - [build_clean_stringency_csvs.py:160](smore_comparison/build_clean_stringency_csvs.py#L160) and `:294` drop folds with no motifs before computing AUC, so each method's AUC comes from a different, smaller patient subset. `plot_auc_stringency_clean.py` doesn't show `valid_folds`.
  - [fuse_smore_cism_plots.py:233](smore_comparison/fuse_smore_cism_plots.py#L233) overlays **cSCC CosMx** (Responder/NonResponder) "CISM4" counts on melanoma NN/NP SMORE curves. *(2026-12-01: the CosMx producer is deleted, so this overlay can no longer run at all; remove it, see the sweep section)*
  - `prepare_smore_melanoma_matched.py:98` writes 1-based cell codes, while `plot_smore_cism_pipeline_auc.py:113` builds 0-based labels (plausible off-by-one).
  - `compact_smore_results.motif_stringency` treats A-B-C-D and D-C-B-A as different motifs.
- [ ] **S6. Leakage that makes LOOCV results look better than they are.** (Confirmed by reading)
  - `multi_class/evaluate.py` (`evaluate_multiclass_panel`) scores a panel picked by `motif_panels.select_full_comparison_motifs` on **all** patients. Stringency is also tuned on the full cohort.
  - In `multi_class/confidence_stacking.py`, the meta-model's training features come from base models that saw the held-out patient's label.
  - In [noise_robustness/motif_noise_summary.py:405](noise_robustness/motif_noise_summary.py#L405) (`evaluate_stringency_auc`), the candidate pool is `discriminative_motifs*.csv` (about 19 motifs already selected on the whole cohort). Thresholds below the export's own stringency can't add motifs. `create_motif_noise_pdf_report.py` presents these as "Best AUC by Noise". The README marks this path as superseded, but it still runs.
  - [cohort_imbalance/imbalanced_bootstrap_stringency.py:356](cohort_imbalance/imbalanced_bootstrap_stringency.py#L356) reports `optimal_auc` as the best of 10 Optuna trials on the same LOOCV predictions, despite the "leakage-safe" docstring.
  - `absent_motifs/export_absent_motif_figure_panels.plot_auc` (63-76) plots the best trial in each stringency bin (an upper envelope).
  - **Fix:** select inside each fold (nested CV), or report these as optimistic.
- [ ] **S7. The tissue density comparison is biased against NN only.** (Confirmed with data)
  - [spatial_density/generate_patient_tissue_density.py:212](spatial_density/generate_patient_tissue_density.py#L212) assumes every image is 2048 px.
  - 7 of the 40 NN FOVs are 1024 px, and 0 of 36 NP. For those, about 21 of 121 edge patches get roughly 4× lower density, which confounds NN vs NP.
  - **Fix:** read each image's size, or the real patch area.
- [ ] **S8. More density statistics problems** (`spatial_density/`).
  - `motif_density_analysis.py` (`summarize_metric`) ranks `|mean − null_mean|` against single null draws, which makes p and q far too conservative. The edge-corrected script does it correctly with replicate means.
  - The `random_point` null doesn't count the motif's own cells and is centred anywhere in the bounding box, including empty space. Observed density always includes about 4 own cells, roughly +10% at 100 px. That inflates "observed > null" in `test_motif_point_null_wilcoxon.py`, `remake_100px_density_039um.py` and the complementary report.
  - `find_motif_hits` uses `subgraph_monomorphisms_iter` (non-induced), but FANMOD motifs are induced.
  - **Pixel size is inconsistent:** most files assume 0.5 µm/px, and `remake_100px_density_039um.py` asserts 0.39. `plot_corrected_point_null_density.py:250` mixes the two.
- [ ] **S9. Typo in the cohort-imbalance notebook.** In `cohort_imbalance/imbalanced_bootstrap_results.ipynb` cells 22 and 28, `getattr(best_feature_conf, 'shared_fractionage', ...)` should be `shared_percentage`. It always falls back to the hardcoded 0.4404145064107466.
- [ ] **S10. Wrong cell-type codebook.** [patient_level_validation/composition.py:129](patient_level_validation/composition.py#L129) decodes tutorial-graph types with `dict(enumerate(sorted(...)))`. The graphs use the original order (100% match vs 64% for the sorted map), so this mislabels types once R3 is fixed. `build_report.py` also claims tutorial graphs "encode types differently", which is no longer true.
- [x] **S11. Melanoma observed vs null use different statistics.** *(moot: `melanoma_characterization/` deleted 2026-12-01)*
- [ ] **S12. absent_motifs: smaller silent issues.**
  - [plot_absent_antimotif_overview_no_filter.py:39](absent_motifs/plot_absent_antimotif_overview_no_filter.py#L39): `CELL_TYPE_ORDER` has no "tumor", so tumor nodes, edges and denominators are dropped (plausible).
  - [run_absent_discriminative_cism.py:350](absent_motifs/run_absent_discriminative_cism.py#L350): `add_dataset` already kept only p<0.05 (over-represented) rows. The z<0 filter then keeps a handful of leftover rows as the "absence" set, and it falls back to the raw FANMOD CSVs only if the result is exactly empty (plausible).
  - `--alpha` above 0.05 is silently capped, because `analyze_motifs`/`_extract_discriminative` hard-filter p<0.05.
- [ ] **S13. A reused cache gives the wrong patients.** [motif_clustering/fanmod_patient_motif_clustering.py:267](motif_clustering/fanmod_patient_motif_clustering.py#L267) overwrites `patient_motif_long.csv` with the label-filtered table. A later run with different `--labels` or a different input source silently reuses it (plausible).
- [ ] **S14. Inferred cluster make-up can be wrong.** [motif_clustering/build_final_fanmod_cluster_report.py:102](motif_clustering/build_final_fanmod_cluster_report.py#L102) (`infer_binary_cluster_counts`) works backwards from accuracy. If both clusters have the same majority label, it returns the first matching split.
- [ ] **S15. Losing the Optuna row label.** In [spatial_scale/split_fov_scale_experiment.py:443](spatial_scale/split_fov_scale_experiment.py#L443), `{"stringency": "optuna_best", **best}`: `best` also has a `stringency` key, which wins, so the row looks like an ordinary grid row.
- [ ] **S16. Tiles from other patients may be included** (plausible). [cohort_imbalance/correct_split_fold_union_stability.py:258](cohort_imbalance/correct_split_fold_union_stability.py#L258) filters split FOVs by `FOV.isin(chosen_fovs)` across all patients. Filter on (patient, FOV) instead.
- [ ] **S17. The cohort_imbalance selector isn't CISM's.** `select_motifs_by_label` (`imbalanced_bootstrap_stringency.py:226`) uses `>=` and ranks by patient percentage. CISM uses `>` and takes the top rows by `Freq`. The "native 19 motifs" reference reused by `reference_mapping.py` and the notebook is therefore not CISM's actual selection.

---

## Part 3: Broken by folder (crashes; not covered by Part 1)

### absent_motifs
- [ ] [plot_optimal_absent_discriminative_motifs.py:42](absent_motifs/plot_optimal_absent_discriminative_motifs.py#L42): `--base-dir` does nothing, because `--pairwise-dir` and `--cism-path` default to module constants. Line 85 creates only `args.output.parent`, then writes `legend_output`.
- [ ] `write_absent_motif_analysis_report.py:80` and `write_absent_motif_pdf_report.py:77` raise KeyError on `summary['fanmod_files_scanned']` for runs built from the artifact.
- [ ] **Hardcoded expected results:**
  - `plot_optimal_absent_3node_interactions.py:174` requires 15 motifs (12 NP / 3 NN).
  - `plot_optimal_absent_3node_count_scatter.py:28` requires 15.
  - `export_absent_motif_figure_panels.py:183` requires 19 NN / 26 NP, and the titles hardcode those counts.
  - The 3-node scripts reject triangle motifs.

### cism_robustness_revision
- [x] `additional_uncertainty.py:32` and `:158` use `ROOT/'multi_class/runtime/...'`. Line 161 uses `melanoma_tutorials/pet_data/...`. *(fixed by R1)*
- [x] `tnbc_extension.py:112` uses `tutorials/runtime/serialized/TNBC_cism_ready.pkl`; the file is now `tutorial/runtime/serialized/TNBC/3/`. **[Omri branch]** *(fixed by R1)*
- [x] `additional_uncertainty.py:26` puts `analysis/` on `sys.path`, so `multi_class` resolves there, but then `multi_class.config.PROJECT_ROOT` is wrong (R2). *(resolved by R1+R2: imports use `analysis.multi_class`, and `config.py` takes its paths from `_paths`)*

### cohort_imbalance
- [x] `generate_imbalance_report.py`: it creates `REPORT_DIR` but writes `PANEL_CD_CSV` into the never-created `OUTPUT_DIR`. *(fixed by R5)*
- [ ] `draw_shared_split_stable_motifs.py:135` hardcodes motif IDs instead of reading the stability outputs, and `.iloc[0]` at lines 107 and 120 raises IndexError if an ID is missing.

### cosmx_preparation
- [x] `run_cscc_cosmx_tutorial_pipeline.py:94` and `:104` use `REPO_ROOT/"data"` and `REPO_ROOT/"FANMOD_binaries"`. FANMOD fails and the script stops with "produced no parsed motifs". *(fixed by R1)*
- [x] `prepare_hnscc_cosmx_rna_cism.py:154`: FOVs missing from the TMA map become a patient named `"nan"`. At `:128` the nearest-neighbour fallback can create self-loops; the cSCC version guards against this. *(moot: `cosmx_preparation/` deleted 2026-12-01)*

### crc_characterization
*Folder deleted 2026-12-01: its figures are reproduced by figures/scripts (motif_instances_vs_patient_count.py per-patient bars, motif_induced_cell_type_distribution.py) or made by hand (BioRender diagrams, napari tissue maps). `CRC_DATA_PROVENANCE.md` moved to `datasets/crc/`.*

### marker_ownership
- [x] [plot_unidentified_motif_cluster_enrichment.py:62](marker_ownership/plot_unidentified_motif_cluster_enrichment.py#L62): the default `--notebook` is `REPO_ROOT/unidentified_post_process.ipynb`, which only exists in Omri's branch. **[Omri branch]** *(fixed by R1)*
- [x] `figure_marker_ownership.py` reads a `/home/omriavit/.codex/attachments/...png` path (a pasted clipboard image). *(fixed by R1)*
- Otherwise clean: all imports resolve, the signatures match `prepare_from_centroids`, and the CSV columns are consistent.

### melanoma_characterization
*Folder deleted 2026-12-01: the permutation AUC test is covered by `figures/scripts/permutation_control.py`. The 2026-11-30 run of its scripts is kept in `figures/results/Omri-melanoma-characterization/`.*

### motif_clustering
- [x] [plot_all_motif_pca_kmeans_cutoffs.py:38](motif_clustering/plot_all_motif_pca_kmeans_cutoffs.py#L38) uses `LABELS_CSV = REPO_ROOT/melanoma_tutorials/pet_data/...`. That also breaks `compare_all_motif_log_raw_kmeans.py` and `probe_raw_singleton.py`, which import it. **[Omri branch]** *(fixed by R1)*
- [x] `fanmod_patient_motif_clustering.py:63-89` defaults to `REPO_ROOT/multi_class/runtime/...`. **[Omri branch]** *(fixed by R1)*
- [ ] **Shape checks don't match the producer's defaults:**
  - `plot_fanmod_pc_shap.py:43` requires a (38, 1000) matrix, and `plot_all_motif_pca_*` require (38, 59359).
  - The producer's default is `--top-motifs 2500`, and its default output folder name differs from the `..._tutorial_artifact` folder the consumers expect.

### multi_class
- [ ] *(The R2 part is fixed; the PP part below is still open.)* [config.py:7](multi_class/config.py#L7): see R2. Also, `pet_data/Melanoma/patient_class.csv` has no PP patients (20 NN / 18 NP / 13 PN), so the "all classes" variants silently run as 3 classes, and the macro and PP AUCs come out NaN.
- [x] `reporting/generate_report.py:24` and `results.ipynb` read the labels from `melanoma_tutorials/...`. The notebook resolves its runtime folder from the current directory. *(fixed by R1)*
- [ ] `generate_report.py:27` and the notebook leave out both confidence-stack methods, though `make_confidence_panels` presents one of them as the headline. `make_confidence_panels.py` has every metric and the confusion matrix typed in by hand.

### noise_robustness
- [ ] [report_cism_noise_robustness.py:239](noise_robustness/report_cism_noise_robustness.py#L239): when every run of a class has an empty distribution, `mean_composition` raises ValueError after all the compute has finished (plausible).
- [x] `create_motif_noise_pdf_report.py` defaults point into `/home/omriavit/CISM/CISM_paper_revision/...` (R1). *(fixed by R1)*

### patient_level_validation
- [ ] `build_report.py:206` **overwrites the committed [patient_level_validation/README.md](patient_level_validation/README.md)** with text pointing to a missing `run_all.sh`.
- [ ] `build_pdf_report.py:224` and `:226` read `validation/review.md` and `provenance_audit.md`, which nothing produces. It crashes after rendering most of the PDF.
- [ ] `validate_independently.py:106` and `:242` hardcode seed 20261109 and 20000 permutations, so its asserts fail if `composition.py`/`interactions.py` used other values.

### permutation_controls
*Folder deleted 2026-12-01: `figures/scripts/permutation_control.py` reproduces its CRC and TNBC permutation controls exactly (identical AUCs). `crc_label_permutation.py` and `tnbc_label_permutation.py` moved to `cism_robustness_revision/`, which imports them. The melanoma pipeline's 2026-11-30 outputs are kept in `figures/results/Omri-melanoma-characterization/`.*
- [ ] Old CRC/TNBC outputs will be rejected as "Incompatible completed run" by the moved `crc_label_permutation.py` / `tnbc_label_permutation.py`, because the fingerprint includes the code's SHA and the files changed in the moves. Use new output roots.

### smore_comparison
- [x] `plot_smore_cism_pipeline_auc.py`: needs the private-fork APIs (O7). *(2026-12-01: `smore_comparison/` replaced by Omri's published version.)* `audit_smore_auc_shift.py` and `audit_smore_provisional_permutations.py` reuse `run_cism_pipeline`, so they break too.
- [x] *(moot: the run tag now comes from `settings.RunSettings.tag()`, shared by runner and evaluator; 2026-12-01: `smore_comparison/` replaced by Omri's published version.)* `evaluate_smore_matched.py:25`: the default `RUN_TAG = "p0.001_n0_train50_score10"` never matches `run_smore_matched_batch.py:200`, which writes `g{graph_mode}_...`. The `--source native` path uses it with no override.
- [x] `run_smore_matched_batch.py:164`: the default `--source ROOT/external/SMORE` doesn't exist, so the `git rev-parse` crashes. The MATLAB path `/storage/modules/packages/matlab/R2023b/bin/matlab` is hardcoded. *(source path fixed by R1; the new runner takes MATLAB from `--matlab`, `SMORE_MATLAB` or PATH and defaults `--source` to `SMORE_SOURCE_DIR`)*
- [x] `fuse_smore_cism_plots.py` reads `tutorial_runtime/...` (doesn't exist) and `PAPER_PAGE=/tmp/motifs_pdf/page10.png`. *(fixed by R1)*
- [x] *(2026-12-01: `smore_comparison/` replaced by Omri's published version.)* `plot_smore_matched_auc.py:87` names any `path_probability < 1` output `smore_10pct_cism_auc`.

### spatial_density
- [x] Defaults point to `melanoma_tutorials/`: `motif_density_analysis.py:44-62`, `generate_edge_corrected_motif_density.py:28`, `generate_motif_density_report.py:35`, `generate_motif_density_complementary_report.py:31`, and `motif_density_settings.md`. **[Omri branch]** *(fixed by R1)*

### spatial_scale
- [x] `final_fov_scale_tests.py:32` reads `asymmetric_stringency/` from `RUNTIME`, but `tutorial/cism_tutorial.py:434` writes it to `tutorial/runtime/asymmetric_stringency`. *(fixed by R1)*
- [ ] `compile_split_fov_final_report.py:158` reads `motif_patient_enrichment_counts_native_vs_split2.csv`, which nothing produces.
- [x] Split and crop take `MOTIF_SIZE=4` from `multi_class.config`. If the native reference is the 3-node artifact, motif IDs never overlap and retention reads 0 with no error (plausible). *(resolved by R1: the native reference is now the 4-node `MELANOMA_ARTIFACT`, the same size as split/crop)*
- [ ] `crop_fov_scale_experiment.py:333` and `:382`: the summarize stage ignores `--labels`.
- [x] `plot_cropped_fov_compact_summary.py:27` imports the whole crop module, which drags in `multi_class`, but only uses `artifact_path`. *(resolved by R2: the `multi_class` import now works)*

---

### Found while fixing R1 (2026-11-29)
- [x] `marker_ownership/find_central_marker_examples.py` reads `analysis/outputs/motif_marker_ownership/central_marker_examples` before parsing arguments, so even `--help` fails when that folder is missing. *(fixed by R5)*
- [ ] `cism_robustness_revision/reference_mapping.py` reads `artifact['common_cells_type']`, a key the tutorial artifacts don't have.
- [ ] `cism_robustness_revision/crc_extension.py` and `tnbc_extension.py` assert sha256 checksums of Omri's historical permutation summaries, so they will fail with summaries made from your artifacts.
- [ ] `spatial_density/motif_density_analysis.py` needs `analysis/outputs/notebook03_selected_discriminative_motifs.csv`, which no script in this repo produces (Omri exported it from his notebook 03). It is read even when `--motif-ids` is given.
- [x] Locations added locally (not in `_paths.py`): *(closed 2026-12-01: the CosMx one is moot, and the SMORE ones are documented under O7 and S5)*
  - `COSMX_RUNTIME/hnscc_cosmx/reconstructed_rna_subtypes` (the HNSCC producer and consumer agree on it)
  - `SMORE_DIR/omri_cism_fork` (O7)
  - `SMORE_DIR/motifs_pdf_page10.png`
- [x] `multi_class/reporting/generate_report.py` has no argparse either: running it with `--help` writes a report (add to R5). *(fixed by R5)*

### Found in the 2026-12-01 sweep
- [x] `analysis/README.md` topic table still links the deleted `cosmx_preparation/`. *(row removed 2026-12-01)*
- [x] *(done 2026-12-01: the overlay script was removed with the SMORE replacement, and both constants were deleted)* `_paths.py` still defines `COSMX_SOURCE` and `COSMX_RUNTIME`. The only user is `smore_comparison/fuse_smore_cism_plots.py`, whose "CISM4" overlay reads CosMx pipeline outputs that can no longer be produced, so its `require_path` check always fails. Remove the overlay and the two constants.
- [x] `source_layout.json` still lists 49 targets that don't exist (Omri-only root files, plus the deleted `analysis/cosmx_preparation`). *(file deleted 2026-12-01; Omri's layout is still recorded in `origin/omri-revision`)*
- Re-checked and still present: every other open item in Parts 2-4. All 146 modules import; tests pass.

## Part 4: Low priority and docs

- [ ] **Reports with fixed numbers that won't update on a rerun:**
  - `build_final_fanmod_cluster_report.py:234`
  - `analyze_fanmod_pc_label_association.py:129`, `:397`
  - `compare_all_motif_log_raw_kmeans.py:215`
  - `patient_level_validation/build_report.py:65-185` (e.g. 428411 cells, p=0.523908)
  - `compile_split_fov_final_report.py:206`, `:358`
  - `final_fov_scale_tests.py:459`
- [ ] **READMEs refer to launchers that weren't brought over:** `run_all.sh`, `run_motif_noise_summary.sh` (`report_cism_noise_robustness.py:620`), and `.venv-noise`. Command blocks were left empty in `README-crc-label-permutation.md`, `README-tnbc-label-permutation.md` and `README-motif-noise.md` (lines 3-8, 69-71).
- [ ] The TNBC README says the fixed optimum is 0.4404145. The current artifact gives 0.4323220 (trials 0 and 2 tie at AUC 0.847619). The code uses the artifact value, so only the docs are wrong.
- [x] [README.md](README.md) says to run `python -m pytest tests`, which needs `pytest`, and the `-m` examples hit R4. *(fixed by R4 + R7: pytest is in requirements and installed, and `-m` works)*
- [x] `source_layout.json` lists 54 targets that aren't in this branch. These are the Omri-only root files: `GCN/`, `CISM_on_CRC.ipynb`, `melanoma_tutorials/`, `multi_class/`, `pairwise/`, `tutorials/`, `setup.py`, the old `cism/*` leftovers and others. *(file deleted 2026-12-01)*

---

## Checked and clean
- **Static checks:** pyflakes finds no undefined names in any folder.
- **Calls into `cism`:** almost all of them match the current core. The exceptions are O7, and O1/O2 where Omri's newer code is needed.
- **`__file__` path arithmetic** (`parents[2]`, `ANALYSIS_DIR`) is correct after the move into subfolders.
- **Permutation design:** labels are shuffled per patient, selection is re-run in each fold, the p-value formula is correct, and every permutation has its own seed.
- **Producer/consumer hand-offs are consistent** in crc_characterization, cohort_imbalance, marker_ownership and spatial_scale, and between `noise_robustness`'s producer and report.
- **`noise_robustness/cism_noise_robustness.py`:** its fold-level selection matches the core.
