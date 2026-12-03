# SMORE: 10% sampled and full-path modes

This directory contains the latest matched-cohort pipeline. Both modes use the same 38 melanoma patients (20 NN, 18 NP), 76 FOVs and 863,448 CISM-retained cells. SMORE builds its own Delaunay graph on those cells; matching cells does not imply matching CISM's graph edges.

| Setting | `sampled` | `full` |
| --- | --- | --- |
| Eligible four-cell radial-path sampling probability | 0.1 | 1.0 |
| Motif cap | Uncapped (`0`), with the upstream stopping criteria | Same |
| Training/scoring iterations | 10 / 2 | Same |
| Enrichment option | Disabled | Same |
| Random seed | 1240 | Same |
| Default backend | GPU | GPU |

The presets in [presets/](presets/) are the complete supported protocol. Sampling selects paths, not cells or patients, and does not promise an exactly 10%-sized subset. Full-path enumeration still uses the reduced iteration settings and disabled enrichment option; it is not an upstream-default SMORE run. `noenrich` does not mean an absent-motif analysis.

## Files

| File | Responsibility |
| --- | --- |
| [prepare_smore_melanoma_matched.py](prepare_smore_melanoma_matched.py) | Match original graph vertices to raw coordinates/types and prepare portable per-FOV inputs. |
| [run_smore_matched_batch.py](run_smore_matched_batch.py) | Select a mode/FOV/backend, validate upstream and completed outputs, invoke MATLAB, and record provenance. |
| [run_smore_matched_fov.m](run_smore_matched_fov.m) | Construct the graph and shuffled control, discover motifs, and export native objects, catalogs and settings. |
| [evaluate_smore_matched.py](evaluate_smore_matched.py) | Validate all 76 outputs, construct patient features, and run fold-local LOOCV. |
| [settings.py](settings.py) | Shared preset, cohort and output validation. |
| [smore_matlab_shims/](smore_matlab_shims/) | CPU compatibility implementations, loaded only for the CPU backend. |
| [../../tests/test_smore_pipeline.py](../../tests/test_smore_pipeline.py) | Preparation, preset, resume and simulated MATLAB integration checks. |
| [../../tests/test_evaluate_smore_matched.py](../../tests/test_evaluate_smore_matched.py) | Scientific evaluation and failed-fold policy checks. |

Historical notebook adapters, provisional AUC comparisons, special-purpose pilots, scheduler launchers, plotting/report builders and job-ID-specific timing scripts are excluded from this publication directory. Earlier versions remain in Git history. Inputs and generated results are not bundled.

## Install the upstream source and dependencies

Run from the CISM repository root. The Python entry points require Python 3.9+ and the packages in this directory's requirements file; the full CISM installation is not needed for these commands.

```bash
python -m pip install -r analysis/smore_comparison/requirements.txt
git clone https://github.com/zsamadi/SMORE.git tutorial/runtime/smore/SMORE
git -C tutorial/runtime/smore/SMORE checkout 580338e5ffd473a011d9f1a658df138a42824417
```

The runner requires this exact upstream commit and rejects tracked source modifications. Upstream source files are not copied into this repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and the license notice for the CPU-derived code.

The tested native environment is Linux with MATLAB R2023b. MATLAB must have a working license, a configured C compiler for `mex`, and the upstream runtime dependencies. GPU execution also needs a supported GPU and Parallel Computing Toolbox. Configure the executable using `--matlab /path/to/matlab`, the `SMORE_MATLAB` environment variable, or `matlab` on PATH.

Compile the two extensions from the pinned upstream C sources using MATLAB:

```matlab
mex('-outdir', 'tutorial/runtime/smore/SMORE/func', 'tutorial/runtime/smore/SMORE/func/getZNICIM.c');
mex('-outdir', 'tutorial/runtime/smore/SMORE/func', 'tutorial/runtime/smore/SMORE/func/getBinomLogPvalues.c');
```

Run these commands from the repository root in MATLAB. The Linux runner expects `getZNICIM.mexa64` and `getBinomLogPvalues.mexa64` in the upstream `func/` directory. Compiled extensions are local build products and should not be committed.

## Prepare the matched inputs

Defaults come from `analysis/_paths.py`: the melanoma cell table (`MELANOMA_MAPPED_CELLS`), graphs (`MELANOMA_GRAPHS`, `pet_data/Melanoma`) and labels (`MELANOMA_PATIENT_CLASS`); SMORE outputs go to `SMORE_DIR / "smore_matched"` (`tutorial/runtime/smore/smore_matched`) and the upstream checkout is expected at `SMORE_SOURCE_DIR` (`tutorial/runtime/smore/SMORE`). Pass the flags below to override them. The labels file is headerless (`Melanoma1,NP`); graph files are `Patient_<number>_FOV<number>.txt`. Raw-cell columns are `patient number`, `fov`, `Group`, `pred_mapped`, `centroid-0` and `centroid-1`.

```bash
python -m analysis.smore_comparison.prepare_smore_melanoma_matched \
  --raw-cells /path/to/mapped_cell_types.csv \
  --graph-root /path/to/melanoma_distance_100_XX \
  --labels /path/to/patient_class.csv \
  --output-dir /path/to/smore_work
```

Preparation checks the fixed cohort size, original cell-type codebook, graph/raw row alignment and finite coordinates. Tumor cells and cells absent from the original graphs are excluded. Within each raw FOV, row order must match the historical graph node IDs. Input cell types are shifted by one because SMORE reserves zero. The manifest uses paths relative to the work directory, so the prepared directory can be moved. Absolute input paths from older manifests also work.

The work directory contains `cohort_fovs.csv`, `provenance.json`, `smore_cells.csv` and `fovs/<FOV>.csv`.

## Run either mode

First inspect commands without starting MATLAB:

```bash
python -m analysis.smore_comparison.run_smore_matched_batch \
  --mode sampled --source tutorial/runtime/smore/SMORE \
  --output-dir /path/to/smore_work --fov FOV420 --dry-run
```

Dry-run checks the manifest and selected input paths, then prints the exact MATLAB command. It does not require MATLAB, check upstream installation, or create output directories. Actual execution additionally checks the upstream commit, clean tracked source, compiled extensions and MATLAB executable.

Run all FOVs with one of these commands:

```bash
python -m analysis.smore_comparison.run_smore_matched_batch \
  --mode sampled --source tutorial/runtime/smore/SMORE \
  --output-dir /path/to/smore_work --all-fovs

python -m analysis.smore_comparison.run_smore_matched_batch \
  --mode full --source tutorial/runtime/smore/SMORE \
  --output-dir /path/to/smore_work --all-fovs
```

For a bounded invocation, replace `--all-fovs` with `--fov FOV420`, `--limit 1`, or `--task-id 0`. Task IDs index the manifest sorted by FOV. The runner processes FOVs sequentially; external scheduling can invoke disjoint task IDs. Do not run concurrent writers for the same FOV and mode. `--timeout` sets the per-FOV timeout in seconds (default 84,600).

Add `--backend cpu` to either mode to use the CPU shims. The GPU backend uses upstream functions directly. CPU `scoreWords.m` and `seedEnrichsCount.m` remove unconditional GPU transfers; CPU `URPEN.m` replaces parallel sampling with serial sampling. This changes random-number consumption, so CPU/GPU outputs are not guaranteed identical. GPU parallel scheduling can also affect sampling; a seed alone does not establish bitwise reproducibility.

Run folders retain the names of the completed historical GPU cohorts:

- Sampled: `runs/gdelaunay_p0.1_n0_train10_score2_gpu_noenrich/`
- Full: `runs/gdelaunay_p1_n0_train10_score2_gpu_noenrich/`
- CPU modes omit `_gpu` from the corresponding name.

A FOV is complete only when its nonempty `.mat`, motif catalog and metadata are present and settings validate. Existing complete outputs are checked before skipping, including empty motif catalogs. New runs also record `<FOV>_run.json` with input and wrapper hashes, upstream commit, settings and timing; CPU records include shim hashes. Resume rejects changed inputs/wrappers for records with those hashes. Historical outputs without JSON records can be reused after metadata validation, but their original input/wrapper hashes cannot be established retrospectively. Per-FOV logs are under `logs/<run-tag>/`.

## Evaluate

Extraction and evaluation share the same mode/backend presets:

```bash
python -m analysis.smore_comparison.evaluate_smore_matched \
  --mode sampled --output-dir /path/to/smore_work --status

python -m analysis.smore_comparison.evaluate_smore_matched \
  --mode sampled --output-dir /path/to/smore_work

python -m analysis.smore_comparison.evaluate_smore_matched \
  --mode full --output-dir /path/to/smore_work
```

Use `--backend cpu` when evaluating CPU outputs. Motifs are selected when their within-class patient prevalence is strictly above the stringency, the same rule CISM uses. Evaluation refuses incomplete cohorts or settings that do not match the selected preset. The saved sweep includes AUC, failed-fold counts, held-out predictions, and patient feature tables. A complete run with no significant motifs is reported as failed-feature folds rather than silently dropping patients.

The feature representation is significant (`p < 0.05`) four-cell SMORE consensus families, canonicalized under path reversal. Patient values are summed positive seed-hit counts divided by all sampled paths across that patient's FOVs. This is seed-hit density, not a unique-site frequency or a complete cross-FOV PWM-scoring analysis.

Features are selected using training patients only in each LOOCV fold: class exclusivity, prevalence **greater than or equal to** stringency, and up to 30 families per class ranked by prevalence/patient count/frequency. This preserves the latest native evaluator; it is not the historical CISM adapter's strict-`>` and FOV-row-cap rule. Random forests use seed 0. The sweep stops after more than five training folds lack features; such thresholds are marked nonreportable.

`auc_equal` assigns 0.5 only to failed training folds. `auc_absent_neutral` also assigns 0.5 to held-out patients containing none of the selected motifs. `auc_forced_false` is a pessimistic diagnostic using the true label to score failed folds; it is not a deployable classifier. These policies are exported separately. The five-failed-fold reporting allowance is the retained historical rule, not evidence that a classifier existed in every fold.

The previous special 0.35 script is replaced by:

```bash
python -m analysis.smore_comparison.evaluate_smore_matched \
  --mode full --output-dir /path/to/smore_work --thresholds 0.35
```

Custom threshold grids write `smore_sensitivity_<thresholds>_*` files so they do not overwrite the default `smore_matched_*` sweep. Inspect `auc_reportable` and the failed-fold diagnostics before interpreting AUC. Parameter sweeps do not constitute nested validation.

## Test

```bash
python -m pip install pytest
python -m pytest tests/test_smore_pipeline.py tests/test_evaluate_smore_matched.py
```

Python checks were run with Python 3.9.23, NumPy 2.0.2, pandas 2.3.3 and scikit-learn 1.6.1.

The integration tests use a simulated MATLAB process and synthetic full-cohort manifests; they do not run expensive native discovery. Native execution additionally requires the licensed MATLAB/upstream environment described above.
