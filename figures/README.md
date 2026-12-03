# Figures

Scripts that draw the paper's figures from CISM runs, FANMOD outputs and the datasets' cell graphs.

```
figures/
├── scripts/      one script per figure type (below)
├── helpers/      shared code: dataset registry, graph and motif loading, heatmaps, style
└── results/      generated figures and tables, one folder per dataset (gitignored)
```

## Running a script

Run every script from the repo root. `--help` prints the script's full description and options.

```bash
python figures/scripts/<script>.py --dataset <dataset> [options]
```

Each script writes its figure to `figures/results/<dataset>/`. Scripts that take long to compute also save their numbers there (`.csv` or `.json`) and reuse them on later runs. Motif scripts read the dataset's cached FANMOD results; FANMOD runs only for FOVs that have none. 5-node motif tables can take tens of GB of memory, so run those on a compute node.

### Datasets

`--dataset` takes a key from `helpers/datasets.py`:

| Key | Dataset |
|---|---|
| `tnbc` | TNBC (short- vs long-term survival) |
| `glioma` | Human Glioma (short- vs long-term survival) |
| `melanoma` | Melanoma, current FANMOD rerun |
| `melanoma_old_amos_with_p31`, `melanoma_old_amos_without_p31` | Melanoma NN vs NP on the original FANMOD outputs, with and without patient 31 |
| `melanoma_old_amos_with_p83`, `melanoma_old_amos_without_p83` | Melanoma PN vs NP on the original FANMOD outputs, with and without patient 83 |
| `crc` | CRC (CLR vs DII) |
| `seaad_adnc` | SEA-AD MTG (ADNC Not/Low vs Int/High) |

Not every script accepts every key: survival scripts take only the survival datasets, graph scripts only datasets with cell graphs, and motif scripts only datasets with FANMOD results and a tuned CISM run.

### Common options

These options mean the same in every script that has them. Each script's section below lists which ones it takes.

| Option | Meaning | Default |
|---|---|---|
| `--dataset` | dataset key (see above) | required, unless the script says otherwise |
| `--classes A B` | the two patient classes to compare | the dataset's default pair (NN vs NP for Melanoma) |
| `--motif-size N` | motif size (3, 4 or 5 nodes) | the dataset's tuned size |
| `--stringency S` | discrimination stringency parameter | the dataset's tuned stringency |
| `--max-class-features N` | most motifs kept per class in each leave-one-out fold | the dataset's tuned value |
| `--n-jobs N` | parallel workers; more is faster but takes more memory | per script |
| `--recompute` | recompute the saved numbers instead of reusing them | off |
| `--plot-only` | only redraw the figure from the saved numbers | off |
| `--formats` | output file formats | `png pdf` |

---

## Cohort and cell types

### `short_vs_long_patients.py`
Number of patients still alive over survival time, with the cutoff that splits short- from long-term survival.

- **Common options:** `--dataset` (one or more; default: every survival dataset, i.e. TNBC and Human Glioma), `--formats`.
- No other options.

### `cell_type_distribution_across_patients.py`
Each cell type's share of all graph nodes in each patient class, as side-by-side bars. Also saves the Spearman correlation between the two classes' frequencies (`_spearman.csv`).

- **Common options:** `--dataset` (one or more; default: every dataset with graphs), `--classes`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--orientation {vertical,horizontal}` | bars going up (cell types along x) or right (cell types along y); horizontal figures get a `_horizontal` suffix | `vertical` |

### `cell_type_fraction_per_fov.py`
Each cell type's share of every FOV's nodes, one panel per cell type and one column per patient, to spot outlier FOVs and patients. Ringed dots are FOVs more than 3.5 robust z-scores from the median. Also saves the per-FOV numbers as csv.

- **Common options:** `--dataset`, `--classes`, `--formats`.
- No other options.

## Classification performance

### `auc_vs_stringency_figure.py`
CISM's leave-one-patient-out ROC AUC against the discrimination stringency, one line per motif size, with dashed baselines (pairwise contacts, cell type distribution, GNN, chance). Each point is appended to `auc_vs_stringency_results.csv` as soon as it is computed, so an interrupted run resumes where it stopped.

- **Common options:** `--dataset`, `--classes`, `--max-class-features`, `--n-jobs` (FOVs to run FANMOD on and parse at a time; default 4), `--plot-only`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--motif-sizes N [N ...]` | motif sizes to plot, one line each | `3 4 5` |
| `--stringencies S [S ...]` | coarse stringency grid, refined in steps of 0.02 around the dataset's own stringency | 0.05, 0.10, ..., 0.60 |
| `--no-refine` | score exactly `--stringencies`, without the fine steps | off |
| `--seeds N` | Random Forest seeds 0..N-1 per point; lines are their mean | 5 |
| `--workers N` | stringency x seed points scored at once, one CPU each (same AUCs as 1) | 1 |
| `--skip-baselines` | score only the motifs (for split sweeps that leave the baselines to one job) | off |
| `--results-suffix S` | appended to the results csv name, so jobs that split one sweep each write their own file; merge them into the unsuffixed csv, then `--plot-only` | none |
| `--name-suffix S` | appended to the figure file name (not the csv), to keep an earlier figure | none |
| `--seed-band` | shade +/- 1 SD over the seeds around each line | off |
| `--mark {setting,best}` | box the dataset's configured stringency, or the stringency with the highest mean AUC for its motif size | `setting` |
| `--label-mark` | write the boxed point's mean AUC and stringency beside it (always on with `--mark best`) | off |

### `motif_counts_vs_stringency.py`
Number of discriminative motifs against the stringency, one line per motif size and patient class. Also tabulates the motifs the classifier actually selects at each stringency of the AUC sweep (csv, plus light and dark png tables).

- **Common options:** `--dataset`, `--classes`, `--max-class-features`, `--n-jobs` (FOVs to run FANMOD on and parse at a time; default 4), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--motif-sizes N [N ...]` | motif sizes to plot | `3 4 5` |

### `permutation_control.py`
Patient-label permutation control: CISM's optimized AUC on the real labels against the AUCs on shuffled labels. Runs from a serialized CISM run (tutorial 02's `<dataset>_cism_ready.pkl`), so FANMOD is not rerun. It has two subcommands: `run` scores the original labels or a batch of shuffles, and `aggregate` collects them and draws the histograms of the shuffles' best AUC and stringency (`permutation_control`) and their joint distribution (`permutation_control_joint`).

```bash
python figures/scripts/permutation_control.py run --dataset tnbc --artifact TNBC_cism_ready.pkl --original
python figures/scripts/permutation_control.py run --dataset tnbc --artifact TNBC_cism_ready.pkl --seed-start 0 --count 10
python figures/scripts/permutation_control.py aggregate --dataset tnbc
```

- **Common options (both subcommands):** `--dataset` (any dataset with patient labels), `--classes` (`aggregate` needs the same classes as `run`).
- **Both subcommands:**

| Option | Meaning | Default |
|---|---|---|
| `--output-root PATH` | where the runs are written and read | `figures/results/<dataset>/<dataset>[_<A>_vs_<B>]_label_permutation` |
| `--seed-start N` | first shuffle seed | 0 |

- **`run` only** (also `--max-class-features`, default: the artifact's tuned value, else 30; and `--n-jobs`, default 4):

| Option | Meaning | Default |
|---|---|---|
| `--artifact PATH` | serialized CISM run | required |
| `--original` | score the real labels instead of shuffles | off |
| `--count N` | number of shuffles, seeds `--seed-start` onward | 10 |
| `--grid S [S ...]` | stringencies to search, in order | the artifact's tuning trials |
| `--fixed-stringency S` | stringency at which an AUC is also reported without tuning | the artifact's tuned stringency |
| `--forest-seed N` | Random Forest seed | 0 |
| `--trees N` | trees per forest | 100 |
| `--rng-mode {historical,per-stringency,per-fit}` | where each forest's random state starts: one state over every stringency and fold, a fresh state per stringency, or every forest from the seed | `historical` |

- **`aggregate` only** (also `--formats`):

| Option | Meaning | Default |
|---|---|---|
| `--expected-shuffles N` | number of shuffles to collect, seeds `--seed-start` onward | 100 |

## Discriminative motifs

### `discriminative_motifs.py`
Every discriminative motif of a run, drawn with its nodes coloured by cell type and grouped by the class it discriminates. Under each motif: its FANMOD ID, the share of each class's patients that carry it, and the share of leave-one-out folds that selected it.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 1), `--recompute`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--compare KEY` | a second run of the same FANMOD motifs to draw side by side (e.g. with and without patient 31); output goes to the first dataset's folder | none |
| `--names A B` | short names of the two runs in the comparison | their display names |

### `discriminative_motifs_composition.py`
Cell type composition of every discriminative motif as a heatmap: one column per motif, one row per cell type, each cell the number of the motif's nodes of that type. Columns are grouped by the class the motif discriminates.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 1), `--recompute`, `--formats`.
- No other options.

### `motif_instances_vs_patient_count.py`
Prevalence against abundance of the discriminative motifs: the number of patients each motif occurs in, against its mean number of instances per patient. Highlighted motifs are boxed, numbered I, II, ..., and get a follow-up figure (`_per_patient`) of their instances in each patient.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 4), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--highlight [ID ...]` | FANMOD IDs of the motifs to box; with no IDs, the 3 motifs furthest top-right | the dataset's highlighted motifs |
| `--n-highlight N` | box the N motifs furthest top-right instead | none |
| `--color-by {motif,class}` | a colour per motif, or the two classes' colours | `motif` |

### `motif_induced_cell_type_distribution.py`
Each cell type's share of the nodes of each class's discriminative motifs, with every motif weighted by its mean frequency. Drawn like `cell_type_distribution_across_patients.py`, so the two can be read side by side.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 4), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--orientation {vertical,horizontal}` | as in `cell_type_distribution_across_patients.py` | `vertical` |

## Cell type interactions

### `pairwise_interactions_matrix.py`
Probability that two cell types share an edge in a class's pooled cell graphs. One upper-triangle heatmap per class.

- **Common options:** `--dataset` (one or more; default: every dataset with graphs), `--classes`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--annotate` | write each cell's probability in it | off |

### `motif_induced_pairwise_interactions_matrix.py`
The same probability over the pooled instances of each class's discriminative motifs only, with each motif's edges weighted by its mean frequency.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 4), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--annotate` | write each cell's probability in it | off |

### `motif_induced_pairwise_interaction_by_stringency_parameter_s8_figure.py`
Robustness of the motif-induced interactions to the stringency: the motif-induced matrices at several stringencies, one row per stringency, with each panel's motif count and values written in.

- **Common options:** `--dataset` (default `melanoma`), `--classes`, `--max-class-features`, `--n-jobs` (default 1; 4 ran out of 24 GB on Melanoma 4-node motifs), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--motif-size N` | motif size | 4 (not the dataset's) |
| `--stringencies S [S ...]` | stringencies, one row each | `0.2 0.3 0.4` |

### `interactions_figure.py`
A two-row figure per dataset, laid out like the CRC one: (A) motif-induced and (B) all-edge pairwise interactions, with the two classes side by side on a shared colour scale. Always uses the dataset's default classes, motif size and stringency.

- **Common options:** `--dataset`, `--n-jobs` (default 1), `--recompute`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--all-cell-types` | show every cell type, not only those in a discriminative motif | off |

## Composition against structure

### `composition_structure_gain.py`
What the motifs' spatial structure adds over their cell type composition. Each discriminative motif is replaced by its composition, and patients classified on composition frequencies alone give the baseline AUC. Then each composition in turn is swapped back for its motifs, and the AUC gain is recorded. Bars rank the compositions by AUC above their cell type counts, and the top ones are numbered I, II, ...

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (parallel folds of the hybrid runs; default 1), `--recompute`, `--plot-only`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--baseline-seeds N` | Random Forest seeds the baseline AUC is averaged over | 10 |
| `--seed N` | Random Forest seed of the hybrid runs | 0 |
| `--highlight N` | how many compositions to frame and number (the best without Unidentified cells) | 2 |

### `composition_vs_motif_instances.py`
For each composition that `composition_structure_gain.py` highlights: instances per patient of every motif with that composition (top) and of its discriminative motifs only (bottom), with a Mann-Whitney U test between the classes. Run it after `composition_structure_gain.py`, with the same options.

- **Common options:** `--dataset`, `--classes`, `--motif-size`, `--stringency`, `--max-class-features`, `--n-jobs` (default 1), `--recompute`, `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--highlight N` | how many compositions; must match `composition_structure_gain.py`'s `--highlight` | 2 |

## Composite figures

### `panel_a_schematics/`
Hand-drawn panel A schematics, written in JavaScript (`draw.js`) and exported to SVG, PDF and 300-dpi PNG as `figures/results/<dataset>/panel_a_schematic` and `panel_a_schematic_figure`, for Human Glioma and SEA-AD. Needs Node 16+ (set `NODE` to use another binary) and `rsvg-convert`.

```bash
bash figures/scripts/panel_a_schematics/export.sh
```

- No options: which schematic goes to which dataset is set in `export.js` (`CHOSEN`).

### `main_figure.py`
A dataset's 2x2 main figure: (A) the schematic or the survival plot, (B) cell type frequencies, (C) motif counts against the stringency, (D) AUC against the stringency. B to D are drawn by their own scripts into one figure. It reads only results those scripts have already saved (C: `motif_counts_vs_stringency.py`, D: `auc_vs_stringency_figure.py`; A as a schematic: `panel_a_schematics/`), so run them first.

- **Common options:** `--dataset` (default `seaad_adnc`), `--formats`.

| Option | Meaning | Default |
|---|---|---|
| `--panel-a {schematic,survival}` | panel A: the schematic image or the survival plot (`short_vs_long_patients.py`) | survival for Human Glioma, schematic otherwise |
| `--seed-band` | shade +/- 1 SD over the seeds around panel D's lines | off |
| `--name NAME` | output file name, without extension | `main_figure` |

---

## Paper figures by script

Figure and panel each script draws for each dataset (for example, `3A` or `S8`). `-` means the script is not used for that dataset in the paper, and Not Relevant that it does not apply to the dataset.

| Script | Melanoma NN vs NP | Melanoma PN vs NP | TNBC | CRC | Human Glioma | Alzheimer's |
|---|---|---|---|---|---|---|
| `short_vs_long_patients.py` | Not&nbsp;Relevant | Not&nbsp;Relevant | S14‑A | Not&nbsp;Relevant | - | Not&nbsp;Relevant |
| `cell_type_distribution_across_patients.py` | 2‑B | S12‑A | S14‑B | SCRC‑Cohort‑B | SGlioma‑Cohort‑B | SAD‑Cohort‑B |
| `motif_counts_vs_stringency.py` | 2‑C<br>S6‑A | S12‑B | S15 | SCRC‑Cohort‑C | SGlioma‑Cohort‑C | SAD‑Cohort‑C |
| `auc_vs_stringency_figure.py` | 2‑D<br>S6‑B | S12‑C | 8‑A | SCRC‑Cohort‑D | SGlioma‑Cohort‑D | SAD‑Cohort‑D |
| `discriminative_motifs_composition.py` | 3‑A | - | - | - | - | - |
| `motif_induced_cell_type_distribution.py` | 3‑B | - | - | - | - | - |
| `motif_induced_pairwise_interactions_matrix.py` | 3‑C | S13‑A | S17‑A | SCRC‑dists‑A | SGlioma‑dists‑A | SAD‑dists‑A |
| `composition_structure_gain.py` | 4‑C | - | - | - | - | - |
| `composition_vs_motif_instances.py` | 4‑D | - | - | - | - | - |
| `motif_instances_vs_patient_count.py` | 6‑A<br>6-C | 7‑C<br>7-E | 8‑C<br>8-E | SCRC‑Biology‑A<br>SCRC-Biology-C | - | - |
| `pairwise_interactions_matrix.py` | S2 | S13‑B | S17‑B | SCRC‑dists‑B | SGlioma‑dists‑B | SAD‑dists‑B |
| `permutation_control.py` | S7 | - | S16 | SCRC‑Permutation | SGlioma‑Permutation | SAD‑Permutation |
| `motif_induced_pairwise_interaction_by_stringency_parameter_s8_figure.py` | S8 | - | - | - | - | - |