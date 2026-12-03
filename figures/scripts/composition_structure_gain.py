"""What the spatial structure of the discriminative motifs adds over their cell type composition (Figure 4C): the
composition-matched substitution analysis.

CISM selects the run's discriminative motifs (the union over the leave-one-out folds, as in discriminative_motifs.py)
and replaces each with its cell type composition (the count of each cell type among its nodes); motifs with the same
composition become one feature. Classifying the patients by the frequencies of these compositions alone is the
baseline (CISM's leave-one-patient-out Random Forest, ROC AUC averaged over --baseline-seeds seeds). Then, one
composition at a time, it is swapped back for all the discriminative motifs inducing it (the hybrid representation),
and the patients are classified again (one seed, --seed). The hybrid's AUC minus the baseline is that composition's
classification gain. GetMotifsResult.get_composition_feature_maps builds the feature sets.

The figure: one column per composition, ranked by its hybrid AUC (bars) over the baseline (dashed line), and under
them its cell type counts (drawn as discriminative_motifs_composition.py draws motifs, the rows being the cell types
found in the two classes' graphs). The top --highlight compositions without an 'Unidentified' cell are framed and
numbered I, II, ... (composition_vs_motif_instances.py draws their instances per patient).

The AUCs take a long time (a leave-one-out run per composition), so they are saved as
<results>/composition_structure_gain_<...>.csv (one row per composition: its hash, motifs, AUC, gain and cell type
counts) and <...>_baseline.csv (the baseline AUC per seed), and reused; --recompute redoes them.

Figure 4 of the paper is melanoma NN vs NP on the old FANMOD outputs, 4-node motifs at stringency 0.46: 19 motifs,
19 compositions, baseline AUC 0.655 (10 seeds).

Usage, from the repo root:
    python figures/scripts/composition_structure_gain.py --dataset melanoma_old_amos_with_p31
    python figures/scripts/composition_structure_gain.py --dataset melanoma_old_amos_with_p31 --plot-only
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cell_type_distribution_across_patients import cell_type_frequencies  # noqa: E402
from discriminative_motifs_composition import add_count_legend, draw_count_matrix, motif_composition  # noqa: E402
from figures.helpers.datasets import DATASETS, MOTIF_DATASETS, class_labels, classes_tag, optimal_run  # noqa: E402
from figures.helpers.motifs import discriminative_motifs, hard_discriminative_fc, load_discriminator  # noqa: E402
from figures.helpers.style import (ANNOTATION_COLOR, GRID_COLOR, HIGHLIGHT_COLORS, apply_style,  # noqa: E402
                                   results_dir, save_figure)

FIGURE_NAME = 'composition_structure_gain'
BASELINE_SEEDS = 10
# cell types whose compositions are not singled out (the paper leaves 'Unidentified' cells out as less interpretable)
NOT_HIGHLIGHTED = ('Unidentified',)
N_HIGHLIGHTED = 2
ROMAN = ('I', 'II', 'III', 'IV', 'V', 'VI')
BAR_COLOR = '#5470A0'
BASELINE_COLOR = '#E8D21D'
INFO_COLUMNS = ['composition', 'motif_ids', 'n_motifs', 'roc_auc', 'gain']


def result_name(config, labels: list, motif_size: int, stringency: float) -> str:
    return f'{FIGURE_NAME}{classes_tag(config, labels)}_{motif_size}node_stringency{stringency:g}'


def compute_gains(dataset_key: str, labels: list, motif_size: int, stringency: float, max_class_features: int,
                  baseline_seeds: int, seed: int, n_jobs: int) -> tuple:
    """(per composition table, baseline AUC per seed); see the module docstring."""
    config = DATASETS[dataset_key]
    discriminator = load_discriminator(config, motif_size, n_jobs)
    motifs = discriminative_motifs(discriminator, labels, stringency, max_class_features, n_jobs)
    print(f'{len(motifs.motif_to_cells_identity_hash)} discriminative motifs, '
          f'{len(motifs.cell_identity_to_motif_hash)} cell type compositions', flush=True)

    def roc_auc(switched_compositions, random_state, jobs: int) -> float:
        motifs_map, compositions_map = motifs.get_composition_feature_maps(switched_compositions)
        feature_conf = hard_discriminative_fc(labels, stringency, max_class_features,
                                              motifs_patient_map=motifs_map,
                                              cell_type_composition_patient_map=compositions_map)
        return discriminator.analyze_motifs(feature_conf=feature_conf, exclude_patients=[], n_jobs=jobs,
                                            random_state=random_state).get_roc_auc_score()

    # The baseline's RandomState is shared by the folds and advances from one to the next only when they run in this
    # process: worker processes each get a copy of it, which gives other forests. So it always runs on one CPU, as the
    # paper's run did. The hybrids' integer seed gives the same forests either way.
    baseline = pd.DataFrame({'seed': range(baseline_seeds),
                             'roc_auc': [roc_auc(None, np.random.RandomState(s), jobs=1)
                                         for s in range(baseline_seeds)]})
    print(f'composition baseline AUC {baseline.roc_auc.mean():.3f} +/- {baseline.roc_auc.std(ddof=0):.3f} '
          f'over {baseline_seeds} seeds', flush=True)

    rows = []
    for composition, motif_ids in motifs.cell_identity_to_motif_hash.items():
        auc = roc_auc([composition], seed, jobs=n_jobs)
        print(f'composition {composition} ({len(motif_ids)} motifs): hybrid AUC {auc:.3f}', flush=True)
        rows.append({'composition': composition, 'motif_ids': ';'.join(map(str, motif_ids)),
                     'n_motifs': len(motif_ids), 'roc_auc': auc, 'gain': auc - baseline.roc_auc.mean()})
    table = pd.DataFrame(rows).set_index('composition', drop=False)

    # the cell type counts of each composition: those of any of its motifs
    data = discriminator.cism.motifs_dataset
    first_motif = {composition: motif_ids[0] for composition, motif_ids in motifs.cell_identity_to_motif_hash.items()}
    rows = data[data.ID.isin(list(first_motif.values()))].drop_duplicates('ID')
    graph_of = dict(zip(rows.ID.astype('int64'), rows.motif))
    graphs = pd.DataFrame({'motif': [graph_of[int(motif_id)] for motif_id in first_motif.values()]},
                          index=list(first_motif))
    cell_types = sorted(cell_type_frequencies(dataset_key, labels).index)
    counts = motif_composition(graphs, config.cells_type, cell_types)
    table = pd.concat([table, counts], axis=1).sort_values('roc_auc', ascending=False, kind='stable')
    return table.reset_index(drop=True), baseline


def load_gains(dataset_key: str, labels: list, motif_size: int, stringency: float, max_class_features: int,
               baseline_seeds: int = BASELINE_SEEDS, seed: int = 0, n_jobs: int = 1, recompute: bool = False,
               plot_only: bool = False) -> tuple:
    """The saved (table, baseline) when they exist and not recompute, else computed and saved."""
    name = result_name(DATASETS[dataset_key], labels, motif_size, stringency)
    table_path = results_dir(dataset_key) / f'{name}.csv'
    baseline_path = results_dir(dataset_key) / f'{name}_baseline.csv'
    if table_path.exists() and baseline_path.exists() and not recompute:
        print(f'gains from {table_path}', flush=True)
        return pd.read_csv(table_path), pd.read_csv(baseline_path)
    if plot_only:
        raise FileNotFoundError(f'{table_path} or {baseline_path} is missing; run without --plot-only first')
    table, baseline = compute_gains(dataset_key, labels, motif_size, stringency, max_class_features, baseline_seeds,
                                    seed, n_jobs)
    table.to_csv(table_path, index=False)
    baseline.to_csv(baseline_path, index=False)
    print(f'saved {table_path}\nsaved {baseline_path}', flush=True)
    return table, baseline


def cell_type_columns(table: pd.DataFrame) -> list:
    return [column for column in table.columns if column not in INFO_COLUMNS]


def highlighted_compositions(table: pd.DataFrame, n: int = N_HIGHLIGHTED) -> list:
    """The n compositions of highest hybrid AUC without a NOT_HIGHLIGHTED cell type, best first (I, II, ...)."""
    excluded = [cell_type for cell_type in NOT_HIGHLIGHTED if cell_type in table.columns]
    ranked = table.sort_values('roc_auc', ascending=False, kind='stable')
    eligible = ranked[(ranked[excluded] == 0).all(axis=1)] if excluded else ranked
    return eligible.composition.head(n).tolist()


def frame_column(ax: plt.Axes, x: int, color, top: bool, label: str = None):
    """A dashed frame round column x of ax: open at the bottom on the top axes (bars), at the top on the bottom
    axes (matrix), so the two halves join across axes stacked without a gap."""
    transform = ax.get_xaxis_transform()
    x0, x1 = x + 0.04, x + 0.96
    ys = [0, 1.0, 1.0, 0] if top else [1, 0, 0, 1]
    ax.plot([x0, x0, x1, x1], ys, color=color, linestyle='--', linewidth=2, transform=transform, clip_on=False,
            zorder=5)
    if label:
        ax.text((x0 + x1) / 2, 1.02, label, color=color, fontsize=15, fontweight='bold', family='serif',
                ha='center', va='bottom', transform=transform)


def plot_structure_gain(table: pd.DataFrame, baseline: pd.DataFrame, highlighted: list = (),
                        axes: tuple = None) -> plt.Figure:
    """Bars of the hybrid AUC per composition over the baseline line (top axes) and the compositions' cell type
    counts (bottom axes), one column per composition in table order; the highlighted compositions framed and
    numbered. axes = (bars, matrix) draws into a figure's axes, which should be stacked with no gap; else a new
    figure."""
    cell_types = cell_type_columns(table)
    n = len(table)
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(0.32 * n + 4.5, 0.27 * len(cell_types) + 3.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 0.27 * len(cell_types) / 2.6], hspace=0))
    ax_bar, ax_matrix = axes
    fig = ax_bar.figure

    ax_bar.bar(np.arange(n) + 0.5, table.roc_auc, width=0.85, color=BAR_COLOR, linewidth=0,
               label='Hybrid representation')
    ax_bar.axhline(baseline.roc_auc.mean(), color=BASELINE_COLOR, linestyle='--', linewidth=2,
                   label=f'Composition baseline (AUC = {baseline.roc_auc.mean():.3f})')
    # above the bars' right end: the bars reach ~0.8 and the I, II labels sit over the left ones
    ax_bar.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=11,
                  handlelength=1.8, labelcolor=ANNOTATION_COLOR)
    ax_bar.set_xlim(0, n)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])  # no 0.0: it would sit on the matrix's first cell type
    ax_bar.set_ylabel('AUC')
    ax_bar.tick_params(axis='x', bottom=False, labelbottom=False)
    ax_bar.grid(axis='y', color=GRID_COLOR, linewidth=0.8)
    ax_bar.set_axisbelow(True)

    max_count = draw_count_matrix(ax_matrix, table[cell_types].T)
    ax_matrix.set_xlim(0, n)
    ax_matrix.set_xlabel('Cell type composition')
    add_count_legend(ax_matrix, max_count)

    positions = {composition: i for i, composition in enumerate(table.composition)}
    for number, composition in enumerate(highlighted):
        color = HIGHLIGHT_COLORS[number % len(HIGHLIGHT_COLORS)]
        frame_column(ax_bar, positions[composition], color, top=True, label=ROMAN[number])
        frame_column(ax_matrix, positions[composition], color, top=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=MOTIF_DATASETS, required=True)
    parser.add_argument('--classes', nargs=2, help="the two classes to compare (default: the dataset's default pair)")
    parser.add_argument('--motif-size', type=int, help="default: the dataset's")
    parser.add_argument('--stringency', type=float, help="default: the dataset's")
    parser.add_argument('--max-class-features', type=int, help="default: the dataset's")
    parser.add_argument('--baseline-seeds', type=int, default=BASELINE_SEEDS,
                        help='Random Forest seeds the baseline AUC is averaged over')
    parser.add_argument('--seed', type=int, default=0, help="the hybrid representations' Random Forest seed")
    parser.add_argument('--highlight', type=int, default=N_HIGHLIGHTED,
                        help=f"how many compositions to frame (the best without {', '.join(NOT_HIGHLIGHTED)} cells)")
    parser.add_argument('--recompute', action='store_true', help='recompute the AUCs instead of reusing the csvs')
    parser.add_argument('--plot-only', action='store_true', help='only redraw from the saved csvs')
    parser.add_argument('--n-jobs', type=int, default=1,
                        help='parallel folds of the hybrid runs (the baseline always runs on one); more is faster but '
                             'takes more memory')
    parser.add_argument('--formats', nargs='+', default=['png', 'pdf'])
    args = parser.parse_args()
    config = DATASETS[args.dataset]
    try:
        labels = class_labels(config, args.classes)
    except ValueError as exc:
        parser.error(str(exc))
    run = optimal_run(config, labels)
    motif_size = args.motif_size or run.motif_size
    stringency = args.stringency if args.stringency is not None else run.stringency
    max_class_features = args.max_class_features or run.max_class_features

    table, baseline = load_gains(args.dataset, labels, motif_size, stringency, max_class_features,
                                 args.baseline_seeds, args.seed, args.n_jobs, args.recompute, args.plot_only)
    highlighted = highlighted_compositions(table, args.highlight)
    gains = table.set_index('composition').gain
    print(f'{(gains > 0).sum()}/{len(gains)} compositions gain over the baseline '
          f'(AUC {baseline.roc_auc.mean():.3f}); highlighted: '
          + ', '.join(f'{ROMAN[i]} = {c} (motifs {table.set_index("composition").motif_ids[c]}, gain {gains[c]:+.3f})'
                      for i, c in enumerate(highlighted)))

    apply_style()
    fig = plot_structure_gain(table, baseline, highlighted)
    for path in save_figure(fig, args.dataset, result_name(config, labels, motif_size, stringency),
                            formats=args.formats):
        print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
