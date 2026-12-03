"""Cell type composition of every discriminative motif of a CISM run: one column per motif, one row per cell type,
each cell the number of the motif's nodes of that cell type. Columns are grouped by the patient class the motif
discriminates (the first class on the left): the melanoma Figure 3A heatmap, transposed so the panel is wider than
tall. plot_motif_composition draws into a given axes and fills it, so a multi-panel figure can place it like
main_figure.py places its panels (load_composition gives it its data).

The motifs are discriminative_motifs.py's: get_features selects the hard-discriminative motifs inside every
leave-one-out fold, the union over the folds is the run's discriminative motifs, and GetMotifsResult assigns each to
the class most of its patients belong to. Their table (<results>/discriminative_motifs_<...>.csv) is reused when it
exists, else computed and saved by discriminative_motifs.py's motif_table (--recompute redoes it). Within a class the
columns keep that table's order: most prevalent in the class first.

The rows are the cell types found in the two classes' graphs (cell_type_distribution_across_patients.py's
frequencies), alphabetically from the top, so cell types in no discriminative motif stay as empty rows. The counts are
also saved as <figure name>.csv (one row per motif).

Figure 3A of the paper is the melanoma NN vs NP run on the old FANMOD outputs, 4-node motifs at stringency 0.46
(8 NN and 11 NP motifs).

Usage, from the repo root:
    python figures/scripts/discriminative_motifs_composition.py --dataset melanoma_old_amos_with_p31
    python figures/scripts/discriminative_motifs_composition.py --dataset melanoma_old_amos_with_p83 --classes PN NP
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cell_type_distribution_across_patients import cell_type_frequencies  # noqa: E402
from cism.helpers import string_base64_pickle  # noqa: E402
from discriminative_motifs import motif_table, table_name  # noqa: E402
from figures.helpers.datasets import DATASETS, MOTIF_DATASETS, class_labels, optimal_run  # noqa: E402
from figures.helpers.style import ANNOTATION_COLOR, CLASS_COLORS, apply_style, results_dir, save_figure  # noqa: E402

FIGURE_NAME = 'discriminative_motifs_composition'
# colour of a cell holding 1, 2, ... nodes of a cell type (motifs have at most 5 nodes); Figure 3A's are 1 and 2
COUNT_COLORS = ('#A8844A', '#000000', '#7B2FBE', '#1F6FC5', '#1BAF7A')
ABSENT_COLOR = 'white'
CELL_SIZE = 0.3  # inches per heatmap cell


def motif_composition(table: pd.DataFrame, cells_type: dict, cell_types: list) -> pd.DataFrame:
    """Motif (FANMOD ID) x cell type: the number of the motif's nodes of each cell type, in the table's row order."""
    counts = {motif_id: Counter(cells_type[int(cell_type)]
                                for _, cell_type in string_base64_pickle(motif).nodes(data='type'))
              for motif_id, motif in table.motif.items()}
    composition = pd.DataFrame.from_dict(counts, orient='index').reindex(index=table.index, columns=cell_types)
    return composition.fillna(0).astype(int)


def load_composition(dataset_key: str, labels: list, motif_size: int, stringency: float, max_class_features: int,
                     n_jobs: int = 1, recompute: bool = False) -> tuple:
    """The run's composition (motif x cell type counts) and motif ID -> class, as plot_motif_composition takes them."""
    config = DATASETS[dataset_key]
    table = motif_table(dataset_key, labels, motif_size, stringency, max_class_features, n_jobs, recompute)
    cell_types = sorted(cell_type_frequencies(dataset_key, labels).index)
    return motif_composition(table, config.cells_type, cell_types), table.patient_class


def plot_motif_composition(composition: pd.DataFrame, motif_class: pd.Series, labels: list,
                           ax: plt.Axes = None) -> plt.Figure:
    """composition transposed: cell types as rows, motifs as columns grouped by motif_class (motif ID -> class),
    labels[0]'s motifs on the left, a dashed line between the classes and a bracket above each with the class name and
    motif count; the count legend to the right. Draws into ax when given, filling it; else a new figure of square
    cells."""
    columns = [motif_id for label in labels for motif_id in composition.index[motif_class == label]]
    matrix = composition.loc[columns].T
    if ax is None:
        fig, ax = plt.subplots(figsize=(matrix.shape[1] * CELL_SIZE + 4, matrix.shape[0] * CELL_SIZE + 1.3))
    else:
        fig = ax.figure

    max_count = draw_count_matrix(ax, matrix)
    ax.set_xlabel('Discriminative motifs')

    left = 0
    for i, label in enumerate(labels):
        n_motifs = int((motif_class.loc[columns] == label).sum())
        if i > 0:
            ax.axvline(left, color='black', linestyle='--', linewidth=1)
        if n_motifs:
            color = CLASS_COLORS.get(label, 'black')
            # in axes fraction above the heatmap, so the bracket keeps its height whatever the axes' shape
            transform = ax.get_xaxis_transform()
            x0, x1 = left + 0.1, left + n_motifs - 0.1
            ax.plot([x0, x0, x1, x1], [1.01, 1.04, 1.04, 1.01], color=color, linewidth=1.5, clip_on=False,
                    transform=transform)
            ax.text((x0 + x1) / 2, 1.06, f'{label} (n = {n_motifs})', ha='center', va='bottom', fontsize=12,
                    color=color, transform=transform)
        left += n_motifs

    add_count_legend(ax, max_count)
    return fig


def draw_count_matrix(ax: plt.Axes, matrix: pd.DataFrame) -> int:
    """matrix (cell types x columns of node counts) filling ax: white where a cell type is absent, COUNT_COLORS by
    count elsewhere; the cell types as y tick labels, no x ticks. Returns the largest count, for add_count_legend."""
    max_count = max(int(matrix.to_numpy().max()), 1)
    cmap = ListedColormap([ABSENT_COLOR, *COUNT_COLORS[:max_count]])
    norm = BoundaryNorm(np.arange(-0.5, max_count + 1), cmap.N)
    ax.pcolormesh(matrix.to_numpy(), cmap=cmap, norm=norm)
    ax.set_xlim(0, matrix.shape[1])
    ax.set_ylim(matrix.shape[0], 0)
    ax.set_yticks(np.arange(matrix.shape[0]) + 0.5, matrix.index)
    ax.set_xticks([])
    ax.tick_params(axis='y', length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    return max_count


def add_count_legend(ax: plt.Axes, max_count: int, **kwargs):
    """The 'Cell type count' legend of draw_count_matrix's colours, right of ax unless kwargs place it."""
    options = dict(title='Cell type\ncount', loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False,
                   handlelength=1.2, fontsize=11, title_fontsize=11, alignment='left')
    ax.legend(handles=[Patch(facecolor=color, edgecolor=ANNOTATION_COLOR, linewidth=0.5, label=str(count))
                       for count, color in enumerate(COUNT_COLORS[:max_count], start=1)],
              **{**options, **kwargs})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=MOTIF_DATASETS, required=True)
    parser.add_argument('--classes', nargs=2, help="the two classes to compare (default: the dataset's default pair)")
    parser.add_argument('--motif-size', type=int, help="default: the dataset's")
    parser.add_argument('--stringency', type=float, help="default: the dataset's")
    parser.add_argument('--max-class-features', type=int, help="default: the dataset's")
    parser.add_argument('--recompute', action='store_true', help='reselect the motifs instead of reusing the csv')
    parser.add_argument('--n-jobs', type=int, default=1, help='more is faster but takes more memory')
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

    composition, motif_class = load_composition(args.dataset, labels, motif_size, stringency, max_class_features,
                                                args.n_jobs, args.recompute)
    print('discriminative motifs per class:', motif_class.value_counts().reindex(labels, fill_value=0).to_dict())
    name = table_name(config, labels, motif_size, stringency).replace('discriminative_motifs', FIGURE_NAME, 1)

    table_path = results_dir(args.dataset) / f'{name}.csv'
    composition.assign(patient_class=motif_class).to_csv(table_path)
    print(f'saved {table_path}')

    apply_style()
    fig = plot_motif_composition(composition, motif_class, labels)
    for path in save_figure(fig, args.dataset, name, formats=args.formats):
        print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
