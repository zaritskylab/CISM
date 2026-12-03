"""Motif-induced cell type frequency in each patient class: each cell type's share of the nodes of the class's
discriminative motifs, every motif weighted by its mean frequency. Drawn as cell_type_distribution_across_patients.py
draws the cell types of the whole tissue, so the two figures can be read side by side.

CISM's own pipeline picks the motifs and their weights, exactly as for motif_induced_pairwise_interactions_matrix.py:
TissueStateDiscriminativeMotifs.get_features selects hard-discriminative motifs inside every leave-one-out fold,
GetMotifsResult assigns each to the class most of its patients belong to and gives its mean frequency. Each node of a
motif then adds that weight to its cell type, and each class's frequencies sum to 1. Motifs come from the dataset's
cached FANMOD results, so FANMOD is not rerun. Cell types that occur in none of the run's motifs are left out.

For every dataset with cached FANMOD results, at its motif size and stringency unless told otherwise. Two classes at a
time: the dataset's default pair (NN vs NP for Melanoma), or the two given with --classes. The frequencies are also
saved as <figure name>.csv.

Usage, from the repo root:
    python figures/scripts/motif_induced_cell_type_distribution.py --dataset crc
    python figures/scripts/motif_induced_cell_type_distribution.py --dataset melanoma --classes PN NP
    python figures/scripts/motif_induced_cell_type_distribution.py --dataset crc --orientation horizontal
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cell_type_distribution_across_patients import (LEGEND_LOC, ORIENTATIONS, orientation_tag,
                                                    plot_cell_type_distribution)
from figures.helpers.datasets import DATASETS, MOTIF_DATASETS, class_labels, classes_tag, optimal_run
from figures.helpers.motifs import load_discriminator, motif_induced_cell_type_frequencies
from figures.helpers.style import apply_style, results_dir, save_figure

FIGURE_NAME = 'motif_induced_cell_type_distribution'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=MOTIF_DATASETS, required=True)
    parser.add_argument('--classes', nargs=2, help="the two classes to compare (default: the dataset's default pair)")
    parser.add_argument('--motif-size', type=int, help="default: the dataset's")
    parser.add_argument('--stringency', type=float, help="default: the dataset's")
    parser.add_argument('--max-class-features', type=int, help="default: the dataset's")
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--orientation', choices=ORIENTATIONS, default='vertical',
                        help="bars going up (cell types along x) or right (cell types along y); horizontal figures get "
                             "a '_horizontal' suffix")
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

    discriminator = load_discriminator(config, motif_size, args.n_jobs)
    frequencies, motif_counts = motif_induced_cell_type_frequencies(discriminator, config.cells_type, labels,
                                                                    stringency, max_class_features, args.n_jobs)
    print('discriminative motifs per class:', motif_counts)
    # the cell type most frequent on average over the classes first, as in cell_type_distribution_across_patients.py
    frequencies = frequencies.loc[frequencies.mean(axis=1).sort_values(ascending=False).index]
    name = FIGURE_NAME + classes_tag(config, labels) + f'_{motif_size}node_stringency{stringency:g}'

    table_path = results_dir(args.dataset) / f'{name}.csv'
    frequencies.rename_axis('cell_type').to_csv(table_path)
    print(f'saved {table_path}')

    apply_style()
    fig = plot_cell_type_distribution(args.dataset, labels, frequencies=frequencies, orientation=args.orientation)
    ax = fig.axes[0]
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, [f"{label} (n = {motif_counts[label]} motif{'' if motif_counts[label] == 1 else 's'})"
                        for label in labels],
              loc=LEGEND_LOC[args.orientation], frameon=False, fontsize=12.5)
    for path in save_figure(fig, args.dataset, name + orientation_tag(args.orientation), formats=args.formats):
        print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
