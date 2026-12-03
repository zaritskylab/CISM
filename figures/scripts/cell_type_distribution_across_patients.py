"""Cell type frequency in each patient class: each cell type's share of all graph nodes of the class's patients.

For every dataset whose CISM graphs are in data/ (TNBC, Human Glioma, Melanoma). Two classes at a time: the dataset's
default pair (NN vs NP for Melanoma), or the two given with --classes.

Also reports (printed and saved as <figure name>_spearman.csv, not drawn) the Spearman rank correlation between the two
classes' cell type frequencies, one pair of values per cell type, with its p-value.

Usage, from the repo root:
    python figures/scripts/cell_type_distribution_across_patients.py --dataset glioma
    python figures/scripts/cell_type_distribution_across_patients.py --dataset melanoma --classes NN PN
    python figures/scripts/cell_type_distribution_across_patients.py --dataset melanoma --orientation horizontal
    python figures/scripts/cell_type_distribution_across_patients.py                    # every dataset with graphs
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.pairwise.pairwise_model import PairwiseAnalysis
from figures.helpers.datasets import DATASETS, class_labels, classes_tag, tissue_state_kwargs
from figures.helpers.graphs import read_graphs
from figures.helpers.style import CLASS_COLORS, GRID_COLOR, apply_style, results_dir, save_figure

FIGURE_NAME = 'cell_type_distribution_across_patients'
GRAPH_DATASETS = [key for key, config in DATASETS.items() if config.graphs_dir is not None]

BARS_WIDTH = 0.8  # of one cell type's slot, shared by its class bars
DECIMALS = 2  # of the reported correlation and p-value
ORIENTATIONS = ('vertical', 'horizontal')
# where the bars are shortest: the cell types are in descending frequency, left to right or top to bottom
LEGEND_LOC = {'vertical': 'upper right', 'horizontal': 'lower right'}


def cell_type_frequencies(dataset_key: str, labels: list) -> pd.DataFrame:
    """Cell type x class frequencies, the cell type most frequent on average over the classes first."""
    config = DATASETS[dataset_key]
    full_graph_df = read_graphs(config)
    counts = PairwiseAnalysis(**tissue_state_kwargs(config)).get_cell_type_count_from_classes(
        full_graph_df=full_graph_df, classes=labels, cells_type=config.cells_type, normalize=True)

    frequencies = (counts.pivot(index='Cell Type', columns='patient_class', values='Frequency')
                   .reindex(columns=labels).fillna(0))
    return frequencies.loc[frequencies.mean(axis=1).sort_values(ascending=False).index]


def spearman_between_classes(frequencies: pd.DataFrame) -> dict:
    """Spearman correlation between the two classes' cell type frequencies (one observation per cell type)."""
    first, second = frequencies.columns
    rho, p_value = spearmanr(frequencies[first], frequencies[second])
    return {'class_a': first, 'class_b': second, 'n_cell_types': len(frequencies),
            'spearman_rho': float(rho), 'p_value': float(p_value)}


def plot_cell_type_distribution(dataset_key: str, labels: list, ax: plt.Axes = None,
                                frequencies: pd.DataFrame = None, orientation: str = 'vertical') -> plt.Figure:
    """Draws into ax when given (a multi-panel figure), else into a new figure; frequencies skips re-reading graphs.

    orientation 'vertical': cell types along x, bars going up; 'horizontal': cell types along y (the first one on top),
    bars going right. Either way the cell types keep frequencies' order and the legend sits where the bars are shortest.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f'orientation must be one of {ORIENTATIONS}, got {orientation!r}')
    horizontal = orientation == 'horizontal'
    if frequencies is None:
        frequencies = cell_type_frequencies(dataset_key, labels)
    positions = np.arange(len(frequencies))
    width = BARS_WIDTH / len(frequencies.columns)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(frequencies) + 1.5) if horizontal else (11, 5))
    else:
        fig = ax.figure
    for i, patient_class in enumerate(frequencies.columns):
        offset = (i - (len(frequencies.columns) - 1) / 2) * width
        draw_bars = ax.barh if horizontal else ax.bar
        draw_bars(positions + offset, frequencies[patient_class], width, color=CLASS_COLORS[patient_class],
                  linewidth=0, label=patient_class)
    if horizontal:
        ax.set_yticks(positions, frequencies.index, fontsize=10)
        ax.set_ylim(len(positions) - 0.3, -0.7)  # the first cell type on top
        ax.set_ylabel('Cell type')
        ax.set_xlabel('Frequency')
    else:
        ax.set_xticks(positions, frequencies.index, rotation=90, fontsize=10)
        ax.set_xlim(-0.7, len(positions) - 0.3)
        ax.set_xlabel('Cell type')
        ax.set_ylabel('Frequency')
    ax.legend(loc=LEGEND_LOC[orientation], frameon=False, fontsize=12.5)
    ax.grid(axis='x' if horizontal else 'y', color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)

    return fig


def orientation_tag(orientation: str) -> str:
    """'_horizontal' for horizontal bars, so they don't overwrite the vertical figure; '' for vertical."""
    return '' if orientation == 'vertical' else f'_{orientation}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', nargs='+', choices=GRAPH_DATASETS, default=GRAPH_DATASETS)
    parser.add_argument('--classes', nargs=2, help="the two classes to compare (default: the dataset's default pair)")
    parser.add_argument('--orientation', choices=ORIENTATIONS, default='vertical',
                        help="bars going up (cell types along x) or right (cell types along y); horizontal figures get "
                             "a '_horizontal' suffix")
    parser.add_argument('--formats', nargs='+', default=['png', 'pdf'])
    args = parser.parse_args()
    if args.classes and len(args.dataset) > 1:
        parser.error('--classes needs a single --dataset')
    try:
        dataset_labels = {key: class_labels(DATASETS[key], args.classes) for key in args.dataset}
    except ValueError as exc:
        parser.error(str(exc))

    apply_style()
    for dataset_key, labels in dataset_labels.items():
        config = DATASETS[dataset_key]
        name = FIGURE_NAME + classes_tag(config, labels)
        frequencies = cell_type_frequencies(dataset_key, labels)

        spearman = spearman_between_classes(frequencies)
        print(f"{dataset_key}: Spearman correlation of cell type frequencies, {spearman['class_a']} vs "
              f"{spearman['class_b']} ({spearman['n_cell_types']} cell types): "
              f"rho = {spearman['spearman_rho']:.{DECIMALS}f}, p = {spearman['p_value']:.{DECIMALS}g}")
        spearman_path = results_dir(dataset_key) / f'{name}_spearman.csv'
        # rho to DECIMALS places; p to DECIMALS significant digits, so a small p does not round to 0
        pd.DataFrame([{**spearman, 'spearman_rho': f"{spearman['spearman_rho']:.{DECIMALS}f}",
                       'p_value': f"{spearman['p_value']:.{DECIMALS}g}"}]).to_csv(spearman_path, index=False)
        print(f'saved {spearman_path}')

        fig = plot_cell_type_distribution(dataset_key, labels, frequencies=frequencies, orientation=args.orientation)
        for path in save_figure(fig, dataset_key, name + orientation_tag(args.orientation), formats=args.formats):
            print(f'saved {path}')
        plt.close(fig)


if __name__ == '__main__':
    main()
