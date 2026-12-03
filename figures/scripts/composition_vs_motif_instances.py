"""Instances per patient of the compositions composition_structure_gain.py highlights (I, II, ...) and of their
discriminative motifs (Figure 4D): does the cell type composition alone separate the classes, or only the motif?

For each patient of the two classes: the total FANMOD count, over the patient's FOVs, of every motif with that cell
type composition (top axes), and of the composition's discriminative motifs only (bottom axes); a patient without one
counts 0. A two-sided Mann-Whitney U test compares the two classes' counts of each, and its p-value is in the legend.

Needs composition_structure_gain.py's table (which compositions are I, II, ...; the same --highlight). Reads the
dataset's cached FANMOD motifs; the counts and tests are saved as <results>/composition_vs_motif_instances_<...>.csv
and <...>_mannwhitney.csv and reused while the highlighted compositions stay the same (--recompute redoes them).

Usage, from the repo root:
    python figures/scripts/composition_vs_motif_instances.py --dataset melanoma_old_amos_with_p31
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from composition_structure_gain import (N_HIGHLIGHTED, ROMAN, highlighted_compositions, load_gains,  # noqa: E402
                                        result_name)
from figures.helpers.datasets import DATASETS, MOTIF_DATASETS, class_labels, optimal_run  # noqa: E402
from figures.helpers.motifs import load_discriminator  # noqa: E402
from figures.helpers.style import CLASS_COLORS, HIGHLIGHT_COLORS, apply_style, results_dir, save_figure  # noqa: E402

FIGURE_NAME = 'composition_vs_motif_instances'
KINDS = {'composition': 'Cell type composition', 'motif': 'Motif'}


def patient_number(patient_uid: str, prefix: str) -> str:
    return patient_uid[len(prefix):] if patient_uid.startswith(prefix) else patient_uid


def count_instances(dataset_key: str, labels: list, motif_size: int, n_jobs: int, highlighted: pd.DataFrame,
                    ) -> pd.DataFrame:
    """Per patient of the classes (patients of labels[0] first, by number): its class, and per highlighted
    composition (rows of composition_structure_gain.py's table) the instances of the composition and of its motifs."""
    config = DATASETS[dataset_key]
    discriminator = load_discriminator(config, motif_size, n_jobs)
    patients = discriminator.get_patients_class(labels).patient_class.astype(str)
    patients = patients[~patients.index.duplicated()]
    data = discriminator.cism.motifs_dataset
    data = data[data.Patient_uId.isin(patients.index)]
    compositions = data.colors_vec_hash.astype('int64')
    ids = data.ID.astype('int64')

    counts = pd.DataFrame({'patient_class': patients})
    counts['patient'] = [patient_number(uid, config.patient_uid_prefix) for uid in counts.index]
    for number, row in enumerate(highlighted.itertuples()):
        motif_ids = [int(motif_id) for motif_id in str(row.motif_ids).split(';')]
        per_patient = lambda rows: data[rows].groupby('Patient_uId', observed=True).Count.sum()
        counts[f'composition_{ROMAN[number]}'] = per_patient(compositions == int(row.composition)).reindex(
            counts.index, fill_value=0)
        counts[f'motif_{ROMAN[number]}'] = per_patient(ids.isin(motif_ids)).reindex(counts.index, fill_value=0)

    order = counts.patient.map(lambda p: (0, int(p)) if str(p).isdigit() else (1, p))
    counts = counts.assign(_class=counts.patient_class.map(labels.index), _order=order)
    counts = counts.sort_values(['_class', '_order']).drop(columns=['_class', '_order'])
    return counts.rename_axis('patient_uid')


def mann_whitney(counts: pd.DataFrame, labels: list, highlighted: pd.DataFrame) -> pd.DataFrame:
    """Per highlighted composition and kind (composition / motif): the two classes' counts compared."""
    rows = []
    for number, row in enumerate(highlighted.itertuples()):
        for kind in KINDS:
            column = f'{kind}_{ROMAN[number]}'
            groups = [counts.loc[counts.patient_class == label, column] for label in labels]
            statistic, p_value = mannwhitneyu(*groups, alternative='two-sided')
            rows.append({'highlight': ROMAN[number], 'kind': kind, 'composition': row.composition,
                         'motif_ids': row.motif_ids, 'u_statistic': statistic, 'p_value': p_value,
                         **{f'median_{label}': group.median() for label, group in zip(labels, groups)}})
    return pd.DataFrame(rows)


def plot_instances(counts: pd.DataFrame, tests: pd.DataFrame, labels: list, axes: tuple = None) -> plt.Figure:
    """Grouped bars per patient (one per highlighted composition), compositions on the top axes and motifs on the
    bottom one, symlog counts, the classes split by a dashed line and named above. axes = (top, bottom) draws into a
    figure's axes; else a new figure."""
    numbers = list(tests.highlight.unique())
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(max(8.0, 0.3 * len(counts) + 2), 6.2),
                                 gridspec_kw=dict(hspace=0.55))
    fig = axes[0].figure
    x = np.arange(len(counts))
    width = 0.85 / len(numbers)
    boundary = int((counts.patient_class == labels[0]).sum())

    for ax, (kind, title) in zip(axes, KINDS.items()):
        for i, number in enumerate(numbers):
            p_value = tests.set_index(['highlight', 'kind']).p_value[(number, kind)]
            ax.bar(x + (i - (len(numbers) - 1) / 2) * width, counts[f'{kind}_{number}'], width=width,
                   color=HIGHLIGHT_COLORS[i % len(HIGHLIGHT_COLORS)], linewidth=0, label=f'{number}: p = {p_value:.2g}')
        ax.set_yscale('symlog', linthresh=1)
        ax.set_ylim(0, None)
        ax.set_xlim(-0.6, len(counts) - 0.4)
        ax.set_xticks(x, counts.patient, rotation=90, fontsize=8)
        ax.tick_params(axis='x', length=0)
        ax.axvline(boundary - 0.5, color='black', linestyle='--', linewidth=1.5)
        ax.set_ylabel('Count')
        ax.set_title(title, loc='left', fontsize=13, fontweight='bold')
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10, title='Mann-Whitney',
                  title_fontsize=10)
    axes[-1].set_xlabel('Patient')

    # the classes named over the top axes, centred on their patients
    transform = axes[0].get_xaxis_transform()
    for label, (start, stop) in zip(labels, [(0, boundary), (boundary, len(counts))]):
        axes[0].text((start + stop - 1) / 2, 1.13, f'{label} (n = {stop - start})', ha='center', va='bottom',
                     fontsize=13, color=CLASS_COLORS.get(label, 'black'), transform=transform)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=MOTIF_DATASETS, required=True)
    parser.add_argument('--classes', nargs=2, help="the two classes to compare (default: the dataset's default pair)")
    parser.add_argument('--motif-size', type=int, help="default: the dataset's")
    parser.add_argument('--stringency', type=float, help="default: the dataset's")
    parser.add_argument('--max-class-features', type=int, help="default: the dataset's")
    parser.add_argument('--highlight', type=int, default=N_HIGHLIGHTED,
                        help="how many compositions, as composition_structure_gain.py's --highlight")
    parser.add_argument('--recompute', action='store_true', help='recount instead of reusing the csvs')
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

    table, _ = load_gains(args.dataset, labels, motif_size, stringency, max_class_features, plot_only=True)
    order = highlighted_compositions(table, args.highlight)
    highlighted = table.set_index('composition', drop=False).loc[order]

    name = result_name(config, labels, motif_size, stringency).replace('composition_structure_gain', FIGURE_NAME, 1)
    counts_path = results_dir(args.dataset) / f'{name}.csv'
    tests_path = results_dir(args.dataset) / f'{name}_mannwhitney.csv'
    if counts_path.exists() and tests_path.exists() and not args.recompute and \
            pd.read_csv(tests_path).drop_duplicates('highlight').composition.tolist() == order:
        print(f'counts from {counts_path}', flush=True)
        counts = pd.read_csv(counts_path, index_col='patient_uid', dtype={'patient': str})
    else:
        counts = count_instances(args.dataset, labels, motif_size, args.n_jobs, highlighted)
        counts.to_csv(counts_path)
        print(f'saved {counts_path}', flush=True)
    tests = mann_whitney(counts, labels, highlighted)
    tests.to_csv(tests_path, index=False)
    print(f'saved {tests_path}')
    print(tests[['highlight', 'kind', 'composition', 'motif_ids', 'u_statistic', 'p_value']].to_string(index=False))

    apply_style()
    fig = plot_instances(counts, tests, labels)
    for path in save_figure(fig, args.dataset, name, formats=args.formats):
        print(f'saved {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
