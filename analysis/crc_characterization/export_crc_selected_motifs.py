#!/usr/bin/env python3
"""Export the CRC 4-node motif selection and patient labels that the CRC characterization panels read.

The selection is CISM's hard-discriminative rule at stringency 0.55, repeated in every leave-one-patient-out fold
and pooled over folds (119 motifs: 44 CLR, 75 DII). It is the same set figures/scripts selects for CRC. Each motif is
assigned to the class with more patients carrying it (ties to CLR) and weighted by its mean per-patient frequency.

Writes, at the paths create_crc_clr_motif_panels.py and plot_crc_motif_induced_cell_type_distribution.py read:
    analysis/outputs/crc_pairwise/selected_motifs.csv           ID, patient_class, mean_patient_frequency
    analysis/outputs/crc_pairwise/selected_motifs_by_fold.csv   held_out_patient, ID
    analysis/outputs/crc_stringency/crc_patient_labels.csv      Patient, patient_class

The code is moved unchanged from the deleted plot_crc_pairwise_heatmaps.py (selection, assignment and weights) and
plot_crc_motifs_vs_stringency.py (labels), 2026-12-01.
"""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis._legacy_artifact import LegacyReader
from analysis._paths import ANALYSIS_DIR, CRC_PATIENT_CLASS, require_path, serialized_artifact


def select_fold_union(data, threshold=0.55):
    significant = data[data.p_value < 0.05].copy()
    selected, folds = set(), []
    for patient in data.Patient_uId.unique():
        train = significant[significant.Patient_uId != patient].copy()
        denominator = train.groupby('patient_class', observed=True).Patient_uId.nunique()
        nclasses = train.groupby('ID', observed=True).patient_class.nunique()
        train = train[train.ID.isin(nclasses[nclasses == 1].index) & (train.nunique_colors >= 1)].copy()
        train['patient_count'] = train.groupby('ID', observed=True).Patient_uId.transform('nunique')
        train['prevalence'] = train.patient_count / train.patient_class.astype(str).map(denominator)
        # Preserve notebook behavior: cap ranked rows before taking unique IDs.
        chosen = train[train.prevalence > threshold].sort_values('Freq', ascending=False)
        ids = chosen.groupby('patient_class', observed=True).head(30).ID.unique()
        selected.update(ids)
        folds.extend({'held_out_patient': patient, 'ID': int(i)} for i in ids)
    return selected, pd.DataFrame(folds)


def crc_labels(label_path: Path) -> pd.Series:
    """Patient number -> CLR/DII, from the Group column (1 = CLR, 2 = DII)."""
    raw_labels = pd.read_csv(label_path)[["Patient", "Group"]].dropna()
    raw_labels = raw_labels.astype({"Patient": int, "Group": int})
    if raw_labels.Patient.duplicated().any() or not raw_labels.Group.isin([1, 2]).all():
        raise ValueError("Expected unique patient labels with groups 1=CLR, 2=DII")
    return raw_labels.set_index("Patient").Group.map({1: "CLR", 2: "DII"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, default=serialized_artifact("CRC", 4))
    parser.add_argument("--labels", type=Path, default=CRC_PATIENT_CLASS)
    parser.add_argument("--stringency", type=float, default=0.55)
    parser.add_argument("--selection-dir", type=Path, default=ANALYSIS_DIR / "outputs/crc_pairwise")
    parser.add_argument("--labels-dir", type=Path, default=ANALYSIS_DIR / "outputs/crc_stringency")
    args = parser.parse_args()

    labels = crc_labels(args.labels)
    with require_path(args.artifact, "CRC 4-node CISM artifact").open("rb") as handle:
        artifact = LegacyReader(handle).load()
    if artifact.motif_size != 4:
        raise ValueError(f"Expected a 4-node artifact, got {artifact.motif_size}")
    data = artifact.motifs_dataset.copy()
    data['patient_class'] = pd.Categorical(data.Patient.astype(int).map(labels))
    if data.patient_class.isna().any():
        raise ValueError("Some motif patients have no CRC label")

    ids, folds = select_fold_union(data, args.stringency)
    selected = data[data.ID.isin(ids)].copy()
    # Match GetMotifsResult: assign by majority of unique patient presence,
    # including nonsignificant occurrences. Resolve a tie in favor of CLR.
    presence = selected.groupby(['ID', 'patient_class'], observed=True).Patient_uId.nunique().unstack(fill_value=0)
    assignment = pd.Series(np.where(presence.CLR >= presence.DII, 'CLR', 'DII'), index=presence.index)
    selected['Total'] = selected.Count / selected.Freq
    patient_weight = selected.groupby(['Patient', 'ID'])[['Count', 'Total']].sum()
    weights = (patient_weight.Count / patient_weight.Total).groupby('ID').mean()

    args.selection_dir.mkdir(parents=True, exist_ok=True)
    args.labels_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'patient_class': assignment, 'mean_patient_frequency': weights}).to_csv(
        args.selection_dir / 'selected_motifs.csv')
    folds.to_csv(args.selection_dir / 'selected_motifs_by_fold.csv', index=False)
    labels.rename("patient_class").to_csv(args.labels_dir / "crc_patient_labels.csv")
    counts = assignment.value_counts().to_dict()
    print(f"{len(ids)} motifs at stringency {args.stringency} ({counts}); written to {args.selection_dir} "
          f"and {args.labels_dir}")


if __name__ == "__main__":
    main()
