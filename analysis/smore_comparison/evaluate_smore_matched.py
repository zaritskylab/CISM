#!/usr/bin/env python3
"""Evaluate the complete, matched 38-patient SMORE discovery run."""

from __future__ import annotations

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from analysis.smore_comparison.settings import (
    CATALOG_COLUMNS, DEFAULT_OUTPUT, MODES, RunSettings, check_outputs,
    load_settings, read_fov_outputs, validate_manifest,
)
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50)
LABELS = ("NN", "NP")


def canonical_consensus(value: str) -> str:
    parts = tuple(value.split("-"))
    if len(parts) != 4 or any(not part for part in parts):
        raise ValueError(f"Expected a four-cell consensus, got {value!r}")
    reverse = parts[::-1]
    return "-".join(min(parts, reverse))


def load_catalog(manifest: pd.DataFrame, run_dir: Path, settings: RunSettings,
                 backend: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalogs, denominators = [], []
    for row in manifest.itertuples(index=False):
        graph_cells = int(row.graph_vertices) if "graph_vertices" in manifest else None
        catalog, meta = read_fov_outputs(run_dir, row.fov, settings, backend, graph_cells)
        denominators.append({"patient": row.patient, "fov": row.fov,
                             "sampled_radial_paths": int(meta.sampled_radial_paths)})
        if not catalog.empty:
            catalog["patient"] = row.patient
            catalog["class"] = manifest.loc[manifest.fov == row.fov, "class"].iloc[0]
            catalogs.append(catalog)
    if catalogs:
        combined = pd.concat(catalogs, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=[*CATALOG_COLUMNS, "patient", "class"])
    return combined, pd.DataFrame(denominators)


def patient_features(catalog: pd.DataFrame, denominators: pd.DataFrame) -> pd.DataFrame:
    significant = catalog[catalog.p_value < 0.05].copy()
    if significant.empty:
        return pd.DataFrame(columns=["patient", "feature", "observed_count", "frequency"])
    significant["feature"] = significant.consensus_cell_types.map(canonical_consensus)
    counts = (significant.groupby(["patient", "feature"], observed=True)
              .observed_znic_count.sum().rename("observed_count"))
    patient_paths = denominators.groupby("patient").sampled_radial_paths.sum()
    features = counts.reset_index()
    features["frequency"] = features.observed_count.to_numpy() / features.patient.map(patient_paths).to_numpy()
    return features


def select_train_features(
    train: pd.DataFrame, labels: pd.Series, threshold: float, max_per_class: int
) -> list[str]:
    present = train[train.frequency > 0].merge(
        labels.rename("class"), left_on="patient", right_index=True, how="inner")
    if present.empty:
        return []
    summary = (present.groupby(["feature", "class"], observed=True)
               .agg(n_patients=("patient", "nunique"), mean_frequency=("frequency", "mean"))
               .reset_index())
    exclusive = summary.groupby("feature")["class"].nunique()
    summary = summary[summary.feature.isin(exclusive[exclusive == 1].index)].copy()
    class_sizes = labels.value_counts()
    summary["prevalence"] = summary.n_patients / summary["class"].map(class_sizes)
    # strictly above the stringency, matching CISM's selection rule (patient_percentage > shared_percentage)
    summary = summary[summary.prevalence > threshold]
    summary = summary.sort_values(
        ["class", "prevalence", "n_patients", "mean_frequency", "feature"],
        ascending=[True, False, False, False, True],
    )
    selected = []
    for label in LABELS:
        selected.extend(summary.loc[summary["class"] == label, "feature"].head(max_per_class))
    return selected


def evaluate(
    features: pd.DataFrame, patients: pd.DataFrame, thresholds: tuple[float, ...],
    max_per_class: int, max_failed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = patients.set_index("patient")["class"]
    if max_per_class < 1 or max_failed < 0:
        raise ValueError("Feature cap must be positive and failed-fold allowance nonnegative")
    if not thresholds or any(not np.isfinite(t) for t in thresholds):
        raise ValueError("Provide finite thresholds")
    if features.empty:
        pivot = pd.DataFrame(index=labels.index)
    else:
        pivot = features.pivot_table(index="patient", columns="feature", values="frequency", fill_value=0)
        pivot = pivot.reindex(index=labels.index, fill_value=0)
    fold_rows = []
    summary_rows = []
    for threshold in thresholds:
        current = []
        for patient, true_label in labels.items():
            train_labels = labels.drop(patient)
            train_features = features[features.patient.isin(train_labels.index)]
            selected = select_train_features(train_features, train_labels, threshold, max_per_class)
            failed = not selected
            no_test_motifs = bool(selected) and not pivot.loc[patient, selected].gt(0).any()
            probability = np.nan
            if not failed:
                model = RandomForestClassifier(random_state=0, n_jobs=1)
                model.fit(pivot.loc[train_labels.index, selected].to_numpy(), train_labels.to_numpy())
                probability = float(model.predict_proba(pivot.loc[[patient], selected].to_numpy())[0,
                                  list(model.classes_).index("NN")])
            current.append({"stringency": threshold, "patient": patient, "true_class": true_label,
                            "failed": failed, "no_test_motifs": no_test_motifs,
                            "selected_features": len(selected),
                            "probability_NN": probability})
        failed_count = sum(row["failed"] for row in current)
        for row in current:
            row["probability_NN_equal"] = 0.5 if row["failed"] else row["probability_NN"]
            row["probability_NN_absent_neutral"] = (
                0.5 if row["failed"] or row["no_test_motifs"] else row["probability_NN"]
            )
            # Deliberately pessimistic scoring policy, not a deployable classifier.
            row["probability_NN_false"] = (0.0 if row["true_class"] == "NN" else 1.0) if row["failed"] else row["probability_NN"]
        folds = pd.DataFrame(current)
        y = (folds.true_class == "NN").astype(int)
        summary_rows.append({
            "stringency": threshold,
            "auc_equal": roc_auc_score(y, folds.probability_NN_equal),
            "auc_absent_neutral": roc_auc_score(y, folds.probability_NN_absent_neutral),
            "auc_forced_false": roc_auc_score(y, folds.probability_NN_false),
            "auc_reportable": failed_count <= max_failed,
            "failed_folds": failed_count,
            "no_test_motifs": int(folds.no_test_motifs.sum()),
            "no_motifs_to_classify": int((folds.failed | folds.no_test_motifs).sum()),
            "valid_folds": len(folds) - failed_count,
            "mean_selected_features": folds.selected_features.mean(),
            "max_features_per_class": max_per_class,
            "feature_identity": "reverse-canonicalized significant SMORE 4-cell PWM consensus",
        })
        fold_rows.extend(current)
        if failed_count > max_failed:
            break
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", action="store_true", help="Report extraction coverage without fitting")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS,
                        help="Ascending stringencies; use --thresholds 0.35 for the sensitivity check")
    parser.add_argument("--max-features-per-class", type=int, default=30)
    parser.add_argument("--max-failed-folds", type=int, default=5)
    args = parser.parse_args()
    try:
        settings = load_settings(args.mode)
        manifest = pd.read_csv(args.output_dir / "cohort_fovs.csv")
        patients = validate_manifest(manifest)
        run_dir = args.output_dir / "runs" / settings.tag(args.backend)
        status = check_outputs(manifest, run_dir)
        complete = status.mat & status.catalog & status.metadata
        print(f"{settings.mode}/{args.backend}: complete FOVs {complete.sum()}/76")
        if args.status:
            print(status.loc[~complete].to_string(index=False))
            return
        if not complete.all():
            raise ValueError("SMORE extraction incomplete; AUC withheld. Use --status for coverage")
        thresholds = tuple(args.thresholds)
        if any(not np.isfinite(t) or not 0 <= t <= 1 for t in thresholds):
            raise ValueError("Stringencies must be finite and between 0 and 1")
        if list(thresholds) != sorted(set(thresholds)):
            raise ValueError("Stringencies must be strictly increasing")
        catalog, denominators = load_catalog(manifest, run_dir, settings, args.backend)
        features = patient_features(catalog, denominators)
        summary, folds = evaluate(features, patients, thresholds,
                                  args.max_features_per_class, args.max_failed_folds)
        # Keep a single-threshold sensitivity separate from the main sweep.
        stem = "smore_matched" if thresholds == THRESHOLDS else "smore_sensitivity_" + "_".join(f"{t:g}" for t in thresholds)
        summary.to_csv(run_dir / f"{stem}_auc.csv", index=False)
        folds.to_csv(run_dir / f"{stem}_fold_predictions.csv", index=False)
        features.to_csv(run_dir / f"{stem}_patient_features.csv", index=False)
        print(summary.to_string(index=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
