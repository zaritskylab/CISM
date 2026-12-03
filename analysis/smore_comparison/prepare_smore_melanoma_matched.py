#!/usr/bin/env python3
"""Prepare SMORE cell input from the exact CISM NN/NP graph-vertex cohort."""

from __future__ import annotations

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from analysis._paths import (
    MELANOMA_GRAPHS, MELANOMA_MAPPED_CELLS, MELANOMA_PATIENT_CLASS, REPO_ROOT as _REPO_ROOT,
)
from analysis.smore_comparison.settings import DEFAULT_OUTPUT


import argparse
import json
import re
from pathlib import Path

import numpy as np

import pandas as pd


ROOT = _REPO_ROOT
OUTPUT = DEFAULT_OUTPUT
TYPES = [
    "b cell", "cd4 apc", "cd4 t cell", "treg", "cd8 t cell", "DC", "gc",
    "hevs", "mac", "memory%cd4 t cell", "nk cell", "neutrophil", "stroma",
    "tumor", "unidentified", "blood vessels",
]


def graph_vertices(path: Path) -> dict[int, int]:
    vertices: dict[int, int] = {}
    with path.open() as handle:
        for line in handle:
            u, v, a, b = (int(x) for x in line.split())
            for node, code in ((u, a), (v, b)):
                if node in vertices and vertices[node] != code:
                    raise ValueError(f"Conflicting cell types for {path.name} node {node}")
                if node < 0 or not 0 <= code < len(TYPES):
                    raise ValueError(f"Invalid graph node/type in {path.name}")
                vertices[node] = code
    return vertices


def load_labels(path: Path) -> pd.DataFrame:
    """Read the headerless clinical table without losing the first patient."""
    labels = pd.read_csv(path, header=None, names=["patient", "class"])
    labels = labels[labels["class"].isin(["NN", "NP"])].copy()
    if labels.patient.isna().any() or labels.patient.duplicated().any():
        raise ValueError("Patient labels must be nonmissing and unique")
    labels["patient_number"] = labels.patient.str.removeprefix("Melanoma").astype(int)
    if labels.patient_number.duplicated().any():
        raise ValueError("Duplicate patient numbers in clinical labels")
    if labels["class"].value_counts().to_dict() != {"NN": 20, "NP": 18}:
        raise ValueError("Expected 20 NN and 18 NP patient labels")
    return labels


def prepare(raw_cells: Path, graph_root: Path, labels_path: Path,
            output: Path, expected_cells: int = 863448) -> pd.DataFrame:
    """Prepare portable per-FOV inputs, checking graph/raw row alignment."""
    from analysis.smore_comparison.settings import validate_manifest

    raw_cells, graph_root, labels_path = (p.resolve() for p in
                                           (raw_cells, graph_root, labels_path))
    output = output.resolve()
    labels = load_labels(labels_path)
    counts = labels["class"].value_counts().to_dict()
    label_by_patient = labels.set_index("patient_number")["class"].to_dict()

    columns = ["patient number", "fov", "Group", "pred_mapped", "centroid-0", "centroid-1"]
    raw = pd.read_csv(raw_cells, usecols=columns)
    raw = raw[raw["patient number"].isin(label_by_patient)].copy()
    by_fov = {(int(patient), fov): part.reset_index(drop=True)
              for (patient, fov), part in raw.groupby(["patient number", "fov"], sort=False)}
    del raw

    frames = []
    manifest = []
    fov_dir = output / "fovs"
    for path in sorted(graph_root.glob("Patient_*_FOV*.txt")):
        match = re.fullmatch(r"Patient_(\d+)_(FOV\d+)\.txt", path.name)
        if match is None:
            continue
        patient, fov = int(match[1]), match[2]
        if patient not in label_by_patient:
            continue
        source = by_fov.get((patient, fov))
        if source is None:
            raise ValueError(f"Raw cells missing for patient {patient}, {fov}")
        if set(source.Group) != {label_by_patient[patient]}:
            raise ValueError(f"Class disagreement for patient {patient}, {fov}")
        vertices = graph_vertices(path)
        node_ids = sorted(vertices)
        if not node_ids or node_ids[-1] >= len(source):
            raise ValueError(f"Invalid graph vertex index in {path}")
        if any(source.iloc[node].pred_mapped != TYPES[vertices[node]] for node in node_ids):
            raise ValueError(f"Graph/raw cell-type mismatch in {path}")
        if any(vertices[node] == 13 for node in node_ids):
            raise ValueError(f"Tumor cell in original CISM graph {path}")
        selected = source.iloc[node_ids]
        if not np.isfinite(selected[["centroid-0", "centroid-1"]].to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or nonfinite coordinate in {fov}")
        if any(item["fov"] == fov for item in manifest):
            raise ValueError(f"FOV assigned to multiple graphs: {fov}")
        frame = pd.DataFrame({
            "Cell_ID": [node + 1 for node in node_ids],
            "SID": fov,
            "cellType": [vertices[node] + 1 for node in node_ids],
            "Centroid_X": selected["centroid-0"].to_numpy(),
            "Centroid_Y": selected["centroid-1"].to_numpy(),
        })
        input_file = fov_dir / f"{fov}.csv"
        frames.append(frame)
        manifest.append({
            "patient": patient, "class": label_by_patient[patient], "fov": fov,
            "graph_vertices": len(node_ids), "raw_cells": len(source),
            "graph_file": str(path), "smore_input": input_file.relative_to(output).as_posix(),
        })

    cohort = pd.DataFrame(manifest)
    validate_manifest(cohort)
    cells = pd.concat(frames, ignore_index=True)
    if len(cells) != expected_cells or cells.isna().any().any():
        raise ValueError(f"Unexpected cell count or missing coordinate: {len(cells)}")
    fov_dir.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        frame.to_csv(fov_dir / f"{frame.SID.iloc[0]}.csv", index=False)
    cells.to_csv(output / "smore_cells.csv", index=False)
    cohort.to_csv(output / "cohort_fovs.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({
        "raw_cells": str(raw_cells), "graph_root": str(graph_root), "labels": str(labels_path),
        "n_patients": 38, "class_counts": counts, "n_fovs": 76,
        "n_cells": len(cells), "cell_id": "original graph vertex ID plus one",
        "cell_type": "CISM graph code plus one; zero is reserved by SMORE",
        "note": "Only original CISM graph vertices are retained; tumor and isolated cells are absent.",
    }, indent=2) + "\n")
    print(f"Prepared {len(cells):,} cells from {len(cohort)} FOVs and 38 patients: {counts}")

    return cohort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cells", type=Path, default=MELANOMA_MAPPED_CELLS)
    parser.add_argument("--graph-root", type=Path, default=MELANOMA_GRAPHS)
    parser.add_argument("--labels", type=Path, default=MELANOMA_PATIENT_CLASS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        prepare(args.raw_cells, args.graph_root, args.labels, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
