"""S18: alpha-shape tumor removal and paired patient-level tissue density.

Coordinates and alpha use pixels. Densities use the requested physical pixel
size. Nonempty patches are selected independently before/after removal, then
averaged within FOV, then equally across FOVs within each patient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import alphashape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError
from scipy.stats import wilcoxon

XY = ["centroid-0", "centroid-1"]
PATCH_KEYS = ["patient", "fov", "patch_x_start_pixel", "patch_y_start_pixel"]


def positive(value: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return number


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tumor_regions(coords: np.ndarray, tumor: np.ndarray, alpha: float,
                  max_distance_px: float) -> list:
    """Tumor components are induced from the full-FOV Delaunay graph.

    This is deliberately not Delaunay triangulation of tumor cells alone.
    """
    if not tumor.any():
        return []
    if len(coords) < 3:
        edges = np.array([(i, j) for i in range(len(coords))
                          for j in range(i + 1, len(coords))], dtype=int).reshape(-1, 2)
    else:
        try:
            triangles = Delaunay(coords).simplices
        except QhullError as exc:
            raise ValueError("Cannot triangulate FOV coordinates") from exc
        edges = np.unique(np.sort(np.concatenate([
            triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]],
        ]), axis=1), axis=0)
    edges = edges[(np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
                   <= max_distance_px) & tumor[edges[:, 0]] & tumor[edges[:, 1]]]
    indices = np.flatnonzero(tumor)
    mapping = np.full(len(coords), -1, dtype=int)
    mapping[indices] = np.arange(len(indices))
    e = mapping[edges]
    graph = coo_matrix((np.ones(2 * len(e)),
                        (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                       shape=(len(indices), len(indices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    regions = []
    for label in np.unique(labels):
        cluster = coords[indices[labels == label]]
        if len(cluster) > 2:
            region = alphashape.alphashape(cluster, alpha).buffer(0)
            if not region.is_empty:
                regions.append(region)
    return regions


def retention_mask(coords: np.ndarray, tumor: np.ndarray, regions: list) -> np.ndarray:
    inside = np.zeros(len(coords), dtype=bool)
    points = shapely.points(coords[:, 0], coords[:, 1])
    for region in regions:
        # Match the original implementation: strictly inside; boundary cells
        # remain unless they are themselves annotated as tumor.
        inside |= shapely.within(points, region)
    return ~(tumor | inside)


def patch_counts(coords: np.ndarray, keep: np.ndarray, patch_size_px: float) -> pd.DataFrame:
    """Use a fixed origin and the same full-FOV grid in both conditions."""
    bins = [np.arange(0, maximum + patch_size_px, patch_size_px)
            for maximum in coords.max(axis=0)]
    bins = [b if len(b) >= 2 else np.array([0., patch_size_px]) for b in bins]
    before = np.histogram2d(coords[:, 0], coords[:, 1], bins=bins)[0]
    after = np.histogram2d(coords[keep, 0], coords[keep, 1], bins=bins)[0]
    if before.sum() != len(coords) or after.sum() != keep.sum():
        raise ValueError("Patch grid did not account for every cell")
    x, y = np.meshgrid(bins[0][:-1], bins[1][:-1], indexing="ij")
    return pd.DataFrame({"patch_x_start_pixel": x.ravel(),
                         "patch_y_start_pixel": y.ravel(),
                         "count_before": before.ravel().astype(int),
                         "count_after": after.ravel().astype(int)})


def patient_densities(counts: pd.DataFrame, patch_size_px: float,
                      microns_per_pixel: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not np.isfinite([patch_size_px, microns_per_pixel]).all() or min(patch_size_px, microns_per_pixel) <= 0:
        raise ValueError("Patch size and pixel calibration must be positive and finite")
    required = PATCH_KEYS + ["count_before", "count_after"]
    missing = set(required) - set(counts)
    if missing:
        raise ValueError(f"Missing patch-count columns: {sorted(missing)}")
    if counts.empty or counts[required].isna().any().any() or counts.duplicated(PATCH_KEYS).any():
        raise ValueError("Patch counts must be nonempty with unique, complete patch keys")
    values = counts[["count_before", "count_after"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (values != np.floor(values)).any() or (values[:, 1] > values[:, 0]).any()):
        raise ValueError("Counts must be finite nonnegative integers; after cannot exceed before")
    for axis in ["patch_x_start_pixel", "patch_y_start_pixel"]:
        starts = counts[axis].to_numpy(float)
        if not np.isfinite(starts).all() or (starts < 0).any() or not np.allclose(
                starts / patch_size_px, np.round(starts / patch_size_px), rtol=0, atol=1e-8):
            raise ValueError("Patch origins do not match the requested fixed-pixel grid")
    frame = counts.copy()
    area = (patch_size_px * microns_per_pixel) ** 2
    pairs = []
    expected = frame.groupby(["patient", "fov"]).size().index
    for condition in ["before", "after"]:
        included = frame.loc[frame[f"count_{condition}"] > 0].copy()
        included["density"] = included[f"count_{condition}"] / area
        means = included.groupby(["patient", "fov"]).density.mean()
        if set(means.index) != set(expected):
            raise ValueError(f"A FOV has no nonempty patches {condition}; refusing to drop it silently")
        pairs.append(means.rename(f"density_{condition}"))
    fovs = pd.concat(pairs, axis=1).reset_index()
    patients = fovs.groupby("patient")[["density_before", "density_after"]].mean()
    patients["fov_count"] = fovs.groupby("patient").size()
    return fovs, patients.reset_index()


def paired_test(patients: pd.DataFrame) -> dict:
    if len(patients) < 2:
        raise ValueError("At least two paired patients are required")
    difference = np.round((patients.density_after - patients.density_before).to_numpy(), 12)
    if np.any(difference):
        result = wilcoxon(difference, zero_method="wilcox", alternative="two-sided", method="approx")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    else:
        statistic, pvalue = 0., 1.
    return {"n_patients": len(patients), "statistic": statistic, "p_value": pvalue,
            "method": "two-sided Wilcoxon signed-rank, normal approximation, zero_method=wilcox",
            "difference_rounding_decimals": 12, "increased": int((difference > 0).sum()),
            "decreased": int((difference < 0).sum()), "unchanged": int((difference == 0).sum())}


def save_patient_plot(patients: pd.DataFrame, test: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([patients.density_before, patients.density_after], positions=[1, 2],
               widths=.42, patch_artist=True, boxprops={"facecolor": "#d8e9db"})
    for before, after in zip(patients.density_before, patients.density_after):
        ax.plot([1, 2], [before, after], "-o", color="#398451", alpha=.35, markersize=3)
    ax.set_xticks([1, 2], ["Before", "After"])
    ax.set_ylabel("Mean cell density (cells / µm²)")
    ax.set_title(f"Paired patients: n={test['n_patients']}, Wilcoxon p={test['p_value']:.3g}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"patient_density.{extension}", dpi=250)
    plt.close(fig)


def plot_example(coords: np.ndarray, tumor: np.ndarray, keep: np.ndarray,
                 regions: list, counts: pd.DataFrame, args) -> None:
    convex = tumor_regions(coords, tumor, 0., args.max_distance_px)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, title, shapes in zip(axes, ["Tumor cells", f"α = {args.alpha:g}", "Convex hull (α = 0)"],
                                 [[], regions, convex]):
        ax.scatter(*coords[tumor].T, s=1, color="#4179a4", rasterized=True)
        for shape in shapes:
            for polygon in (shape.geoms if shape.geom_type == "MultiPolygon" else [shape]):
                if polygon.geom_type == "Polygon":
                    ax.plot(*polygon.exterior.xy, color="#c63f3f", linewidth=1)
        ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel("x (pixels)")
    axes[0].set_ylabel("y (pixels)")
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(args.output_dir / f"example_tumor_regions.{extension}", dpi=250)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    vmax = counts.count_before.max() / (args.patch_size_px * args.microns_per_pixel) ** 2
    for ax, condition in zip(axes, ["before", "after"]):
        matrix = counts.pivot(index="patch_y_start_pixel", columns="patch_x_start_pixel",
                              values=f"count_{condition}") / (args.patch_size_px * args.microns_per_pixel) ** 2
        im = ax.imshow(matrix, origin="lower", vmin=0, vmax=vmax, cmap="viridis",
                       extent=(0, matrix.shape[1] * args.patch_size_px, 0, matrix.shape[0] * args.patch_size_px))
        ax.set_title(condition.title()); ax.set_xlabel("x (pixels)")
    axes[0].set_ylabel("y (pixels)")
    fig.colorbar(im, ax=axes, label="Cell density (cells / µm²)")
    for extension in ["png", "pdf"]:
        fig.savefig(args.output_dir / f"example_patch_density.{extension}", dpi=250)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cells-csv", type=Path)
    source.add_argument("--patch-counts-csv", type=Path, help="Reuse counts, ignoring any old density columns")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", default="PN")
    parser.add_argument("--tumor-column", default="meta_pred")
    parser.add_argument("--tumor-label", default="Tumor")
    parser.add_argument("--alpha", type=positive, default=.01)
    parser.add_argument("--max-distance-px", type=positive, default=100.)
    parser.add_argument("--patch-size-px", type=positive, default=100.)
    parser.add_argument("--microns-per-pixel", type=positive, default=.39)
    parser.add_argument("--example-patient", type=int)
    parser.add_argument("--example-fov")
    parser.add_argument("--expected-patients", type=int)
    args = parser.parse_args(argv)
    if (args.example_patient is None) != (args.example_fov is None):
        parser.error("Supply both --example-patient and --example-fov")
    if args.patch_counts_csv and args.example_fov:
        parser.error("Example geometry requires --cells-csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_path = args.cells_csv or args.patch_counts_csv
    metadata = {"source": str(source_path.resolve()), "source_sha256": sha256(source_path),
                "source_mode": "cells" if args.cells_csv else "patch_counts",
                "group": args.group, "alpha": args.alpha, "max_distance_px": args.max_distance_px,
                "tumor_column": args.tumor_column, "tumor_label": args.tumor_label,
                "example_patient": args.example_patient, "example_fov": args.example_fov,
                "patch_size_px": args.patch_size_px, "microns_per_pixel": args.microns_per_pixel,
                "aggregation": "nonempty patches independently per condition -> FOV mean -> equal-FOV patient mean",
                "python": platform.python_version(),
                "versions": {p: version(p) for p in ["numpy", "pandas", "scipy", "shapely", "alphashape", "matplotlib"]}}
    if args.cells_csv:
        required = ["Group", "patient number", "fov", "cell_id", args.tumor_column] + XY
        cells = pd.read_csv(args.cells_csv, usecols=list(dict.fromkeys(required)))
        cells = cells.loc[cells.Group.eq(args.group)].copy()
        if cells.empty or cells[required].isna().any().any() or cells.duplicated(["patient number", "fov", "cell_id"]).any():
            raise ValueError("Require a nonempty cohort, complete values and unique cell keys")
        if not np.isfinite(cells[XY].to_numpy(float)).all() or (cells[XY] < 0).any().any():
            raise ValueError("Coordinates must be finite nonnegative pixel positions")
        frames, audit, example_found = [], [], False
        for (patient, fov), group in cells.groupby(["patient number", "fov"], sort=True):
            coords = group[XY].to_numpy(float)
            tumor = group[args.tumor_column].eq(args.tumor_label).to_numpy()
            regions = tumor_regions(coords, tumor, args.alpha, args.max_distance_px)
            keep = retention_mask(coords, tumor, regions)
            counts = patch_counts(coords, keep, args.patch_size_px)
            counts.insert(0, "fov", fov); counts.insert(0, "patient", patient)
            frames.append(counts)
            audit.append({"patient": patient, "fov": fov, "cells_before": len(group),
                          "tumor_cells_removed": int(tumor.sum()), "cells_after": int(keep.sum()),
                          "non_tumor_cells_removed": int((~keep & ~tumor).sum()), "regions": len(regions)})
            if patient == args.example_patient and str(fov) == args.example_fov:
                plot_example(coords, tumor, keep, regions, counts, args)
                example_found = True
        if args.example_fov and not example_found:
            raise ValueError("Requested example patient/FOV is absent from the selected cohort")
        counts = pd.concat(frames, ignore_index=True)
        pd.DataFrame(audit).to_csv(args.output_dir / "fov_removal_audit.csv", index=False)
    else:
        counts = pd.read_csv(args.patch_counts_csv)
        metadata["geometry_verified"] = False
        metadata["geometry_note"] = "Counts supplied externally; group, alpha and edge cutoff are assumed, not reconstructed"
    fovs, patients = patient_densities(counts, args.patch_size_px, args.microns_per_pixel)
    if args.expected_patients is not None and len(patients) != args.expected_patients:
        raise ValueError(f"Expected {args.expected_patients} patients; found {len(patients)}")
    test = paired_test(patients)
    counts[PATCH_KEYS + ["count_before", "count_after"]].to_csv(args.output_dir / "patch_counts.csv", index=False)
    fovs.to_csv(args.output_dir / "fov_mean_density.csv", index=False)
    patients.to_csv(args.output_dir / "patient_mean_density.csv", index=False)
    metadata.update({"n_fovs": len(fovs), "test": test})
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save_patient_plot(patients, test, args.output_dir)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
