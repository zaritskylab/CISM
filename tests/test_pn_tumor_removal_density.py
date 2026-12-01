"""Scientific aggregation and geometry boundaries for the portable S18 runner."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from analysis.spatial_density import pn_tumor_removal_density as density


def unequal_patch_counts():
    # Patient1: one FOV has3 patches, another has1. Patient2 shares FOV names.
    return pd.DataFrame({
        "patient": [1, 1, 1, 1, 2, 2], "fov": ["a", "a", "a", "b", "a", "b"],
        "patch_x_start_pixel": [0, 100, 200, 0, 0, 0],
        "patch_y_start_pixel": [0] * 6,
        "count_before": [10, 10, 10, 100, 5, 5],
        "count_after": [5, 0, 5, 80, 5, 5],
        # These legacy density values are deliberately wrong and must be ignored.
        "density_before": [999] * 6, "density_after": [999] * 6,
    })


def test_equal_fov_weight_independent_nonempty_selection_and_pixel_calibration():
    fovs, patients = density.patient_densities(unequal_patch_counts(), 100, .39)
    area = 39 ** 2
    p = patients.set_index("patient")
    assert p.loc[1, "density_before"] == pytest.approx(55 / area)
    assert p.loc[1, "density_after"] == pytest.approx(42.5 / area)
    assert p.loc[2, "density_before"] == pytest.approx(5 / area)
    assert p.loc[1, "fov_count"] == 2
    assert len(fovs) == 4
    _, old_scale = density.patient_densities(unequal_patch_counts(), 100, .5)
    np.testing.assert_allclose(patients.density_before,
                               old_scale.density_before * (.5 / .39) ** 2)


def test_patch_grid_keeps_original_extent_after_boundary_cells_removed():
    xy = np.array([[0., 0.], [100., 0.], [200., 0.], [201., 201.]])
    counts = density.patch_counts(xy, np.array([True, True, False, False]), 100)
    assert counts.count_before.sum() == 4
    assert counts.count_after.sum() == 2
    assert counts.patch_x_start_pixel.max() == 200
    assert counts.patch_y_start_pixel.max() == 200


def test_strict_inside_boundary_and_all_tumor_removal():
    xy = np.array([[0., 0.], [2., 0.], [0., 2.], [.2, .2], [0., 1.], [3., 3.]])
    tumor = np.array([True, True, True, False, False, False])
    mask = density.retention_mask(xy, tumor, [Polygon(xy[:3])])
    assert mask.tolist() == [False, False, False, False, True, True]
    regions = density.tumor_regions(xy, tumor, .01, 100)
    assert len(regions) == 1
    np.testing.assert_array_equal(density.retention_mask(xy, tumor, regions), mask)


@pytest.mark.parametrize("corruption", ["duplicate", "negative", "increased", "empty_fov", "wrong_grid"])
def test_invalid_inputs_do_not_silently_change_analysis_population(corruption):
    counts = unequal_patch_counts()
    if corruption == "duplicate":
        counts = pd.concat([counts, counts.iloc[:1]])
    elif corruption == "negative":
        counts.loc[0, "count_after"] = -1
    elif corruption == "increased":
        counts.loc[0, "count_after"] = 1000
    elif corruption == "empty_fov":
        counts.loc[counts.patient.eq(2), "count_after"] = 0
    elif corruption == "wrong_grid":
        counts.loc[0, "patch_x_start_pixel"] = 50
    with pytest.raises(ValueError):
        density.patient_densities(counts, 100, .39)


def test_all_unchanged_pairs_have_p_one():
    result = density.paired_test(pd.DataFrame({"density_before": [1., 2.], "density_after": [1., 2.]}))
    assert result["p_value"] == 1
    assert result["unchanged"] == 2


def test_cli_from_counts_writes_explicit_patient_recipe(tmp_path):
    source = tmp_path / "input.csv"
    unequal_patch_counts().to_csv(source, index=False)
    output = tmp_path / "output"
    density.main(["--patch-counts-csv", str(source), "--output-dir", str(output), "--expected-patients", "2"])
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["test"]["n_patients"] == 2
    assert metadata["geometry_verified"] is False
    assert "equal-FOV" in metadata["aggregation"]
    assert (output / "patient_density.pdf").is_file()


def test_raw_cells_cli_includes_example_panels(tmp_path):
    rows = []
    xy = [(0, 0), (2, 0), (0, 2), (.2, .2), (3, 3)]
    for patient in [1, 2]:
        for i, (x, y) in enumerate(xy):
            rows.append({"Group": "PN", "patient number": patient, "fov": "FOV1", "cell_id": i + 1,
                         "meta_pred": "Tumor" if i < 3 else "B cell", "centroid-0": x, "centroid-1": y})
    source = tmp_path / "cells.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "output"
    density.main(["--cells-csv", str(source), "--output-dir", str(output),
                  "--example-patient", "1", "--example-fov", "FOV1"])
    audit = pd.read_csv(output / "fov_removal_audit.csv")
    assert audit.non_tumor_cells_removed.tolist() == [1, 1]
    assert (output / "example_tumor_regions.pdf").is_file()
    assert (output / "example_patch_density.pdf").is_file()
