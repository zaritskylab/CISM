"""Known subtype proportions distinguish occurrence weighting from unique cells."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.marker_ownership import macrophage_subtype_enrichment as mac


def cohort():
    return pd.DataFrame({
        "patient number": [1, 1, 1, 1, 1, 2, 2, 2], "fov": ["FOV1"] * 8,
        "cell_id": [1, 2, 3, 4, 5, 1, 2, 3],
        "Group": ["NN"] * 5 + ["NP"] * 3,
        "pred": ["CD68_Mac", "Mac", "B cell", "B cell", "B cell", "Mac", "B cell", "B cell"],
        "subtype": ["cd68_mac", "mac", "b cell", "b cell", "b cell", "mac", "b cell", "b cell"],
        "broad_type": ["mac", "mac", "b cell", "b cell", "b cell", "mac", "b cell", "b cell"],
    })


def instance_rows():
    return pd.DataFrame({"patient": [1, 1, 2], "FOV": ["FOV1"] * 3,
                         "cell1": [1, 1, 1], "cell2": [3, 4, 2]})


def test_full_background_occurrence_weighting_and_patient_specific_ids():
    cells = cohort()
    counts, support = mac.count_participation(instance_rows(), cells, {"A": "mac", "B": "b cell"}, ["NN", "NP"])
    assert counts["cd68_mac"] == 2
    assert counts["mac"] == 1  # Patient2's cell1 is a different subtype.
    assert support["unique_macrophage_cells"] == 2
    assert support["macrophage_participations"] == 3
    background = cells.loc[cells.subtype.isin(mac.SUBTYPES), "subtype"].value_counts()
    ratio = mac.enrichment_table(background, pd.DataFrame({"m": counts}))
    assert ratio.loc["cd68_mac", "m"] == pytest.approx(2.)
    assert ratio.loc["mac", "m"] == pytest.approx(.5)
    assert np.isnan(ratio.loc["cd206_mac", "m"])


def test_multiple_macrophage_nodes_count_every_participation():
    hits = pd.DataFrame({"patient": [1], "FOV": ["FOV1"], "cell1": [1], "cell2": [2]})
    counts, support = mac.count_participation(hits, cohort(), {"A": "mac", "B": "mac"}, ["NN", "NP"])
    assert counts.sum() == 2
    assert support["macrophage_nodes_per_instance"] == 2


def test_outside_cohort_instances_are_reported_and_excluded():
    counts, support = mac.count_participation(instance_rows(), cohort(), {"A": "mac", "B": "b cell"}, ["NN"])
    assert counts.sum() == 2
    assert support["excluded_instances_outside_cohort"] == 1


@pytest.mark.parametrize("corruption", ["duplicate", "missing_id", "wrong_type", "self_node"])
def test_stale_or_malformed_hits_fail_instead_of_silently_dropping(corruption):
    hits = instance_rows()
    if corruption == "duplicate":
        hits = pd.concat([hits, hits.iloc[:1]])
    elif corruption == "missing_id":
        hits.loc[0, "cell1"] = 999
    elif corruption == "wrong_type":
        hits.loc[0, "cell1"] = 5
    else:
        hits.loc[0, "cell2"] = 1
    with pytest.raises(ValueError):
        mac.count_participation(hits, cohort(), {"A": "mac", "B": "b cell"}, ["NN", "NP"])


def test_load_cells_rejects_duplicate_background_keys(tmp_path):
    cells = cohort()
    path = tmp_path / "cells.csv"
    pd.concat([cells, cells.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        mac.load_cells(path, ["NN", "NP"])


def test_patient_group_conflicts_are_rejected(tmp_path):
    cells = cohort()
    cells.loc[0, "Group"] = "NP"
    path = tmp_path / "cells.csv"
    cells.to_csv(path, index=False)
    with pytest.raises(ValueError, match="multiple disease groups"):
        mac.load_cells(path, ["NN", "NP"])


def test_disconnected_definition_is_rejected(tmp_path):
    path = tmp_path / "motif.txt"
    path.write_text("A.type = mac\nB.type = b cell\nC.type = mac\nA -> B\n")
    with pytest.raises(ValueError, match="connected"):
        mac.parse_definition(path)


def test_cli_generates_enrichment_and_highlighted_motif(tmp_path):
    cells = tmp_path / "cells.csv"
    cohort().to_csv(cells, index=False)
    definition = tmp_path / "123.txt"
    definition.write_text("A.type = mac\nB.type = b cell\nA -> B\n")
    instance_rows().to_csv(tmp_path / "123_hits_wide.csv", index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"motifs": [{"id": "123", "association": "NN", "highlight": True}]}))
    output = tmp_path / "output"
    mac.main(["--cells-csv", str(cells), "--motifs-dir", str(tmp_path),
              "--motif-manifest", str(manifest), "--output-dir", str(output)])
    ratios = pd.read_csv(output / "motif_subtype_fold_enrichment.csv", index_col=0)
    assert ratios.loc["cd68_mac", "123"] == 2
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["background_cells"] == 3
    assert len(metadata["sources"]) == 4
    assert (output / "macrophage_subtype_enrichment.pdf").is_file()
    assert (output / "motif_123.pdf").is_file()
