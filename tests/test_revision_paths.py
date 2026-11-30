"""Portable path resolution, import order and worker inheritance."""
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import pytest

from analysis import _paths


@pytest.fixture(autouse=True)
def clean_path_environment(monkeypatch):
    for name in ["CISM_PATHS", "CISM_INPUT", "CISM_OUTPUT", "CISM_FANMOD_BINARY"]:
        monkeypatch.delenv(name, raising=False)


def worker_paths():
    from analysis._paths import input_path, output_path
    return str(input_path("melanoma")), str(output_path("robustness"))


def test_profile_paths_resolve_against_profile_and_roots(tmp_path, monkeypatch):
    folder = tmp_path / "configuration with spaces"
    folder.mkdir()
    profile = folder / "paths.json"
    profile.write_text(json.dumps({"input_root": "../data", "output_root": "../work",
                                   "inputs": {"melanoma": "cells"},
                                   "outputs": {"robustness": "uncertainty"}}))
    monkeypatch.setenv("CISM_PATHS", str(profile))
    monkeypatch.chdir(tmp_path)
    assert _paths.input_path("melanoma", "raw.csv") == tmp_path / "data/cells/raw.csv"
    assert _paths.output_path("robustness") == tmp_path / "work/uncertainty"
    assert not (tmp_path / "work").exists()  # Resolution/import must not write.


def test_environment_root_override_keeps_per_input_mapping(tmp_path, monkeypatch):
    profile = tmp_path / "paths.json"
    profile.write_text(json.dumps({"input_root": "ignored", "inputs": {"crc": "CRC source"}}))
    monkeypatch.setenv("CISM_PATHS", str(profile))
    monkeypatch.setenv("CISM_INPUT", str(tmp_path / "external disk"))
    assert _paths.input_path("crc") == tmp_path / "external disk/CRC source"
    assert _paths.input_path("motif_instances") == tmp_path / "external disk/melanoma/motif_instances"


def test_absolute_input_overrides_do_not_depend_on_input_root(tmp_path, monkeypatch):
    profile = tmp_path / "paths.json"
    profile.write_text(json.dumps({"inputs": {"crc_revision": str(tmp_path / "existing CRC")}}))
    monkeypatch.setenv("CISM_PATHS", str(profile))
    assert _paths.input_path("crc_revision", "cism_CRC_4.pkl") == tmp_path / "existing CRC/cism_CRC_4.pkl"


@pytest.mark.parametrize("config", [{"typo": "x"}, {"inputs": {"crcc": "x"}},
                                    {"outputs": []}, {"inputs": {"crc": 4}}])
def test_profile_typos_fail_before_analysis(tmp_path, monkeypatch, config):
    profile = tmp_path / "paths.json"
    profile.write_text(json.dumps(config))
    monkeypatch.setenv("CISM_PATHS", str(profile))
    with pytest.raises(ValueError):
        _paths.input_path("crc")


def test_spawn_worker_inherits_explicit_locations(tmp_path, monkeypatch):
    monkeypatch.setenv("CISM_INPUT", str(tmp_path / "data"))
    monkeypatch.setenv("CISM_OUTPUT", str(tmp_path / "outputs"))
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(worker_paths).result(timeout=30) == (
            str(tmp_path / "data/melanoma"), str(tmp_path / "outputs/robustness"))


def run_python(tmp_path, *arguments):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    return subprocess.run([sys.executable, *arguments], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=40)


def test_runner_lists_configuration_without_creating_outputs(tmp_path):
    result = run_python(tmp_path, "-m", "analysis.run", "--input-root", str(tmp_path / "inputs"),
                        "--output-root", str(tmp_path / "outputs"), "--list-inputs")
    assert result.returncode == 0, result.stderr
    resolved = json.loads(result.stdout)
    assert resolved["inputs"]["melanoma"] == str(tmp_path / "inputs/melanoma")
    assert not (tmp_path / "outputs").exists()


def test_runner_help_forwards_args_and_checks_inputs_before_loading_workflow(tmp_path):
    result = run_python(tmp_path, "-m", "analysis.run", "--input-root", str(tmp_path),
                        "--check-input", "melanoma", "analysis.cism_robustness_revision.analyze", "--help")
    assert result.returncode != 0
    assert "Missing input melanoma" in result.stderr
    result = run_python(tmp_path, "-m", "analysis.run", "--output-root", str(tmp_path / "output"),
                        "analysis.cism_robustness_revision.analyze", "--help")
    assert result.returncode == 0, result.stderr
    assert "--stage" in result.stdout
    assert not (tmp_path / "output").exists()


def test_multiclass_import_uses_profile_before_selecting_inputs(tmp_path):
    code = ("from multi_class import config; import json; "
            "print(json.dumps([str(config.RUNTIME_DIR), str(config.ORIGINAL_DATASET_DIR),"
            "str(config.FANMOD_BINARY_DIR / config.fanmod_executable_name())]))")
    env = os.environ.copy()
    env.update(CISM_INPUT=str(tmp_path / "input"), CISM_OUTPUT=str(tmp_path / "output"),
               CISM_FANMOD_BINARY=str(tmp_path / "binary folder/custom fanmod"),
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(tmp_path / "output/multiclass"),
                                         str(tmp_path / "input/melanoma/graphs"),
                                         str(tmp_path / "binary folder/custom fanmod")]


def test_producers_and_reports_share_configured_paths(tmp_path):
    """Moving tutorial results must keep dependent report defaults aligned."""
    profile = tmp_path / "paths.json"
    profile.write_text(json.dumps({
        "input_root": "data", "output_root": "work",
        "outputs": {"melanoma_tutorials": "../saved tutorial", "motif_noise_summary": "noise"},
    }))
    code = '''
import json
from analysis.spatial_scale import crop_fov_scale_experiment as crop
from analysis.permutation_controls import run_cism_label_permutation_test as perm
from analysis.permutation_controls import make_cism_label_permutation_report as report
from analysis.melanoma_characterization import make_cism_direct_distribution_test_plots as direct
from analysis.melanoma_characterization import make_cism_fixed_046_three_panel_figure as fixed
from analysis.motif_clustering import fanmod_patient_motif_clustering as cluster
from analysis.motif_clustering import build_fanmod_patient_motif_clustering_pdf as cluster_report
from analysis.noise_robustness import motif_noise_summary as noise
from multi_class import config
assert perm.DEFAULT_OUTPUT_ROOT == report.DEFAULT_ROOT == direct.DEFAULT_ROOT == fixed.ROOT
assert perm.DEFAULT_ARTIFACT == report.DEFAULT_ARTIFACT == direct.DEFAULT_ARTIFACT == config.EXISTING_ARTIFACT
assert crop.DEFAULT_ORIGINAL_ARTIFACT == config.EXISTING_ARTIFACT
assert crop.DEFAULT_PATIENT_CLASS_CSV == config.PATIENT_CLASS_CSV
assert cluster.DEFAULT_OUTPUT_DIR == cluster_report.DEFAULT_OUTPUT_DIR
print(json.dumps([str(perm.DEFAULT_ARTIFACT), str(noise.DEFAULT_OUTPUT_DIR)]))
'''
    env = os.environ.copy()
    env.update(CISM_PATHS=str(profile), PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(tmp_path / "saved tutorial/serialized/Melanoma_cism_ready.pkl"),
                                         str(tmp_path / "work/noise")]
    assert not (tmp_path / "work").exists()
