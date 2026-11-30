"""Runtime installation checks independent of private datasets and model runs."""
import os
import platform
import subprocess
from pathlib import Path

import pytest

from cism import helpers


def test_fanmod_arguments_preserve_paths_with_spaces(tmp_path, monkeypatch):
    output = tmp_path / "output with spaces"
    captured = []

    class Process:
        returncode = 0

        def __init__(self, command):
            captured.append(command)

        def communicate(self):
            (output / "patient 1.csv").write_text("fixture")

    monkeypatch.setattr(helpers.subprocess, "Popen", Process)
    assert helpers.run_fanmod("fanmod tool", str(tmp_path / "binary dir"), "2", 3,
                              str(output), str(tmp_path / "input dir"), "input file.txt", "patient 1")
    args = captured[0]
    assert args[0] == str(tmp_path / "binary dir" / "fanmod tool")
    assert args[args.index("-i") + 1] == str(tmp_path / "input dir" / "input file.txt")
    assert args[args.index("-o") + 1] == str(output / "patient 1.csv")


@pytest.mark.skipif(platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"},
                    reason="Bundled FANMOD binary targets Linux x86-64")
def test_bundled_fanmod_executes_on_tiny_colored_graph(tmp_path):
    binary = Path(helpers.__file__).parent / "FANMOD_binaries" / "LocalFANMOD"
    assert os.access(binary, os.X_OK), "Bundled Linux FANMOD must retain its executable bit"
    network = tmp_path / "small graph.txt"
    network.write_text("1 2 1 2\n2 3 2 1\n1 3 1 1\n")
    output = tmp_path / "small output.csv"
    result = subprocess.run([str(binary), "-i", str(network), "-o", str(output),
                             "-r", "2", "-s", "3", "--colored_vertcies", "-d"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert output.is_file()
