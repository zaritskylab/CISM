"""Source locations and configurable input/output locations for revision code.

Set CISM_INPUT/CISM_OUTPUT or CISM_PATHS before importing an analysis. Relative
profile roots resolve against the profile file; input overrides against input
root and output overrides against output root. Importing creates no directories.
"""
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"

INPUT_DEFAULTS = {
    "melanoma": "melanoma",
    "melanoma_graphs": "melanoma/graphs",
    "crc": "crc",
    "tnbc": "tnbc",
    "hnscc_cosmx": "hnscc_cosmx",
    "melanoma_processed": "melanoma/processed",
    "historical_runs": "melanoma/historical_runs",
    "motif_instances": "melanoma/motif_instances",
    "crc_revision": "crc/revision",
    "legacy_repository": "legacy/CISM",
    "protein_dotplot_reference": "reference_figures/protein_dotplot.png",
    "marker_ownership_reference": "reference_figures/marker_ownership.png",
}


def _profile() -> tuple[dict, Path]:
    filename = os.environ.get("CISM_PATHS")
    if not filename:
        return {}, REPO_ROOT
    path = Path(filename).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("CISM_PATHS must contain a JSON object")
    unknown = set(config) - {"input_root", "output_root", "inputs", "outputs", "fanmod_binary"}
    if unknown:
        raise ValueError(f"Unknown path-profile fields: {sorted(unknown)}")
    for key in ["inputs", "outputs"]:
        values = config.get(key, {})
        if not isinstance(values, dict) or any(not isinstance(v, str) or not v for v in values.values()):
            raise ValueError(f"Profile {key} must map names to nonempty path strings")
    unknown_inputs = set(config.get("inputs", {})) - set(INPUT_DEFAULTS)
    if unknown_inputs:
        raise ValueError(f"Unknown input names: {sorted(unknown_inputs)}")
    return config, path.parent


def _relative(value, root: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("Configured paths must be nonempty strings")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def input_root() -> Path:
    config, base = _profile()
    # Environment overrides are relative to the invocation directory, not the
    # profile's directory; profile values are always relative to that file.
    if "CISM_INPUT" in os.environ:
        return _relative(os.environ["CISM_INPUT"], Path.cwd())
    return _relative(config.get("input_root", REPO_ROOT / "data"), base)


def output_root() -> Path:
    config, base = _profile()
    if "CISM_OUTPUT" in os.environ:
        return _relative(os.environ["CISM_OUTPUT"], Path.cwd())
    return _relative(config.get("output_root", ANALYSIS_DIR / "outputs"), base)


def input_path(name: str, *parts: str) -> Path:
    if name not in INPUT_DEFAULTS:
        raise ValueError(f"Unknown input {name!r}; choose from {sorted(INPUT_DEFAULTS)}")
    config, _ = _profile()
    return _relative(config.get("inputs", {}).get(name, INPUT_DEFAULTS[name]), input_root()).joinpath(*parts)


def output_path(name: str, *parts: str) -> Path:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Output names must be a single directory name")
    config, _ = _profile()
    return _relative(config.get("outputs", {}).get(name, name), output_root()).joinpath(*parts)


def fanmod_binary() -> Path:
    config, base = _profile()
    if "CISM_FANMOD_BINARY" in os.environ:
        return _relative(os.environ["CISM_FANMOD_BINARY"], Path.cwd())
    return _relative(config.get("fanmod_binary", REPO_ROOT / "cism/FANMOD_binaries/LocalFANMOD"), base)
