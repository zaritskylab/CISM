"""Shared settings and output validation for the two published SMORE modes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

SMORE_COMMIT = "580338e5ffd473a011d9f1a658df138a42824417"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "analysis/outputs/smore_matched"
MODES = ("sampled", "full")
CATALOG_COLUMNS = (
    "fov", "motif_number", "log_p_value", "p_value", "significant",
    "consensus_cell_types", "observed_znic_count", "sampled_radial_paths",
    "sampled_frequency", "path_probability", "n_train", "n_score",
    "graph_mode", "pwm_json",
)


@dataclass(frozen=True)
class RunSettings:
    mode: str
    path_probability: float
    graph_mode: str
    max_motifs: int
    n_train: int
    n_score: int
    random_seed: int
    is_enrich: bool
    smore_commit: str

    def tag(self, backend: str) -> str:
        if backend not in ("cpu", "gpu"):
            raise ValueError(f"Unknown backend: {backend}")
        tag = (f"g{self.graph_mode}_p{self.path_probability:g}_n{self.max_motifs}_"
               f"train{self.n_train}_score{self.n_score}")
        if backend == "gpu":
            tag += "_gpu"
        return tag + "_noenrich"

    def as_dict(self) -> dict:
        return asdict(self)


def load_settings(mode: str) -> RunSettings:
    """Load a fixed protocol; only path sampling differs between the presets."""
    if mode not in MODES:
        raise ValueError(f"Mode must be one of {MODES}")
    path = Path(__file__).with_name("presets") / f"{mode}.json"
    settings = RunSettings(**json.loads(path.read_text()))
    expected = dict(mode=mode, path_probability=0.1 if mode == "sampled" else 1.0,
                    graph_mode="delaunay", max_motifs=0, n_train=10, n_score=2,
                    random_seed=1240, is_enrich=False, smore_commit=SMORE_COMMIT)
    if settings.as_dict() != expected:
        raise ValueError(f"Preset {path} does not match the published protocol")
    return settings


def validate_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Validate the fixed historical cohort before extraction or evaluation."""
    required = {"patient", "class", "fov"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest missing {required - set(manifest.columns)}")
    if manifest[list(required)].isna().any().any():
        raise ValueError("Manifest contains missing cohort identifiers")
    if len(manifest) != 76 or manifest.fov.nunique() != 76:
        raise ValueError("Expected exactly 76 distinct FOVs")
    if not manifest.fov.map(lambda f: bool(re.fullmatch(r"FOV\d+", str(f)))).all():
        raise ValueError("FOV identifiers must have the form FOV123")
    if manifest.groupby("patient")["class"].nunique().max() != 1:
        raise ValueError("A patient has conflicting class labels")
    patients = manifest[["patient", "class"]].drop_duplicates()
    if patients.patient.nunique() != 38:
        raise ValueError("Expected exactly 38 distinct patients")
    if patients.groupby("class").patient.nunique().to_dict() != {"NN": 20, "NP": 18}:
        raise ValueError("Expected 20 NN and 18 NP patients")
    if "graph_vertices" in manifest:
        sizes = manifest.graph_vertices.to_numpy(dtype=float)
        if not np.isfinite(sizes).all() or (sizes < 4).any() or (sizes != np.floor(sizes)).any():
            raise ValueError("Graph vertex counts must be finite integers of at least four")
    return patients.sort_values("patient")


def check_outputs(manifest: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    rows = []
    for fov in manifest.fov:
        rows.append({"fov": fov,
                     "mat": (run_dir / f"{fov}.mat").is_file(),
                     "catalog": (run_dir / f"{fov}_motifs.csv").is_file(),
                     "metadata": (run_dir / f"{fov}_metadata.csv").is_file()})
    return pd.DataFrame(rows)


def read_fov_outputs(run_dir: Path, fov: str, settings: RunSettings,
                     backend: str, graph_cells: int | None = None):
    """Reject mismatched settings even when the motif catalog is empty."""
    mat = run_dir / f"{fov}.mat"
    if not mat.is_file() or mat.stat().st_size == 0:
        raise ValueError(f"Missing or empty native SMORE object for {fov}")
    metadata = pd.read_csv(run_dir / f"{fov}_metadata.csv")
    expected = dict(fov=fov, path_probability=settings.path_probability,
                    max_motifs=settings.max_motifs, n_train=settings.n_train,
                    n_score=settings.n_score, graph_mode=settings.graph_mode,
                    random_seed=settings.random_seed, backend=backend,
                    is_enrich=settings.is_enrich)
    required = set(expected) | {"sampled_radial_paths", "graph_cells"}
    if len(metadata) != 1 or not required.issubset(metadata.columns):
        raise ValueError(f"Missing/invalid run metadata for {fov}")
    meta = metadata.iloc[0]
    for key, value in expected.items():
        actual = meta[key]
        if isinstance(value, bool):
            matches = str(actual).lower() in (("false", "0") if not value else ("true", "1"))
        elif isinstance(value, (int, float)):
            matches = np.isfinite(float(actual)) and np.isclose(float(actual), value)
        else:
            matches = str(actual) == value
        if not matches:
            raise ValueError(f"{fov}: unexpected {key}: {actual!r}; expected {value!r}")
    paths = float(meta["sampled_radial_paths"])
    if not np.isfinite(paths) or paths <= 0 or paths != int(paths):
        raise ValueError(f"Invalid sampled-path denominator for {fov}")
    cells = float(meta.graph_cells)
    if not np.isfinite(cells) or cells < 4 or cells != int(cells):
        raise ValueError(f"Invalid graph-cell count for {fov}")
    if graph_cells is not None and int(cells) != graph_cells:
        raise ValueError(f"Graph-cell count mismatch for {fov}")
    catalog = pd.read_csv(run_dir / f"{fov}_motifs.csv")
    if not set(CATALOG_COLUMNS).issubset(catalog.columns):
        raise ValueError(f"Missing catalog columns for {fov}")
    if not catalog.empty:
        for key in ("fov", "graph_mode"):
            if not catalog[key].eq(expected[key]).all():
                raise ValueError(f"Catalog {key} mismatch for {fov}")
        for key in ("path_probability", "n_train", "n_score"):
            if not np.isclose(catalog[key].to_numpy(dtype=float), expected[key]).all():
                raise ValueError(f"Catalog {key} mismatch for {fov}")
        if not catalog.sampled_radial_paths.eq(int(paths)).all():
            raise ValueError(f"Inconsistent path denominators for {fov}")
        for column in ("p_value", "observed_znic_count", "sampled_frequency"):
            values = catalog[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid {column} in {fov} catalog")
        if catalog.p_value.gt(1).any():
            raise ValueError(f"Invalid p-value in {fov} catalog")
        if catalog.consensus_cell_types.isna().any() or not catalog.consensus_cell_types.map(
                lambda value: len(str(value).split("-")) == 4 and
                all(str(value).split("-"))).all():
            raise ValueError(f"Invalid four-cell consensus in {fov} catalog")
        if not np.allclose(catalog.sampled_frequency,
                           catalog.observed_znic_count / paths):
            raise ValueError(f"Inconsistent seed-hit frequencies for {fov}")
    return catalog, meta
