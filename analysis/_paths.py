"""Repository paths shared by analysis entry points.

Every default input/output location used by the analysis scripts is defined
here, so the layout can be changed in one place.

Layout (same convention as the tutorial pipelines):
    pet_data/<Dataset>/                                   graph datasets (Patient_<p>_FOV<f>.txt + patient_class.csv)
    datasets/<dataset>/                                   source cell tables
    tutorial/runtime/serialized/<Dataset>/<n>/<Dataset>_cism_ready.pkl   serialized CISM artifacts
    tutorial/runtime/<analysis>/                          analysis outputs
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"

PET_DATA = REPO_ROOT / "pet_data"
DATASETS = REPO_ROOT / "datasets"
FANMOD_BINARIES = REPO_ROOT / "cism" / "FANMOD_binaries"

RUNTIME = REPO_ROOT / "tutorial" / "runtime"
SERIALIZED = RUNTIME / "serialized"


def serialized_artifact(dataset: str, motif_size: int) -> Path:
    """Serialized CISM artifact written by the tutorial pipelines (a dict with a 'cism' key)."""
    return SERIALIZED / dataset / str(motif_size) / f"{dataset}_cism_ready.pkl"


# Melanoma.
MELANOMA_MOTIF_SIZE = 4
MELANOMA_GRAPHS = PET_DATA / "Melanoma"
MELANOMA_PATIENT_CLASS = MELANOMA_GRAPHS / "patient_class.csv"
# Cell table whose cell_id / pred_mapped match the graph nodes (Omri's raw_cells.csv had these columns;
# datasets/melanoma/melanoma_cells.csv does not). Shared lab storage, also read directly by other scripts.
MELANOMA_MAPPED_CELLS = Path("/groups/assafza_group/assafza/Datasets/Melanoma/mapped_cell_types.csv")
MELANOMA_ARTIFACT = serialized_artifact("Melanoma", MELANOMA_MOTIF_SIZE)

# TNBC.
TNBC_ARTIFACT = serialized_artifact("TNBC", 3)

# CRC.
CRC_DATA = DATASETS / "crc"
CRC_CELLS = CRC_DATA / "CRC_cells.csv"
CRC_PATIENT_CLASS = CRC_DATA / "CRC_patient_class.csv"
CRC_GRAPHS = PET_DATA / "CRC"
CRC_ORIGINAL_14PLUS_GRAPHS = PET_DATA / "CRC_original_14plusUnidentified_full"
CRC_RUNTIME = RUNTIME / "crc"

# CosMx (prepared graph datasets live next to the other graph datasets).
COSMX_SOURCE = DATASETS / "cosmx"
COSMX_RUNTIME = RUNTIME / "cosmx"

# SMORE comparison: SMORE outputs, and the SMORE source checkout used by the batch runner.
SMORE_DIR = RUNTIME / "smore"
SMORE_SOURCE_DIR = SMORE_DIR / "SMORE"

# multi_class outputs.
MULTI_CLASS_RUNTIME = RUNTIME / "multi_class"


def require_path(path, description: str, hint: str = "") -> Path:
    """Return ``path`` if it exists, otherwise stop with a message saying what is missing and how to get it."""
    path = Path(path)
    if not path.exists():
        message = f"{description} not found: {path}"
        if hint:
            message += f"\n  {hint}"
        raise FileNotFoundError(message)
    return path
