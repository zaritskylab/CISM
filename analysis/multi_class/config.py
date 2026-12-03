from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# analysis._paths needs the repository root on sys.path, also when multi_class is
# imported as a top-level package (run_analysis.py puts only analysis/ on the path).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from analysis._paths import (  # noqa: E402
    FANMOD_BINARIES,
    MELANOMA_ARTIFACT,
    MELANOMA_GRAPHS,
    MELANOMA_MOTIF_SIZE,
    MELANOMA_PATIENT_CLASS,
    MULTI_CLASS_RUNTIME,
    REPO_ROOT,
    RUNTIME,
)


PROJECT_ROOT = REPO_ROOT
TUTORIAL_RUNTIME_DIR = RUNTIME
ORIGINAL_DATASET_DIR = MELANOMA_GRAPHS
PATIENT_CLASS_CSV = MELANOMA_PATIENT_CLASS
EXISTING_ARTIFACT = MELANOMA_ARTIFACT
DEFAULT_RAW_CENTROIDS_PATH = Path("/groups/assafza_group/assafza/Datasets/Melanoma/mapped_cell_types.csv")
RUNTIME_DIR = MULTI_CLASS_RUNTIME
FANMOD_BINARY_DIR = FANMOD_BINARIES
EXTERNAL_WITHOUT_PP_ROOT = Path("/groups/assafza_group/assafza/Omri/processed_data_23_10_2025")
EXTERNAL_WITHOUT_PP_DATASET_FOLDER = "melanoma_distance_100_XX"

DATASET_TYPE = "Disease"
DATASET_NAME = "Melanoma"
MOTIF_SIZE = MELANOMA_MOTIF_SIZE  # 4; EXISTING_ARTIFACT is the matching 4-node artifact
FANMOD_ITERATIONS = 1000
P_VALUE_THRESHOLD = 0.05
MAX_DISTANCE = 100
TUMOR_CELL_TYPE = "tumor"
REMOVED_CLUSTER_ALPHA = 0.01
REMOVED_CLUSTER_BUFFER = 0

ALL_LABELS = ("NN", "NP", "PN", "PP")
WITHOUT_PP_LABELS = ("NN", "NP", "PN")
OTHER_LABEL = "OTHER"
RANDOM_STATE = 0
MAX_CLASS_FEATURES = 30
STRINGENCY_GRID = tuple(round(value, 4) for value in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95))


@dataclass(frozen=True)
class VariantConfig:
    name: str
    labels: tuple[str, ...]
    tumor_removed_classes: tuple[str, ...]
    reuse_existing_artifact: bool = False
    external_precomputed_source: str | None = None

    @property
    def requires_tumor_removal(self) -> bool:
        return bool(self.tumor_removed_classes)


VARIANTS = {
    "all_classes_keep_tumor": VariantConfig(
        name="all_classes_keep_tumor",
        labels=ALL_LABELS,
        tumor_removed_classes=(),
        reuse_existing_artifact=True,
    ),
    "all_classes_remove_tumor": VariantConfig(
        name="all_classes_remove_tumor",
        labels=ALL_LABELS,
        tumor_removed_classes=("PN", "PP"),
    ),
    "without_pp_remove_tumor": VariantConfig(
        name="without_pp_remove_tumor",
        labels=WITHOUT_PP_LABELS,
        tumor_removed_classes=("PN",),
        external_precomputed_source="processed_data_23_10_2025",
    ),
}

MOTIF_PANEL_METHODS = ("one_vs_all_union", "one_vs_one_union", "one_vs_all_positive_union")
CONFIDENCE_STACK_METHODS = (
    "one_vs_all_confidence_stack",
    "one_vs_one_third_class_confidence_stack",
)
METHODS = (*MOTIF_PANEL_METHODS, *CONFIDENCE_STACK_METHODS)


def fanmod_executable_name() -> str:
    import platform

    return "LocalFANMOD - Windows" if platform.system().lower().startswith("win") else "LocalFANMOD"
