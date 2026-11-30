"""FOV naming shared by analysis entry points.

One naming style: FOV labels are "FOV<id>" (e.g. "FOV10", or "FOV10_p01" for a split tile) and graph
files are "Patient_<patient>_FOV<id>.txt" (never "FOVFOV<id>").

The inputs disagree, which is why these helpers exist: cell tables store fov as "FOV10", while CISM
artifacts store the id parsed from the graph file name without the prefix ("10", see
cism.data_preparation.common.parse_network_filename). Compare FOVs through fov_label().
"""
import pandas as pd


def fov_id(fov) -> str:
    """'FOV10' -> '10', '10' -> '10'."""
    text = str(fov)
    return text[3:] if text.startswith("FOV") else text


def fov_label(fov) -> str:
    """'10' -> 'FOV10', 'FOV10' -> 'FOV10'."""
    return f"FOV{fov_id(fov)}"


def graph_filename(patient, fov) -> str:
    """Graph file name for a patient/FOV, whether fov is given as 'FOV10' or '10'."""
    return f"Patient_{patient}_FOV{fov_id(fov)}.txt"


def with_fov_labels(frame: pd.DataFrame, column: str = "FOV") -> pd.DataFrame:
    """Rewrite ``frame[column]`` as FOV labels in place (fast for categorical columns) and return ``frame``."""
    values = frame[column]
    if isinstance(values.dtype, pd.CategoricalDtype):
        labels = [fov_label(category) for category in values.cat.categories]
        if len(set(labels)) == len(labels):
            frame[column] = values.cat.rename_categories(labels)
            return frame
    frame[column] = values.astype(str).map(fov_label)
    return frame
