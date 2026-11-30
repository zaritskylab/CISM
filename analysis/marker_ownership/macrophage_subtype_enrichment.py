"""Descriptive enrichment of original macrophage subtypes in motif instances.

Background: unique NN/NP macrophage cells in the supplied cell table. Foreground:
macrophage-node participation across every supplied instance of each motif in
that cohort. A cell occurring in several instances contributes several times.
No protein clustering, protein-coordinate join or significance test is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY = ["patient number", "fov", "cell_id"]
SUBTYPES = ["mac", "cd206_mac", "mono_cd14_dr", "cd68_mac", "dc sign mac"]
DISPLAY = {"mac": "Macrophage", "cd206_mac": "CD206 macrophage",
           "mono_cd14_dr": "Mono CD14 DR macrophage", "cd68_mac": "CD68 macrophage",
           "dc sign mac": "DC sign macrophage"}
BROAD = {s: "mac" for s in SUBTYPES}
BROAD.update({"cd45ra+mhc2+": "b cell", "sma": "stroma", "collagen": "stroma",
              "collagen_sma": "stroma", "dcs": "dc", "cd14_cd11c_dcs": "dc",
              "cd11_cd11c_dcsign_dcs": "dc", "tfh%cd4 t cell": "cd4 t cell",
              "cd4 treg%cd4 t cell": "treg", "follicular_germinal_b_cell": "gc"})
DEFAULT_MANIFEST = Path(__file__).with_name("macrophage_motifs.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower()


def canonical(values: pd.Series) -> pd.Series:
    return normalized(values).replace(BROAD)


def load_cells(path: Path, groups: list[str]) -> pd.DataFrame:
    cells = pd.read_csv(path, usecols=KEY + ["Group", "pred"])
    if cells[KEY + ["Group", "pred"]].isna().any().any():
        raise ValueError("Cell table contains missing keys, groups or original subtype labels")
    if cells.duplicated(KEY).any():
        raise ValueError("Cell keys must be unique before counting any motif participation")
    if cells.groupby("patient number").Group.nunique().gt(1).any():
        raise ValueError("A patient cannot belong to multiple disease groups")
    if not set(groups).issubset(set(cells.Group)):
        raise ValueError("Requested cohort groups are missing from the cell table")
    # Keep the complete key lookup to distinguish an outside-cohort hit from a
    # missing/stale ID. Filtering to groups occurs after a validated hit join.
    cells["subtype"] = normalized(cells.pred)
    cells["broad_type"] = canonical(cells.pred)
    return cells


def parse_definition(path: Path) -> tuple[dict[str, str], list[tuple[str, str]]]:
    nodes, edges = {}, []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        node = re.fullmatch(r"\s*([A-Z])\.type\s*=\s*(.*?)\s*", line)
        edge = re.fullmatch(r"\s*([A-Z])\s*->\s*([A-Z])\s*", line)
        if node:
            label, cell_type = node.groups()
            if label in nodes or not cell_type:
                raise ValueError(f"Duplicate or empty motif node in {path}")
            nodes[label] = BROAD.get(cell_type.strip().lower(), cell_type.strip().lower())
        elif edge:
            edges.append(edge.groups())
        else:
            raise ValueError(f"Unsupported motif definition line in {path}: {line}")
    if not nodes or not edges or any(a not in nodes or b not in nodes or a == b for a, b in edges):
        raise ValueError(f"Invalid or incomplete motif definition: {path}")
    reached = {next(iter(nodes))}
    while True:
        expanded = reached | {b for a, b in edges if a in reached} | {a for a, b in edges if b in reached}
        if expanded == reached:
            break
        reached = expanded
    if reached != set(nodes):
        raise ValueError(f"Motif definition must be connected: {path}")
    if "mac" not in nodes.values():
        raise ValueError(f"Motif has no macrophage nodes: {path}")
    return nodes, edges


def count_participation(hits: pd.DataFrame, cells: pd.DataFrame,
                        nodes: dict[str, str], groups: list[str]) -> tuple[pd.Series, dict]:
    if hits.empty:
        raise ValueError("Motif hit table is empty")
    hits = hits.rename(columns={"patient": "patient number", "FOV": "fov"}).copy()
    node_columns = {label: f"cell{ord(label) - ord('A') + 1}" for label in nodes}
    required = ["patient number", "fov"] + list(node_columns.values())
    if not set(required).issubset(hits):
        raise ValueError(f"Missing hit columns: {sorted(set(required) - set(hits))}")
    if hits[required].isna().any().any() or hits.duplicated(required).any():
        raise ValueError("Hit table has missing keys or duplicate instance rows")
    if (np.diff(np.sort(hits[list(node_columns.values())].to_numpy(), axis=1), axis=1) == 0).any():
        raise ValueError("An instance cannot use the same cell for two motif nodes")
    totals = pd.Series(0, index=SUBTYPES, dtype="int64")
    selected_rows, unique_keys = None, []
    for label, column in node_columns.items():
        rows = hits[["patient number", "fov", column]].rename(columns={column: "cell_id"})
        joined = rows.merge(cells, on=KEY, how="left", validate="many_to_one", indicator=True)
        if not joined._merge.eq("both").all():
            raise ValueError(f"Unmatched cell keys at motif node {label}; cell table and hits must match")
        in_cohort = joined.Group.isin(groups)
        if selected_rows is None:
            selected_rows = in_cohort.to_numpy()
        elif not np.array_equal(selected_rows, in_cohort.to_numpy()):
            raise ValueError("A motif instance crosses cohort boundaries")
        if not joined.loc[in_cohort, "broad_type"].eq(nodes[label]).all():
            raise ValueError(f"Cell-type mismatch at motif node {label}; check motif definitions and cell IDs")
        if nodes[label] == "mac":
            focal = joined.loc[in_cohort]
            if not focal.subtype.isin(SUBTYPES).all():
                raise ValueError("Macrophage nodes require one of the five original subtype labels")
            totals += focal.subtype.value_counts().reindex(SUBTYPES, fill_value=0)
            unique_keys.append(focal[KEY])
    if not selected_rows.any():
        raise ValueError("No motif instances remain in the requested cohort")
    support = {"input_instances": len(hits), "cohort_instances": int(selected_rows.sum()),
               "excluded_instances_outside_cohort": int((~selected_rows).sum()),
               "macrophage_nodes_per_instance": sum(t == "mac" for t in nodes.values()),
               "macrophage_participations": int(totals.sum()),
               "unique_macrophage_cells": len(pd.concat(unique_keys).drop_duplicates())}
    return totals, support


def enrichment_table(background: pd.Series, counts: pd.DataFrame) -> pd.DataFrame:
    background = background.reindex(SUBTYPES, fill_value=0)
    if background.sum() <= 0 or (counts.sum(axis=0) <= 0).any():
        raise ValueError("Background and each motif must contain macrophages")
    if (counts.loc[background.eq(0)] > 0).any().any():
        raise ValueError("A motif subtype is absent from the supplied cohort background")
    baseline = background / background.sum()
    return counts.div(counts.sum(axis=0), axis=1).div(baseline.replace(0, np.nan), axis=0)


def draw_heatmap(ratios: pd.DataFrame, manifest: list[dict], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(7, len(manifest) * .85), 4.8))
    data = np.ma.masked_invalid(ratios.to_numpy())
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#dddddd")
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0)
    ax.set_yticks(range(len(SUBTYPES)), [DISPLAY[s] for s in SUBTYPES])
    ax.set_xticks(range(len(manifest)), [f"{m['id']}\n{m['association']}" for m in manifest],
                  rotation=60, ha="right", fontsize=8)
    for y, x in np.ndindex(data.shape):
        value = ratios.iloc[y, x]
        ax.text(x, y, f"{value:.2f}" if np.isfinite(value) else "NA", ha="center", va="center", fontsize=8,
                color="white" if not np.isfinite(value) or value < ratios.max().max() / 2 else "black")
    ax.set_xlabel("Motif (discovery association; occurrences pooled across selected cohort)")
    fig.colorbar(im, ax=ax, label="Subtype fraction in motif / fraction among all macrophages")
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"macrophage_subtype_enrichment.{extension}", dpi=250)
    plt.close(fig)


def draw_motif(nodes: dict[str, str], edges: list[tuple[str, str]], motif_id: str, output: Path) -> None:
    labels = sorted(nodes)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    positions = dict(zip(labels, np.column_stack([np.cos(angles), np.sin(angles)])))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for a, b in edges:
        ax.plot(*np.array([positions[a], positions[b]]).T, color="#888888", zorder=1)
    for label, kind in nodes.items():
        x, y = positions[label]
        ax.scatter(x, y, s=2200, color="#d7843f" if kind == "mac" else "#c7dce8", zorder=2)
        ax.text(x, y, f"{label}\n{kind}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Motif {motif_id}"); ax.axis("off"); ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"motif_{motif_id}.{extension}", dpi=250)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells-csv", type=Path, required=True,
                        help="Original labels in pred, plus Group, patient number, fov, cell_id")
    parser.add_argument("--motifs-dir", type=Path, required=True,
                        help="Contains <ID>.txt definitions and <ID>_hits_wide.csv instance tables")
    parser.add_argument("--motif-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--groups", nargs="+", default=["NN", "NP"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.motif_manifest.read_text())
    motifs = manifest["motifs"]
    if not motifs or len({str(m["id"]) for m in motifs}) != len(motifs):
        raise ValueError("Manifest must have nonempty, unique motif IDs")
    if any(not re.fullmatch(r"\d+", str(m["id"])) or not m.get("association") for m in motifs):
        raise ValueError("Each manifest motif needs a numeric ID and discovery association")
    if len(set(args.groups)) != len(args.groups):
        raise ValueError("Cohort groups must be unique")
    cells = load_cells(args.cells_csv, args.groups)
    cohort = cells.loc[cells.Group.isin(args.groups)]
    background = cohort.loc[cohort.subtype.isin(SUBTYPES), "subtype"].value_counts().reindex(SUBTYPES, fill_value=0)
    columns, support, definitions, sources = {}, [], {}, []
    for motif in motifs:
        mid = str(motif["id"])
        definition = args.motifs_dir / f"{mid}.txt"
        hits_path = args.motifs_dir / f"{mid}_hits_wide.csv"
        nodes, edges = parse_definition(definition)
        counts, audit = count_participation(pd.read_csv(hits_path), cells, nodes, args.groups)
        columns[mid] = counts
        support.append({"motif": mid, "association": motif["association"], **audit})
        definitions[mid] = (nodes, edges)
        sources.extend({"path": str(p.resolve()), "sha256": sha256(p)} for p in [definition, hits_path])
    counts = pd.DataFrame(columns)
    ratios = enrichment_table(background, counts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bg = pd.DataFrame({"cells": background, "fraction": background / background.sum()})
    bg.rename_axis("subtype").to_csv(args.output_dir / "background_subtypes.csv")
    counts.rename_axis("subtype").to_csv(args.output_dir / "motif_subtype_participation_counts.csv")
    counts.div(counts.sum(axis=0), axis=1).rename_axis("subtype").to_csv(args.output_dir / "motif_subtype_fractions.csv")
    ratios.rename_axis("subtype").to_csv(args.output_dir / "motif_subtype_fold_enrichment.csv")
    pd.DataFrame(support).to_csv(args.output_dir / "motif_support.csv", index=False)
    draw_heatmap(ratios, motifs, args.output_dir)
    for motif in motifs:
        if motif.get("highlight"):
            mid = str(motif["id"])
            draw_motif(*definitions[mid], mid, args.output_dir)
    metadata = {"groups": args.groups, "n_patients": int(cohort["patient number"].nunique()),
                "n_fovs": cohort.groupby(["patient number", "fov"]).ngroups,
                "background_cells": int(background.sum()), "motifs": support,
                "background": "All unique macrophage cells in supplied cohort, including motif members",
                "foreground": "Macrophage-node participations pooled across all cohort occurrences; repeated participation retained",
                "association": "Discovery annotation only; does not restrict the occurrence-pooling cohort",
                "undefined_enrichment": "NA when a subtype is absent from the background; no pseudocount",
                "inferential_testing": "None; descriptive enrichment, not independent-cell inference",
                "sources": [{"path": str(p.resolve()), "sha256": sha256(p)}
                            for p in [args.cells_csv, args.motif_manifest]] + sources,
                "python": platform.python_version(),
                "versions": {p: version(p) for p in ["numpy", "pandas", "matplotlib"]}}
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "motifs": len(motifs),
                      "background_cells": int(background.sum())}, indent=2))


if __name__ == "__main__":
    main()
