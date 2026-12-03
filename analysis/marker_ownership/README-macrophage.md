# Macrophage subtype enrichment in motif instances

`macrophage_subtype_enrichment.py` makes this analysis explicit instead of
requiring manual edits to the unidentified-cell notebook. It uses original
subtype annotations, not protein-expression clusters. No protein table,
coordinate join, images or serialized CISM object is required.

Install with Python 3.9 or newer:

```bash
python -m pip install -r analysis/marker_ownership/requirements-macrophage.txt
```

Run from the repository root:

```bash
python -m analysis.marker_ownership.macrophage_subtype_enrichment \
  --cells-csv /groups/assafza_group/assafza/Datasets/Melanoma/Melanona_MIBI_TOF_18_7_2024.csv \
  --motifs-dir /groups/assafza_group/assafza/Omri/melanoma_motif_instances \
  --groups NN NP \
  --output-dir analysis/outputs/macrophage_subtypes
```

Direct execution from another working directory also works. The cell table
must contain `Group`, `patient number`, `fov`, `cell_id` and `pred`, with
**original fine-grained subtype annotations** in `pred`. Keys must be unique.
Labels are stripped of surrounding whitespace and lowercased:

| Original label | Display label |
| --- | --- |
| `Mac` | Macrophage |
| `CD206_Mac` | CD206 macrophage |
| `Mono_CD14_DR` | Mono CD14 DR macrophage |
| `CD68_Mac` | CD68 macrophage |
| `DC sign Mac` | DC sign macrophage |

A coarse `mac` column cannot recover previously collapsed subtypes.

## Motifs and counting

[macrophage_motifs.json](macrophage_motifs.json) lists the ten macrophage motifs
from the original 19 NN/NP motifs, with five NN and five NP discovery
associations. IDs/associations follow the notebook's explicit lists; the
highlighted motif is `1639021836`. For other motif collections, pass
`--motif-manifest /path/to/manifest.json` using the same schema. IDs are strings
to preserve exact identity.

For each ID, `--motifs-dir` must contain:

- `<ID>.txt`: node types (`A.type = mac`) and edges (`A -> B`).
- `<ID>_hits_wide.csv`: one instance per row, with `patient`, `FOV` and `cell1`,
  `cell2`, etc. Node A maps to cell1, B to cell2, and so forth.

The table and hit exports must use the same cell-ID namespace and preparation.
This workflow consumes existing CISM instances; it does not discover motifs or
select a stringency. It validates every node's key and broad cell type. Missing
IDs, mismatched types, duplicate instance rows and repeated cells within one
instance raise errors. A full source cell table is needed to validate hits
outside the requested groups before excluding them. Discovery association is
an annotation: occurrences are pooled across **all selected cohort groups**,
not only the motif's associated group.

The background contains **all unique macrophage cells in the supplied cohort,
including motif members**. It is not the population outside selected motifs.
The foreground counts every macrophage node in every occurrence. A cell in
multiple occurrences contributes repeatedly; an instance with two macrophage
nodes contributes twice. Enrichment is:

`(subtype participations / all macrophage participations in that motif)`
`/ (subtype cells / all macrophage cells in the cohort)`.

Absent-background subtypes yield `NA`, without pseudocounts; present-background
subtypes absent from a motif yield zero. This is descriptive: repeated
participation is not independent biological replication. No inferential tests
or cell reannotation are performed.

## Outputs

The workflow produces background counts/fractions, motif participation counts,
motif fractions, enrichment ratios, per-motif support and unique-cell counts,
an annotated subtype-by-motif heatmap, and a schematic for each motif marked
`highlight`. Metadata records the cohort, counting rules, software versions and
hashes of every input, including definitions and hit tables.

Generated files belong under `analysis/outputs/` and are excluded from Git.
Only source, the motif manifest, requirements, documentation and tests are
published. Tests:
`python -m pytest tests/test_macrophage_subtype_enrichment.py`.
