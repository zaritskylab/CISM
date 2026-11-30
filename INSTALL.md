# Installation

Use the `omri-revision` branch and Python 3.9 or newer. The regression suite is
currently exercised with Python 3.9.23. The dependency bounds below are minimum
requirements, not a lockfile or a promise that every newer version was tested.

## Checkout and environment

```bash
git clone --branch omri-revision https://github.com/zaritskylab/CISM.git
cd CISM
python3 -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or
`.venv\Scripts\activate` on Windows, then:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[analysis,dev]"
python -m pytest tests
```

The equivalent requirements-file command is
`python -m pip install -r requirements-dev.txt` from the checkout root.
Use `python -m pip install -e .` for only the core CISM runtime, or
`python -m pip install -r requirements-analysis.txt` for analysis dependencies
without the test runner. Core requirements are read directly from
`requirements.txt` by `setup.py`, so the two installation methods cannot drift.

Torch and torch-geometric are already imported by the existing CISM graph
builder, so they remain core requirements even when no GNN training is run.
GPU-specific Torch installation and the corrected GNN workflow are separate
from this change.

## Optional extras

| Extra | Adds | Used by |
| --- | --- | --- |
| `analysis` | numba, pyarrow, Pillow and analysis numerical-library bounds | Patient-level tests, FANMOD cache analysis, microscopy and report utilities |
| `clustering` | umap-learn | Optional exploratory UMAP embeddings; final PCA/k-means does not require it |
| `notebooks` | IPython, ipykernel, nbformat | Notebook execution environment; use your existing notebook frontend |
| `interactive` | plotly | Interactive legacy graph explanations |
| `dev` | pytest | Regression tests |

Extras can be combined, for example
`python -m pip install -e ".[analysis,notebooks,dev]"`.
Core plots declare seaborn explicitly. Clustermap linkage uses the already
required SciPy implementation and does not need fastcluster.

## FANMOD+

The bundled `cism/FANMOD_binaries/LocalFANMOD` executable targets **Linux
x86-64** and depends on the host C/C++ runtime. Its executable permission is
tracked by Git and preserved in the wheel. Do not use that executable on macOS,
ARM or Windows; supply a compatible FANMOD+ build through the existing
`fanmod_path` and `fanmod_exe` configuration. Source:
[zaritskylab/FANMODPlus](https://github.com/zaritskylab/FANMODPlus).

The repository also retains its historical Windows binary resource. Its
filename contains invisible directional characters; use a compatible binary at
an explicitly configured path rather than guessing that filename. FANMOD's
subprocess arguments preserve spaces in input/output and executable paths.

Built wheels carry a platform tag because they contain native executable data.
Python code has no CPython-extension ABI dependency. Building a wheel on another
platform does not create a compatible FANMOD binary: provide one explicitly.

The native regression smoke test runs a tiny colored graph on Linux x86-64;
other platforms skip it. A successful import is not a substitute for this test.

## Analysis modules, notebooks and external inputs

The wheel includes `cism`, `pairwise`, `analysis` and `multi_class`, plus the
path-profile example, SMORE JSON presets, MATLAB wrapper/shims/notices and
macrophage motif manifest.
For example:

```bash
python -m analysis.spatial_density.pn_tumor_removal_density --help
python -m analysis.marker_ownership.macrophage_subtype_enrichment --help
python -m analysis.smore_comparison.run_smore_matched_batch --help
```

Use a source checkout for notebooks, documentation, GNN scripts and older
notebook workflows. Installing a wheel does
not provide private datasets, serialized CISM objects, motif instance files or
historical caches. Configure the shared [path profile and preparation guide](analysis/INPUTS.md),
or supply explicit input/output arguments documented by the topic README.
Do not write runtime outputs into installed package directories.

The standalone [S18](analysis/spatial_density/README-s18.md) and
[macrophage](analysis/marker_ownership/README-macrophage.md) workflows have small
separate requirement files when the full CISM stack is unnecessary. SMORE also
requires an external pinned upstream checkout and licensed MATLAB; see its
[setup instructions](analysis/smore_comparison/README.md).
