# Multiclass melanoma classification

One-vs-one and one-vs-all classification with confidence stacking and motif-panel comparisons.

- `config.py` and `data_artifacts.py`: cohort variants and artifact preparation.
- `motif_panels.py`: motif-panel construction and provenance.
- `confidence_stacking.py` and `evaluate.py`: classification and evaluation.
- `run_analysis.py`: analysis entry point; run `python -m multi_class.run_analysis --help`.
- `results.ipynb`: inspect external saved results; notebook outputs are cleared.
- `reporting/`: Python report and figure builders.

Input data, serialized objects, runtime outputs, and generated reports are external. See `tests/test_multi_class.py` for self-contained regression checks.

Configure `melanoma_graphs`, `melanoma`, `melanoma_processed` and the
`melanoma_tutorials` artifact directory through the shared [input guide](../analysis/INPUTS.md).
Use the same profile for analysis and report generation:

```bash
python -m analysis.run --paths-config /path/to/paths.local.json \
  multi_class.run_analysis --help
```

Runtime outputs use `multiclass`; reports use `multiclass_reports`. The original
artifact location is explicit; the code no longer selects between nested and
flat tutorial runtime folders based on which happens to exist. The existing
processed-cohort fallback behavior remains: when the configured precomputed
source is unavailable, eligible variants build locally from their configured
source inputs. Confirm the protocol before treating a rebuilt variant as a
historical paper artifact.
