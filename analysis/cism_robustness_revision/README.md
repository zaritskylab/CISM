# Parameter robustness and uncertainty

Source code for parameter sensitivity, repeated-execution variability, motif recovery, patient-bootstrap uncertainty, and CRC/TNBC extensions.

- `analyze.py`: shared cohort preparation, native evaluation, and patient bootstrap.
- `native_classifier.py` and `native_sweep.py`: original-selector execution and parameter sweeps.
- `selection_audit.py`, `reference_mapping.py`, and `verify_outputs.py`: selection, motif identity, and output audits.
- `additional_uncertainty.py`, `crc_extension.py`, and `tnbc_extension.py`: additional cohorts and uncertainty analyses.
- `report.py`, `additional_report.py`, and `compile_report.py`: report generation from separately stored results.
- `test_analysis.py`: scientific regression checks; run `python -m unittest discover -s analysis/cism_robustness_revision -p test_analysis.py`.

Use the shared [input/path guide](../INPUTS.md) to configure cohort caches,
serialized objects and historical repeated-run artifacts. These files are not
included. Run through the wrapper so sibling imports and workers share paths:

```bash
python -m analysis.run --paths-config /path/to/paths.local.json \
  analysis.cism_robustness_revision.analyze --help
```

Outputs go to the profile's `robustness` directory. Historical run summaries
are read from `motif_noise_summary/final_analysis` under the output root;
`historical_runs` points to the original FANMOD/cache tree. These are distinct
inputs. Relocating caches does not bypass their strict provenance checks.
