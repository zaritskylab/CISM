# Parameter robustness and uncertainty

Source code for parameter sensitivity, repeated-execution variability, motif recovery, patient-bootstrap uncertainty, and CRC/TNBC extensions.

- `analyze.py`: shared cohort preparation, native evaluation, and patient bootstrap.
- `native_classifier.py` and `native_sweep.py`: original-selector execution and parameter sweeps.
- `selection_audit.py`, `reference_mapping.py`, and `verify_outputs.py`: selection, motif identity, and output audits.
- `additional_uncertainty.py`, `crc_extension.py`, and `tnbc_extension.py`: additional cohorts and uncertainty analyses.
- `crc_label_permutation.py` and `tnbc_label_permutation.py` (with `README-crc-label-permutation.md` and `README-tnbc-label-permutation.md`): the CRC/TNBC patient-label permutation experiments, whose engine and saved `analysis/outputs/{crc_label_permutation_historical,tnbc_label_permutation_updated}` runs the extensions build on. Moved here from the deleted `analysis/permutation_controls/` on 2026-12-01; for new permutation controls use `figures/scripts/permutation_control.py`, which gives identical AUCs.
- `run_crc_singleton_classifier.py`: CRC patient cell-type frequencies and their random-forest LOOCV; `additional_uncertainty.py` and `additional_report.py` read its `analysis/outputs/crc_singleton_classifier/` outputs. Moved here from `crc_characterization/` on 2026-12-01.
- `report.py`, `additional_report.py`, and `compile_report.py`: report generation from separately stored results.
- `test_analysis.py`: scientific regression checks; run `python -m unittest discover -s analysis/cism_robustness_revision -p test_analysis.py`.

Run scripts from the repository root. External cohort caches, serialized objects, repeated-run results, and generated artifacts are not included. Scripts retain the original external source defaults; inspect the constants before running on another machine.
