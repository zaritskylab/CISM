"""Reader for serialized CISM artifacts that needs no CISM package import.

Moved from analysis/crc_characterization/plot_crc_motifs_vs_stringency.py (deleted 2026-12-01), unchanged. Used by
the CRC characterization scripts and analysis/cism_robustness_revision/crc_label_permutation.py.
"""
import pickle


class LegacyCISMArtifact:
    """State container for old CISM pickles; no old package imports required."""


class LegacyReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("CISM.cism.cism", "CISM"), ("cism.cism", "CISM")}:
            return LegacyCISMArtifact
        return super().find_class(module, name)

    def load(self):
        obj = super().load()
        # Tutorial-format artifacts are a dict holding the CISM object under "cism";
        # older CRC pickles are the bare CISM object.
        if isinstance(obj, dict) and "cism" in obj:
            obj = obj["cism"]
        return obj
