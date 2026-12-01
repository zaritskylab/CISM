from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from cism.cism import TissueStateDiscriminativeMotifs

REPO_ROOT = Path(__file__).resolve().parents[2]
# the tutorials' network datasets and FANMOD results (tutorial/cism_tutorial.py, tutorial/run_melanoma_pipeline.py)
PET_DATA_ROOT = REPO_ROOT / 'pet_data'
TUTORIAL_RUNTIME_ROOT = REPO_ROOT / 'tutorial' / 'runtime'

# same class names as the tutorials' map_survival_rate_to_class
SHORT_TERM = 'Short-term survival'
LONG_TERM = 'Long-term survival'

# graph color id -> cell type name, the common_cells_type of each dataset's CISM run (checked against the cell tables)
TNBC_CELLS_TYPE = {
    0: 'B cells', 1: 'CD3 T cells', 2: 'CD4 t cells', 3: 'CD8 T cells', 4: 'DC', 5: 'DC/Mono', 6: 'Endothelial',
    7: 'Immune other', 8: 'Macrophages', 9: 'Mesenchyme', 10: 'Mono/Neu', 11: 'NK cells', 12: 'Neutrophils',
    13: 'Tregs', 14: 'Tumor', 15: 'Unidentified',
}
# meta_pred labels, except tumor cells, which keep their pred subtype
GLIOMA_CELLS_TYPE = {
    0: 'APC', 1: 'Bcells', 2: 'DC_Mac_CD209', 3: 'Endothelial_cells', 4: 'Immune_unassigned', 5: 'Macrophage_CD206',
    6: 'Macrophage_CD68', 7: 'Macrophage_CD68_CD163', 8: 'Mast_cells', 9: 'Microglia', 10: 'Microglia_CD163',
    11: 'Myeloid_CD11b_HLADRminus', 12: 'Myeloid_CD11b_HLADRplus', 13: 'Myeloid_CD14', 14: 'Myeloid_CD141',
    15: 'Myeloid_CD14_CD163', 16: 'Neurons', 17: 'Neutrophils', 18: 'Tcell_CD4', 19: 'Tcell_CD8', 20: 'Tcell_FoxP3',
    21: 'Tumor', 22: 'Tumor_ApoE', 23: 'Tumor_B7H3', 24: 'Tumor_EGFR', 25: 'Tumor_GFAP', 26: 'Tumor_GM2_GD2',
    27: 'Tumor_GPC2', 28: 'Tumor_H3K27M', 29: 'Tumor_IDH1', 30: 'Tumor_Olig2', 31: 'Undetermined',
}
# meta_pred of analysis/melanoma/melanoma_cells.csv: the paper's 16 types (pred_mapped of
# Datasets/Melanoma/mapped_cell_types.csv), with the same color codes; 13 (tumor) never occurs in these graphs
MELANOMA_CELLS_TYPE = {
    0: 'B cell', 1: 'CD4 APC', 2: 'CD4 T cell', 3: 'CD4 Treg T cell', 4: 'CD8 T cell', 5: 'DCs',
    6: 'Germinal Center cell', 7: 'Hevs', 8: 'Macrophage', 9: 'Memory CD4 T cell', 10: 'NK cell', 11: 'Neutrophil',
    12: 'Stroma', 13: 'Tumor', 14: 'Unidentified', 15: 'Vessels',
}
# meta_pred of analysis/seaad/adnc_neighborhoods/seaad_cells_column_cortex_neighborhood.csv: SEA-AD's cellular
# neighborhoods for neurons, glial subclasses and Microglia-PVM kept apart, Endothelial + VLMC as Vascular
SEAAD_NEIGHBORHOOD_CELLS_TYPE = {
    0: 'Astrocyte', 1: 'CGE inhibitory', 2: 'Deep-projecting excitatory', 3: 'IT excitatory', 4: 'MGE inhibitory',
    5: 'Microglia-PVM', 6: 'OPC', 7: 'Oligodendrocyte', 8: 'Vascular',
}
# class of datasets/crc/CRC_cells.csv in alphabetical order (checked against the graph colors' per-FOV counts)
CRC_CELLS_TYPE = {
    0: 'Bcell', 1: 'CD3T', 2: 'CD4T', 3: 'CD8T', 4: 'DC', 5: 'Endothelial', 6: 'Fibroblast', 7: 'Lymphatic',
    8: 'Macrophage', 9: 'Neuron', 10: 'Neutrophil', 11: 'Plasma', 12: 'SMV', 13: 'Stroma', 14: 'Treg', 15: 'Tumor',
    16: 'Unidentified',
}


@dataclass(frozen=True)
class SurvivalLabels:
    # headerless "<patient uid>,<survival days>" rows, the patient_class.csv format from the README
    csv_path: Path
    # patients with survival days < cutoff_days are short-term, the rest long-term
    cutoff_days: int
    axis_label: str = 'Survival days'


@dataclass(frozen=True)
class FanmodPaths:
    """Where a dataset's FANMOD outputs and their parse cache are (FANMOD only runs for FOVs without an output)."""
    output_root: Path
    cache_root: Path


@dataclass(frozen=True)
class OptimalRun:
    """The CISM setting the figures use for one pair of classes, and the GNN baseline's AUCs on that pair."""
    motif_size: int
    stringency: float
    max_class_features: int = 30
    # FANMOD IDs of the discriminative motifs the paper's figures mark, in their numbering (I, II, III...)
    highlighted_motifs: tuple = ()
    # leave-one-patient-out ROC AUC per seed of the GNN baseline (baselines/GNN, run separately); () draws no GNN line
    gnn_aucs: tuple = ()


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    display_name: str
    # folder of CISM network files (Patient_<id>_FOV<fov>.txt); None while the dataset has no graphs in data/
    graphs_dir: Optional[Path] = None
    cells_type: Optional[dict] = None
    # Patient_uId = patient_uid_prefix + patient id, the way the patient class csv keys patients
    patient_uid_prefix: str = ''
    # None for datasets whose classes are not short vs long survival
    survival: Optional[SurvivalLabels] = None
    # classes of non-survival datasets: headerless "<patient uid>,<raw class>" csv, and raw class -> class name
    patient_class_csv: Optional[Path] = None
    class_names: Optional[dict] = None
    # the two classes figures compare unless told otherwise, for datasets with more than two
    default_classes: Optional[tuple] = None
    fanmod: Optional[FanmodPaths] = None
    # pair of classes (either order) -> its OptimalRun; figures read it through optimal_run(config, classes)
    optimal_runs: dict = field(default_factory=dict)


MELANOMA_OLD_AMOS_ROOT = TUTORIAL_RUNTIME_ROOT / 'melanoma_old_amos'


# the melanoma old-FANMOD runs' settings per pair of classes
MELANOMA_OLD_AMOS_SETTINGS = {('NN', 'NP'): dict(motif_size=4, stringency=0.46),
                              ('PN', 'NP'): dict(motif_size=5, stringency=0.4)}


def melanoma_old_amos(key: str, display_name: str, data_root: Path, variant: str, gnn_aucs: dict,
                      default_classes: tuple = ('NN', 'NP')) -> DatasetConfig:
    """A melanoma run of tutorial/run_melanoma_old_amos_pipeline.py: its graphs in data_root/Melanoma, the old FANMOD
    outputs, the variant's own parse cache, MELANOMA_OLD_AMOS_SETTINGS, and gnn_aucs: pair of classes -> the GNN's
    AUCs on those patients."""
    return DatasetConfig(
        key=key,
        display_name=display_name,
        graphs_dir=data_root / 'Melanoma',
        cells_type=MELANOMA_CELLS_TYPE,
        patient_uid_prefix='Melanoma',
        patient_class_csv=data_root / 'Melanoma' / 'patient_class.csv',
        class_names={'NN': 'NN', 'NP': 'NP', 'PN': 'PN'},
        default_classes=default_classes,
        fanmod=FanmodPaths(output_root=MELANOMA_OLD_AMOS_ROOT / 'fanmod_output',
                           cache_root=MELANOMA_OLD_AMOS_ROOT / variant / 'fanmod_cache'),
        optimal_runs={pair: OptimalRun(**setting, gnn_aucs=gnn_aucs.get(pair, ()))
                      for pair, setting in MELANOMA_OLD_AMOS_SETTINGS.items()})


DATASETS = {
    'tnbc': DatasetConfig(
        key='tnbc',
        display_name='TNBC',
        graphs_dir=PET_DATA_ROOT / 'TNBC',
        cells_type=TNBC_CELLS_TYPE,
        patient_uid_prefix='TNBC',
        survival=SurvivalLabels(csv_path=REPO_ROOT / 'datasets' / 'tnbc' / 'patient_class_survival_days.csv',
                                cutoff_days=1000),
        # analysis/tnbc/mibitof_tnbc_tutorial.ipynb's motifs. Figure 8's motifs I-III are the CD4 T - DC/Mono - Tumor,
        # B - CD8 T - Tumor and CD4 T - CD4 T - CD4 T triangles
        fanmod=FanmodPaths(output_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_output',
                           cache_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_cache'),
        optimal_runs={(SHORT_TERM, LONG_TERM): OptimalRun(motif_size=3, stringency=0.45,
                                                          highlighted_motifs=(6077900, 1867212, 6052940),
                                                          gnn_aucs=(0.62,))}),  # GNN: Balanced-LOPO result
    # survival_duration_days_first_diag from the glioma metadata_complete.csv, for the 49 patients with
    # spatial transcriptomics (NS == 1). 548 days (1.5 years) reproduces the paper's short/long labels exactly.
    # The paper (Piyadasa et al., Fig. 7J): short-term < 1.5 years, long-term > 1.5 years; survival is in whole days,
    # so 548 days splits them.
    'glioma': DatasetConfig(
        key='glioma',
        display_name='Human Glioma',
        graphs_dir=PET_DATA_ROOT / 'Human_Glioma_Short_vs_Long_Paper_Aligned',
        cells_type=GLIOMA_CELLS_TYPE,
        patient_uid_prefix='Glioma',
        survival=SurvivalLabels(csv_path=REPO_ROOT / 'datasets' / 'glioma' / 'patient_class_survival_days.csv',
                                cutoff_days=548,
                                axis_label='Survival days (from first diagnosis)'),
        # the paper run's tuned settings (CISM_paper_revision/melanoma_tutorials/cism_tutorial.py)
        fanmod=FanmodPaths(output_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_output',
                           cache_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_cache'),
        optimal_runs={(SHORT_TERM, LONG_TERM): OptimalRun(motif_size=4, stringency=0.2526,
                                                          gnn_aucs=(0.7407, 0.7862, 0.7407, 0.7492, 0.6919))}),
    'melanoma': DatasetConfig(
        key='melanoma',
        display_name='Melanoma',
        graphs_dir=PET_DATA_ROOT / 'Melanoma',
        cells_type=MELANOMA_CELLS_TYPE,
        patient_uid_prefix='Melanoma',
        patient_class_csv=PET_DATA_ROOT / 'Melanoma' / 'patient_class.csv',
        class_names={'NN': 'NN', 'NP': 'NP', 'PN': 'PN'},
        default_classes=('NN', 'NP'),
        fanmod=FanmodPaths(output_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_output',
                           cache_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_cache'),
        # NN vs NP: the old Melanoma_100_distance_NN_NP.ipynb's motif-induced matrices, 5-node motifs at 0.46
        optimal_runs={('NN', 'NP'): OptimalRun(motif_size=5, stringency=0.46, gnn_aucs=(0.71,)),
                      ('PN', 'NP'): OptimalRun(motif_size=5, stringency=0.4, gnn_aucs=(0.7,))}),
    # melanoma on the old (Amos) FANMOD outputs (tutorial/run_melanoma_old_amos_pipeline.py): the full cohort as the
    # NN vs NP control ('..._with_p31') and the PN vs NP control ('..._with_p83'), and the runs without patient 31 (NN)
    # or 83 (PN). Same graphs as 'melanoma'; GNN AUCs only where the GNN was run on those patients
    'melanoma_old_amos_with_p31': melanoma_old_amos('melanoma_old_amos_with_p31', 'Melanoma (with patient 31)',
                                                    PET_DATA_ROOT,
                                                    'with_patient31',
                                                    gnn_aucs={('NN', 'NP'): (0.71, ), ('PN', 'NP'): (0.7, )}),
    'melanoma_old_amos_without_p31': melanoma_old_amos('melanoma_old_amos_without_p31',
                                                       'Melanoma (without patient 31)',
                                                       PET_DATA_ROOT / 'Melanoma_without_patient31',
                                                       'without_patient31', gnn_aucs={}),
    # the full cohort again, for PN vs NP by default; it reads with_p31's parse cache (the same FOVs)
    'melanoma_old_amos_with_p83': melanoma_old_amos('melanoma_old_amos_with_p83', 'Melanoma (with patient 83)',
                                                    PET_DATA_ROOT, 'with_patient31',
                                                    gnn_aucs={('NN', 'NP'): (0.71, ), ('PN', 'NP'): (0.7, )},
                                                    default_classes=('PN', 'NP')),
    'melanoma_old_amos_without_p83': melanoma_old_amos('melanoma_old_amos_without_p83',
                                                       'Melanoma (without patient 83)',
                                                       PET_DATA_ROOT / 'Melanoma_without_patient83',
                                                       'without_patient83', gnn_aucs={},
                                                       default_classes=('PN', 'NP')),
    # SEA-AD MTG MERFISH, cortical-column FOVs, run by tutorial/run_seaad_pipeline.py: ADNC Intermediate/High vs
    # Not AD/Low (the NIA-AA threshold), 9 neighborhood colors, at that run's tuned stringency
    'seaad_adnc': DatasetConfig(
        key='seaad_adnc',
        display_name='SEA-AD MTG',
        graphs_dir=PET_DATA_ROOT / 'SEAAD_ADNC_Neighborhoods',
        cells_type=SEAAD_NEIGHBORHOOD_CELLS_TYPE,
        patient_uid_prefix='SEAAD_ADNC_Neighborhoods',
        patient_class_csv=PET_DATA_ROOT / 'SEAAD_ADNC_Neighborhoods' / 'patient_class.csv',
        # no spaces: _load_tissue_state strips them from mapped class names
        class_names={'adnc_not_low': 'ADNC-Not/Low', 'adnc_int_high': 'ADNC-Int/High'},
        default_classes=('ADNC-Not/Low', 'ADNC-Int/High'),
        fanmod=FanmodPaths(output_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_output',
                           cache_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_cache'),
        optimal_runs={('ADNC-Not/Low', 'ADNC-Int/High'): OptimalRun(motif_size=4, stringency=0.4411,
                                                                    gnn_aucs=(0.489, 0.539, 0.445, 0.670, 0.528))}),
    # Omri's CRC graphs (one FOV per patient) and 3/4-node FANMOD results; patient_class.csv is the Group column of
    # datasets/crc/CRC_patient_class.csv (1 = Crohn's-like reaction, 2 = diffuse inflammatory infiltration)
    'crc': DatasetConfig(
        key='crc',
        display_name='CRC',
        graphs_dir=PET_DATA_ROOT / 'CRC',
        cells_type=CRC_CELLS_TYPE,
        patient_uid_prefix='CRC',
        patient_class_csv=PET_DATA_ROOT / 'CRC' / 'patient_class.csv',
        class_names={1: 'CLR', 2: 'DII'},
        default_classes=('CLR', 'DII'),
        fanmod=FanmodPaths(output_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_output',
                           cache_root=TUTORIAL_RUNTIME_ROOT / 'fanmod_cache'),
        # Omri's CRC notebook optimum (analysis/cism_robustness_revision/crc_label_permutation.py's fixed stringency)
        optimal_runs={('CLR', 'DII'): OptimalRun(motif_size=4, stringency=0.55)}),
}
# datasets the motif figures can run on: FANMOD results and a CISM setting for at least one pair of classes
MOTIF_DATASETS = [key for key, config in DATASETS.items() if config.fanmod is not None and config.optimal_runs]


def survival_class_func(cutoff_days: int):
    def map_survival_rate_to_class(survival_rate: int):
        if survival_rate < cutoff_days:
            return SHORT_TERM
        return LONG_TERM

    return map_survival_rate_to_class


def tissue_state_kwargs(config: DatasetConfig) -> dict:
    """The patient class arguments of TissueStateDiscriminativeMotifs / PairwiseAnalysis for this dataset."""
    if config.survival is not None:
        return dict(tissue_state_csv_path=str(config.survival.csv_path),
                    tissue_state_to_string=None,
                    tissue_state_func=survival_class_func(config.survival.cutoff_days))
    return dict(tissue_state_csv_path=str(config.patient_class_csv),
                tissue_state_to_string=config.class_names,
                tissue_state_func=None)


def all_classes(config: DatasetConfig) -> list:
    if config.survival is not None:
        return [SHORT_TERM, LONG_TERM]
    return list(config.class_names.values())


def class_labels(config: DatasetConfig, classes=None) -> list:
    """The two classes a figure compares: the given ones, else the dataset's default pair."""
    available = all_classes(config)
    classes = list(classes or config.default_classes or available)
    if len(set(classes)) != 2 or len(classes) != 2 or not set(classes) <= set(available):
        raise ValueError(f'{config.display_name}: pick two of its classes {available}, got {classes}')
    return classes


def _find_optimal_run(config: DatasetConfig, classes: list) -> Optional[OptimalRun]:
    available = set(all_classes(config))
    for pair, run in config.optimal_runs.items():
        if len(set(pair)) != 2 or not set(pair) <= available:
            raise ValueError(f'{config.display_name}: optimal_runs key {pair} is not two of its classes {sorted(available)}')
        if set(pair) == set(classes):
            return run
    return None


def optimal_run(config: DatasetConfig, classes: list) -> OptimalRun:
    """The CISM setting of these two classes (in either order)."""
    run = _find_optimal_run(config, classes)
    if run is None:
        raise ValueError(f'{config.display_name} has no optimal run for {classes}; add the pair to its optimal_runs '
                         f'(it has {list(config.optimal_runs)})')
    return run


def gnn_aucs(config: DatasetConfig, classes: list) -> tuple:
    """The GNN's AUCs per seed on these two classes, in either order; () if it was not run on them."""
    run = _find_optimal_run(config, classes)
    return () if run is None else tuple(run.gnn_aucs)


def classes_tag(config: DatasetConfig, classes: list) -> str:
    """'_<A>_vs_<B>' for datasets with more than two classes, so outputs of different pairs don't overwrite each other."""
    return '' if len(all_classes(config)) == 2 else f'_{classes[0]}_vs_{classes[1]}'


def load_patient_classes(config: DatasetConfig) -> pd.DataFrame:
    """Per patient (Patient_uId index): raw class (patient_class_id) and class name (patient_class), as CISM loads them."""
    return TissueStateDiscriminativeMotifs._load_tissue_state(**tissue_state_kwargs(config))


def load_survival_classes(config: DatasetConfig) -> pd.DataFrame:
    """Per patient: survival days (patient_class_id) and short/long class (patient_class), split as CISM does."""
    if config.survival is None:
        raise ValueError(f'{config.display_name} has no survival-days labels')

    return load_patient_classes(config)
