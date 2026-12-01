"""Protocol, resume, preparation and simulated MATLAB integration checks."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from analysis.smore_comparison import run_smore_matched_batch as runner
from analysis.smore_comparison import settings
from analysis.smore_comparison.evaluate_smore_matched import (
    evaluate, load_catalog, patient_features,
)
from analysis.smore_comparison.prepare_smore_melanoma_matched import (
    graph_vertices, load_labels, prepare,
)


@pytest.fixture
def cohort(tmp_path):
    """All 38 patient labels and 76 FOVs, with four tiny graph vertices/FOV."""
    records, raw = [], []
    graph = tmp_path / 'graphs'
    graph.mkdir()
    output = tmp_path / 'prepared'
    labels = tmp_path / 'labels.csv'
    labels.write_text(''.join(f'Melanoma{p},{"NN" if p <= 20 else "NP"}\n' for p in range(1, 39)))
    for index in range(76):
        patient = index // 2 + 1
        fov = f'FOV{index+1}'
        label = 'NN' if patient <= 20 else 'NP'
        (graph / f'Patient_{patient}_{fov}.txt').write_text('0 1 0 0\n1 2 0 0\n2 3 0 0\n')
        for node in range(4):
            raw.append({'patient number': patient, 'fov': fov, 'Group': label,
                        'pred_mapped': 'b cell', 'centroid-0': node, 'centroid-1': node+1})
        records.append({'patient': patient, 'class': label, 'fov': fov,
                        'graph_vertices': 4, 'smore_input': f'fovs/{fov}.csv'})
    raw_path = tmp_path / 'cells.csv'
    pd.DataFrame(raw).to_csv(raw_path, index=False)
    prepare(raw_path, graph, labels, output, expected_cells=304)
    return output, graph, labels, raw_path


@pytest.fixture
def fake_matlab(tmp_path):
    """A stdlib-only process that emits the three files MATLAB would write."""
    path = tmp_path / 'fake matlab'
    path.write_text('''#!/usr/bin/env python3
import csv,json,pathlib,sys
call=sys.argv[2].split('run_smore_matched_fov(',1)[1].rsplit(')',1)[0]
a=next(csv.reader([call],quotechar="'",doublequote=True))
input_path,output,source=map(pathlib.Path,a[:3])
p,cap,train,score=map(float,a[3:7])
graph,seed,backend,enrich=a[7],int(a[8]),a[9],a[10]=='true'
fov=input_path.stem;output.mkdir(parents=True,exist_ok=True)
index=int(fov[3:]);word='1-1-1-1' if index <= 40 else '2-2-2-2'
meta=dict(fov=fov,graph_cells=4,sampled_radial_paths=100,path_probability=p,
          max_motifs=int(cap),n_train=int(train),n_score=int(score),graph_mode=graph,
          random_seed=seed,backend=backend,is_enrich=enrich)
row=dict(fov=fov,motif_number=1,log_p_value=-6.907755,p_value=.001,significant=1,
         consensus_cell_types=word,observed_znic_count=10,sampled_radial_paths=100,
         sampled_frequency=.1,path_probability=p,n_train=int(train),n_score=int(score),
         graph_mode=graph,pwm_json='[]')
for suffix,data in [('_metadata.csv',meta),('_motifs.csv',row)]:
 with (output/(fov+suffix)).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=data);writer.writeheader();writer.writerow(data)
(output/(fov+'.mat')).write_bytes(b'Simulated native artifact; not a real MATLAB MAT file')
''')
    path.chmod(0o755)
    return path


def run_args(output, fake_matlab, mode='sampled', backend='gpu', **changes):
    values = dict(mode=mode, backend=backend, output_dir=output,
                  source=output.parent/'upstream', matlab=str(fake_matlab),
                  fov=None, task_id=None, limit=None, all_fovs=True,
                  dry_run=False, timeout=20)
    values.update(changes)
    return Namespace(**values)


def test_modes_change_only_path_sampling():
    sampled = settings.load_settings('sampled').as_dict()
    full = settings.load_settings('full').as_dict()
    differences = {key for key in sampled if sampled[key] != full[key]}
    assert differences == {'mode', 'path_probability'}
    assert sampled['path_probability'] == .1 and full['path_probability'] == 1
    assert settings.load_settings('full').tag('gpu') == 'gdelaunay_p1_n0_train10_score2_gpu_noenrich'
    assert settings.load_settings('sampled').tag('cpu') == 'gdelaunay_p0.1_n0_train10_score2_noenrich'
    with pytest.raises(ValueError):
        settings.load_settings('pilot')


def test_preparation_keeps_first_patient_and_portable_paths(cohort):
    output, _, labels, _ = cohort
    assert load_labels(labels).patient_number.iloc[0] == 1
    manifest = pd.read_csv(output/'cohort_fovs.csv')
    assert len(settings.validate_manifest(manifest)) == 38
    assert manifest.smore_input.map(lambda p: not Path(p).is_absolute()).all()
    cells = pd.read_csv(output/'fovs/FOV1.csv')
    assert cells.Cell_ID.tolist() == [1, 2, 3, 4]
    assert cells.cellType.tolist() == [1, 1, 1, 1]
    assert cells.Centroid_X.tolist() == [0, 1, 2, 3]


def test_preparation_rejects_misaligned_raw_cells(cohort, tmp_path):
    _, graph, labels, raw_path = cohort
    raw = pd.read_csv(raw_path)
    raw.loc[0, 'pred_mapped'] = 'DC'
    raw.to_csv(raw_path, index=False)
    output = tmp_path/'invalid'
    with pytest.raises(ValueError, match='cell-type mismatch'):
        prepare(raw_path, graph, labels, output, expected_cells=304)
    assert not output.exists()


def test_duplicate_patient_labels_are_rejected(cohort):
    _, _, labels, _ = cohort
    labels.write_text(labels.read_text()+'Melanoma1,NN\n')
    with pytest.raises(ValueError, match='unique'):
        load_labels(labels)


def test_invalid_graph_vertex_is_rejected(tmp_path):
    path = tmp_path/'bad.txt'
    path.write_text('-1 2 0 0\n')
    with pytest.raises(ValueError, match='Invalid graph'):
        graph_vertices(path)


@pytest.mark.parametrize('mode', ['sampled', 'full'])
@pytest.mark.parametrize('backend', ['gpu', 'cpu'])
def test_end_to_end_runner_and_evaluator(cohort, fake_matlab, monkeypatch, mode, backend):
    output, _, _, _ = cohort
    monkeypatch.setattr(runner, 'preflight', lambda source, matlab, config: matlab)
    args = run_args(output, fake_matlab, mode=mode, backend=backend)
    runner.run(args)
    config = settings.load_settings(mode)
    folder = output/'runs'/config.tag(backend)
    manifest = pd.read_csv(output/'cohort_fovs.csv')
    status = settings.check_outputs(manifest, folder)
    assert (status.mat & status.catalog & status.metadata).all()
    catalog, denominators = load_catalog(manifest, folder, config, backend)
    features = patient_features(catalog, denominators)
    assert len(features) == 38 and np.allclose(features.frequency, .1)
    summary, folds = evaluate(features, settings.validate_manifest(manifest), (.2,), 30, 5)
    assert summary.auc_equal.iloc[0] == 1 and len(folds) == 38
    provenance = json.loads((folder/'FOV1_run.json').read_text())
    assert provenance['settings']['mode'] == mode
    assert provenance['settings']['smore_commit'] == settings.SMORE_COMMIT
    if backend == 'cpu':
        assert len(provenance['cpu_shims_sha256']) == 3
    main_result = folder/'smore_matched_auc.csv'
    main_result.write_text('main sweep must be preserved\n')
    # CLI evaluation uses the same preset and can run from outside the repository.
    script = Path(runner.__file__).with_name('evaluate_smore_matched.py')
    subprocess.run([sys.executable, str(script), '--mode', mode, '--backend', backend, '--output-dir', str(output),
                    '--thresholds', '.2'], cwd=output.parent, check=True, capture_output=True)
    saved = pd.read_csv(folder/'smore_sensitivity_0.2_auc.csv')
    assert saved.auc_equal.iloc[0] == 1
    assert main_result.read_text() == 'main sweep must be preserved\n'


def test_resume_validates_input_and_settings(cohort, fake_matlab, monkeypatch):
    output, _, _, _ = cohort
    monkeypatch.setattr(runner, 'preflight', lambda source, matlab, config: matlab)
    args = run_args(output, fake_matlab, fov=['FOV1'], all_fovs=False)
    runner.run(args)
    folder = output/'runs'/settings.load_settings('sampled').tag('gpu')
    before = (folder/'FOV1.mat').stat().st_mtime_ns
    runner.run(args)
    assert (folder/'FOV1.mat').stat().st_mtime_ns == before
    input_csv = output/'fovs/FOV1.csv'
    input_csv.write_text(input_csv.read_text()+'\n')
    with pytest.raises(ValueError, match='input changed'):
        runner.run(args)


@pytest.mark.parametrize('field,value', [('backend','cpu'),('is_enrich',True),
                                        ('max_motifs',5),('n_train',50),
                                        ('random_seed',1241),('path_probability',1)])
def test_metadata_mismatch_rejected_even_for_empty_catalog(cohort, fake_matlab, monkeypatch,
                                                          field, value):
    output, _, _, _ = cohort
    monkeypatch.setattr(runner, 'preflight', lambda source, matlab, config: matlab)
    runner.run(run_args(output, fake_matlab, fov=['FOV1'], all_fovs=False))
    config = settings.load_settings('sampled')
    folder = output/'runs'/config.tag('gpu')
    meta = pd.read_csv(folder/'FOV1_metadata.csv')
    meta[field] = value
    meta.to_csv(folder/'FOV1_metadata.csv', index=False)
    pd.DataFrame(columns=settings.CATALOG_COLUMNS).to_csv(folder/'FOV1_motifs.csv', index=False)
    with pytest.raises(ValueError, match=field):
        settings.read_fov_outputs(folder, 'FOV1', config, 'gpu')


def test_dry_run_does_not_require_matlab_or_create_outputs(cohort, fake_matlab, capsys):
    output, _, _, _ = cohort
    args = run_args(output, fake_matlab, fov=['FOV1'], all_fovs=False,
                    dry_run=True, matlab='unavailable matlab')
    runner.run(args)
    printed = capsys.readouterr().out
    assert 'unavailable matlab' in printed and '0.1,0,10,2' in printed
    assert not (output/'runs').exists()


def test_matlab_command_quotes_paths_without_shell(tmp_path):
    args = runner.build_command('matlab', tmp_path/"source's checkout", tmp_path/'cells.csv',
                                tmp_path/'output with spaces', settings.load_settings('full'), 'cpu')
    assert args[:2] == ['matlab', '-batch']
    assert "source''s checkout" in args[2]
    assert "1.0,0,10,2,'delaunay',1240,'cpu',false" in args[2]


def test_preflight_rejects_wrong_or_modified_upstream(tmp_path, monkeypatch):
    source = tmp_path/'upstream'
    (source/'func').mkdir(parents=True)
    for name in ('getZNICIM.mexa64','getBinomLogPvalues.mexa64'):
        (source/'func'/name).write_text('fixture')
    config = settings.load_settings('sampled')
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **kw: 'wrong')
    with pytest.raises(ValueError, match='commit'):
        runner.preflight(source, sys.executable, config)
    def modified(command, **kwargs):
        return settings.SMORE_COMMIT if 'rev-parse' in command else ' M func/mtSmore.m'
    monkeypatch.setattr(runner.subprocess, 'check_output', modified)
    with pytest.raises(ValueError, match='tracked source changes'):
        runner.preflight(source, sys.executable, config)


def test_no_significant_motifs_retains_all_patients():
    manifest = pd.DataFrame({'patient': range(38), 'class': ['NN']*20+['NP']*18})
    catalog = pd.DataFrame(columns=[*settings.CATALOG_COLUMNS,'patient','class'])
    features = patient_features(catalog, pd.DataFrame())
    summary, folds = evaluate(features, manifest, (.2,), 30, 5)
    assert summary.failed_folds.iloc[0] == 38
    assert summary.auc_equal.iloc[0] == .5
    assert not summary.auc_reportable.iloc[0]
    assert len(folds) == 38


def test_incomplete_extraction_withholds_auc(cohort, tmp_path):
    output, _, _, _ = cohort
    script = Path(runner.__file__).with_name('evaluate_smore_matched.py')
    result = subprocess.run([sys.executable, str(script), '--mode', 'full',
                             '--output-dir', str(output)], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode != 0 and 'AUC withheld' in result.stderr
    assert not (output/'runs').exists()


def test_preflight_requires_compiled_extensions(tmp_path, monkeypatch):
    source = tmp_path/'upstream'
    for name in ('mtSmore.m','graph/URPEN.m','scoreWords.m','seedEnrichsCount.m'):
        path = source/'func'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    def clean(command, **kwargs):
        return settings.SMORE_COMMIT if 'rev-parse' in command else ''
    monkeypatch.setattr(runner.subprocess, 'check_output', clean)
    with pytest.raises(ValueError, match='compile'):
        runner.preflight(source, sys.executable, settings.load_settings('full'))
    for name in ('getZNICIM.mexa64','getBinomLogPvalues.mexa64'):
        (source/'func'/name).write_text('fixture')
    assert runner.preflight(source, sys.executable, settings.load_settings('full')) == sys.executable


def test_matlab_failure_is_logged_without_marking_complete(cohort, fake_matlab, monkeypatch):
    output, _, _, _ = cohort
    fake_matlab.write_text('#!/usr/bin/env python3\nprint("native fixture failure")\nraise SystemExit(2)\n')
    monkeypatch.setattr(runner, 'preflight', lambda source, matlab, config: matlab)
    args = run_args(output, fake_matlab, fov=['FOV1'], all_fovs=False)
    with pytest.raises(RuntimeError, match='inspect'):
        runner.run(args)
    tag = settings.load_settings('sampled').tag('gpu')
    assert 'native fixture failure' in (output/'logs'/tag/'FOV1.log').read_text()
    assert not (output/'runs'/tag/'FOV1_run.json').exists()
