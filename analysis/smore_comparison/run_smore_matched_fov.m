function run_smore_matched_fov(input_csv, output_dir, smore_root, path_probability, max_motifs, n_train, n_score, graph_mode, random_seed, backend, is_enrich)
% Run the published sampled/full protocol using an unchanged upstream checkout.

if nargin < 4
    path_probability = 1;
end
if nargin < 5
    max_motifs = 0;
end
if nargin < 6
    n_train = 10;
end
if nargin < 7
    n_score = 2;
end
if nargin < 8
    graph_mode = 'delaunay';
end
if nargin < 9
    random_seed = 1240;
end
if nargin < 10
    backend = 'gpu';
end
if nargin < 11
    is_enrich = false;
end
if ~ismember(path_probability, [0.1, 1])
    error('SMORE:BadProbability', 'Choose 0.1 (sampled) or 1 (full)');
end
if max_motifs ~= 0 || n_train ~= 10 || n_score ~= 2 || is_enrich
    error('SMORE:BadProtocol', 'Published protocol: uncapped, train=10, score=2, enrichment=false');
end
if ~strcmpi(graph_mode, 'delaunay')
    error('SMORE:BadGraphMode', 'Published protocol requires a Delaunay graph');
end
previous_path = path;
restore_path = onCleanup(@() path(previous_path));
shim_dir = fullfile(fileparts(mfilename('fullpath')), 'smore_matlab_shims');
if any(strcmp(strsplit(path, pathsep), shim_dir))
    rmpath(shim_dir);
end
clear URPEN scoreWords seedEnrichsCount;
addpath(genpath(fullfile(smore_root, 'func')));
if strcmpi(backend, 'gpu')
    gpu = gpuDevice();
    fprintf('Using GPU: %s\n', gpu.Name);
    if isempty(gcp('nocreate'))
        parpool('local', 4);
    end
elseif strcmpi(backend, 'cpu')
    addpath(shim_dir, '-begin');
else
    error('SMORE:BadBackend', 'Backend must be cpu or gpu');
end
fprintf('URPEN: %s\nscoreWords: %s\nseedEnrichsCount: %s\n', ...
    which('URPEN'), which('scoreWords'), which('seedEnrichsCount'));
if ~isfolder(output_dir)
    mkdir(output_dir);
end
[~, fov] = fileparts(input_csv);
output_mat = fullfile(output_dir, strcat(fov, '.mat'));
output_csv = fullfile(output_dir, strcat(fov, '_motifs.csv'));
output_meta = fullfile(output_dir, strcat(fov, '_metadata.csv'));

cg.isJClusterID = false;
cg.isNoiseCTS = true;
cg.plotGraph = false;
cg.isUniformWeight = true;
cg.isRandom = false;
cg.randCoords = false;
cg.gMode = graph_mode;
cg.nNeighs = 6;
cg.rEps = 100;
cg.rEpsilon = 0;
cg.xyNoiseStd = 0;
cg.ND = 0;
cg.SIDSel = [];
cg.cellTypeName = 'cellType';
cg.iSelROI = false;
cg.xyLTh = [0, 0];
cg.xyHTh = [inf, inf];
cg.isDiscardCellType = false;
cg.isTileSIDs = false;

[G, graph_struct, ~, cell_types, ~, ~, ~] = creatAGraph(input_csv, cg);
if numnodes(G) < 4
    error('SMORE:TooFewCells', '%s has fewer than four graph cells', fov);
end

rng(random_seed);
opts.pdv = [1, repmat(path_probability^(1/3), 1, 3)];
opts.k = 4;
opts.isChRadial = true;
opts.disObvs = false;
opts.cPTypes = G.Nodes.label(:, 1);
[paths, ~, sections, weights] = URPEN(graph_struct, opts);
if isempty(paths)
    error('SMORE:NoPaths', 'No radial paths sampled for %s', fov);
end
cell_types_primary = G.Nodes.label(:, 1);

shuffle.fixedTypes = 0;
shuffle.xyCoordinates = G.Nodes.Coordinates;
shuffle.nearNeighs = [];
shuffle.partitionInd = [];
shuffle.fixedNodes = [];
shuffle.shuffleMode = 'shuffle';
shuffle.rEpsilon = 0;
shuffle.isSectShuffle = true;
shuffle.numClusters = 1;
shuffle.cSections = G.Nodes.label(:, 2).';
shuffle.numShuffle = 1;
rng(random_seed + 521);
cell_types_control = getShuffleTypes(cell_types_primary.', shuffle);

gen.hFrac = 0;
gen.mkvOrder = 0;
gen.rvp = true;
gen.isSectHold = true;
gen.isHExclsv = true;
gen.numNodes = numel(cell_types_primary);
gen.disObvs = false;
gen.numGRs = 1;
[positive, ~, positive_types, positive_weights] = generateSeqs( ...
    paths, weights, sections, cell_types_primary.', gen);
[~, ~, negative_types, negative_weights] = generateSeqs( ...
    paths, weights, sections, cell_types_control, gen);

alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';
alphabet = alphabet(1:numel(cell_types));
rng(random_seed + 521);
[motifs, stop_reason] = mtSmore( ...
    cPTypes=positive_types, cNTypes=negative_types, ...
    cPHTypes=cell_types_primary, cNHTypes=cell_types_control(:), ...
    pSeq=positive, posWeight=positive_weights, negWeight=negative_weights, ...
    rvp=true, mkvOrder=0, wMin=4, wMax=4, ...
    nmotifs=max_motifs, threshold=0.05, patience=3, ...
    alphabet=alphabet, fixedTypes=0, shConfig=shuffle, ...
    shuffleMode='shuffle', nRefIter=20, gTrainNum=n_train, ...
    isEnrich=is_enrich, scIterMax=n_score, NREF=4, NEVAL=25, ...
    cellTypesStr=string(cell_types));

temporary_mat = strcat(tempname(output_dir), '.mat');
temporary_csv = strcat(tempname(output_dir), '.csv');
temporary_meta = strcat(tempname(output_dir), '.csv');
cleanup = onCleanup(@() cleanup_temporary({temporary_mat, temporary_csv, temporary_meta}));
save(temporary_mat, 'motifs', 'cell_types', 'stop_reason', 'input_csv', ...
    'smore_root', 'path_probability', 'max_motifs', 'n_train', 'n_score', ...
    'graph_mode', 'random_seed', 'backend', 'is_enrich', '-v7.3');
rows = cell(numel(motifs), 14);
for idx = 1:numel(motifs)
    motif = motifs{idx};
    consensus = strjoin(string(cell_types(motif.cSeed)), '-');
    observed_count = sum(motif.pnsCPV(:, 1));
    rows(idx, :) = {string(fov), idx, motif.testPvalue, ...
        exp(motif.testPvalue), motif.testPvalue < log(0.05), ...
        consensus, observed_count, numel(paths), ...
        observed_count / numel(paths), path_probability, ...
        n_train, n_score, string(graph_mode), jsonencode(motif.PWM)};
end
catalog = cell2table(rows, 'VariableNames', ...
    {'fov', 'motif_number', 'log_p_value', 'p_value', 'significant', ...
     'consensus_cell_types', 'observed_znic_count', 'sampled_radial_paths', ...
     'sampled_frequency', 'path_probability', 'n_train', 'n_score', ...
     'graph_mode', 'pwm_json'});
writetable(catalog, temporary_csv);
metadata = table(string(fov), numnodes(G), numel(paths), ...
    path_probability, max_motifs, n_train, n_score, string(graph_mode), ...
    random_seed, string(backend), is_enrich, ...
    'VariableNames', {'fov', 'graph_cells', 'sampled_radial_paths', ...
    'path_probability', 'max_motifs', 'n_train', 'n_score', 'graph_mode', ...
    'random_seed', 'backend', 'is_enrich'});
writetable(metadata, temporary_meta);
movefile(temporary_mat, output_mat, 'f');
movefile(temporary_csv, output_csv, 'f');
movefile(temporary_meta, output_meta, 'f');
fprintf('%s: %d radial paths, %d output motifs, %d significant\n', ...
    fov, numel(paths), numel(motifs), sum(catalog.significant));
end


function cleanup_temporary(files)
for index = 1:numel(files)
    if isfile(files{index})
        delete(files{index});
    end
end
end
