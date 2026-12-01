#!/bin/bash
# GraphSAGE baseline, one seed per array task (seeds 0-4, as for the glioma GNN AUCs in figures/helpers/datasets.py).
#   sbatch --export=ALL,GNN_DATASET=seaad_adnc baselines/GNN/gnn_runner.sbatch
# Submit from the repo root. Log: baselines/GNN/logs/gnn-<job>_<seed>.out (the first line names the dataset);
# results: baselines/GNN/experiments/<dataset>/runs/model_training/GraphSAGEModel/.

#SBATCH --partition main
#SBATCH --time 1-00:00:00
#SBATCH --job-name gnn_baseline
#SBATCH --output baselines/GNN/logs/gnn-%A_%a.out
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --array=0-4

module load anaconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gnn_env

set -euo pipefail

GNN_DATASET="${GNN_DATASET:-seaad_adnc}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"

cd "${SLURM_SUBMIT_DIR}/baselines/GNN"
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"
# set_seed() checks this against --seed; hash randomization is fixed when Python starts
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

echo "dataset=${GNN_DATASET} seed=${SEED}"
python model_training.py --dataset "${GNN_DATASET}" --seed "${SEED}"
