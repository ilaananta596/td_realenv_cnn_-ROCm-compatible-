#!/usr/bin/env bash
#SBATCH --job-name=td_realenv_cnn
#SBATCH --output=td_realenv_cnn_%j.log
#SBATCH --error=td_realenv_cnn_%j.err
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}}"
cd "$PROJECT_DIR"

GPUS="${GPUS:-3}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-32G}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/data/$USER/td_realenv_cnn_runs}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-td_gs_atari}"
PYTHON_BIN_WAS_SET="${PYTHON_BIN+x}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-run_full_pipeline_no_grid.sh}"

if [[ "$PIPELINE_SCRIPT" != /* ]]; then
    PIPELINE_SCRIPT="$PROJECT_DIR/$PIPELINE_SCRIPT"
fi

if [[ ! -f "$PIPELINE_SCRIPT" ]]; then
    echo "ERROR: Pipeline script not found: $PIPELINE_SCRIPT" >&2
    echo "Submit with an absolute path or keep the pipeline script in: $PROJECT_DIR" >&2
    exit 1
fi

echo "Job id: ${SLURM_JOB_ID:-unknown}"
echo "Working directory: $PROJECT_DIR"
echo "Output root: $OUTPUT_ROOT"
echo "Requested GPUs: $GPUS"
echo "Requested CPUs per task: $CPUS_PER_TASK"
echo "Requested memory: $MEMORY"
echo "Requested time: $TIME_LIMIT"
echo "Conda env: $CONDA_ENV_NAME"
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    echo "Allocated CPUs per task (SLURM): ${SLURM_CPUS_PER_TASK}"
fi
if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then
    echo "Allocated memory per node (SLURM): ${SLURM_MEM_PER_NODE}"
fi
echo "Note: change the actual GPU allocation with sbatch --gres=gpu:<N> if needed."

if command -v module >/dev/null 2>&1; then
    module load python/3.11 || true
    module load rocm/6.2.4 || true
fi

if [[ -z "$PYTHON_BIN_WAS_SET" ]]; then
    if [[ -f "/apps/software/miniconda3/etc/profile.d/conda.sh" ]]; then
        # RBCCPS exposes conda from the shared software tree.
        source "/apps/software/miniconda3/etc/profile.d/conda.sh"
    elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    fi

    if command -v conda >/dev/null 2>&1; then
        conda activate "$CONDA_ENV_NAME"
        PYTHON_BIN="$(command -v python)"
    fi
fi

export OUTPUT_ROOT
export PYTHON_BIN
export HEATMAP_SEED="${HEATMAP_SEED:-1}"

if [[ "$(basename "$PIPELINE_SCRIPT")" == "run_full_pipeline.sh" ]]; then
    "$PYTHON_BIN" main.py train --output-dir "$OUTPUT_ROOT/run_${SLURM_JOB_ID:-manual}" --grid-search --device "$DEVICE"
    "$PYTHON_BIN" main.py bars --run-summary-csv "$OUTPUT_ROOT/run_${SLURM_JOB_ID:-manual}/run_summary.csv" --output-dir "$OUTPUT_ROOT/run_${SLURM_JOB_ID:-manual}"
    "$PYTHON_BIN" main.py heatmaps --run-summary-csv "$OUTPUT_ROOT/run_${SLURM_JOB_ID:-manual}/run_summary.csv" --output-dir "$OUTPUT_ROOT/run_${SLURM_JOB_ID:-manual}" --seed "$HEATMAP_SEED" --device "$DEVICE"
else
    bash "$PIPELINE_SCRIPT"
fi