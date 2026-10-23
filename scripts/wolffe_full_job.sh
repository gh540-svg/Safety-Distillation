#!/bin/bash -l
# One allocated GPU per process; never run this directly on the login node.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${FULL_ROOT:?Export FULL_ROOT before submission}"
: "${FULL_ACTION:?Expected smoke, gate, or run}"
cd "${SLURM_SUBMIT_DIR:?}"
test "$(id -un)" = 22173342
module purge
module load anaconda/conda3
export HF_HOME="${SD_HF_HOME:-$HOME/experiments/EvoStrategy/ES DGRPO/.hf}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
source scripts/wolffe_data_env.sh
PY="${SD_PYTHON:-$HOME/conda-envs/esdgrpo310/bin/python}"
test -x "$PY"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
case "$FULL_ACTION" in
    smoke|gate)
        "$PY" -u scripts/run_qwen3_full.py "$FULL_ACTION" --root "$FULL_ROOT"
        ;;
    run)
        : "${SLURM_ARRAY_TASK_ID:?Matrix jobs must be submitted as an array}"
        "$PY" -u scripts/run_qwen3_full.py run --root "$FULL_ROOT" --task-index "$SLURM_ARRAY_TASK_ID"
        ;;
    *) printf 'Unknown FULL_ACTION: %s\n' "$FULL_ACTION" >&2; exit 2 ;;
esac
