#!/bin/bash -l
# Invoke as: bash -l scripts/wolffe_start_full.sh smoke|full|status
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test "$(id -un)" = 22173342
ACTION="${1:-smoke}"
case "$ACTION" in smoke|full|status) ;; *) printf 'Expected smoke|full|status\n' >&2; exit 2 ;; esac
module purge
module load anaconda/conda3
source scripts/wolffe_data_env.sh
export SD_PYTHON="${SD_PYTHON:-$HOME/conda-envs/esdgrpo310/bin/python}"
export SD_HF_HOME="${SD_HF_HOME:-$HOME/experiments/EvoStrategy/ES DGRPO/.hf}"
export HF_HOME="$SD_HF_HOME"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
test -x "$SD_PYTHON"
if [[ -n "${FULL_ROOT:-}" ]]; then
    : # An explicit root always takes precedence; never change a saved experiment.
elif [[ -f FULL_ROOT.path ]]; then
    FULL_ROOT="$(<FULL_ROOT.path)"
elif [[ "$ACTION" == smoke ]]; then
    FULL_ROOT="$PWD/runs/full4b_$(date -u +%Y%m%d_%H%M%S)_$$"
    (set -o noclobber; printf '%s\n' "$FULL_ROOT" > FULL_ROOT.path)
else
    printf 'No saved experiment root; run smoke first.\n' >&2
    exit 1
fi
export FULL_ROOT
printf 'Experiment root: %s\n' "$FULL_ROOT"
if [[ "$ACTION" == status ]]; then
    squeue -u 22173342
    "$SD_PYTHON" scripts/run_qwen3_full.py summary --root "$FULL_ROOT"
elif [[ "$ACTION" == smoke ]]; then
    if [[ "${SD_SKIP_DOWNLOAD:-0}" != 1 ]]; then
        env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE \
            "$SD_PYTHON" scripts/run_qwen3_full.py download
    fi
    # CPU-only: catch serialization/optimizer errors before allocating a GPU.
    "$SD_PYTHON" -u scripts/run_qwen3_full.py config-check
    "$SD_PYTHON" scripts/run_qwen3_full.py plan
    bash scripts/wolffe_submit_full.sh smoke
else
    cat "$FULL_ROOT/smoke_success.json"
    bash scripts/wolffe_submit_full.sh full
fi
