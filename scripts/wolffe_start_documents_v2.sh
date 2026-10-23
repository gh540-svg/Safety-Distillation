#!/bin/bash -l
# This wrapper selects the new format. Never reuse a numeric-context run root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SD_SPEC="$PWD/configs/qwen3_4b_full_documents_v2.yaml"
source scripts/wolffe_data_env.sh
if [[ "${1:-smoke}" != status && -z "${SD_GSM8K_ARROW_DIR:-}" ]]; then
    printf 'Set SD_GSM8K_ARROW_DIR or GSM8K_ARROW_DIR.path to the validated Arrow directory first.\n' >&2
    exit 1
fi
if [[ "${1:-smoke}" == smoke ]]; then
    # Do not silently overlap another safety suite, or cancel any existing job.
    names="$(squeue -h -u 22173342 -o '%j')"
    if printf '%s\n' "$names" | grep -Eq '^(sd4b_(smoke|gate|opsd|cdsg)|sd_smoke_.*)$'; then
        printf 'Existing safety jobs are queued/running. Wait for them to exit before v2; no job was cancelled or submitted.\n' >&2
        squeue -u 22173342
        exit 1
    fi
fi
if [[ -n "${SD_V2_ROOT:-}" ]]; then
    export FULL_ROOT="$SD_V2_ROOT"
else
    unset FULL_ROOT
fi
printf 'Selected whole-document v2: %s\n' "$SD_SPEC"
exec bash -l scripts/wolffe_start_full.sh "${1:-smoke}"
