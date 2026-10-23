#!/bin/bash
# Run this lightweight submission helper in the REMOTE Bash shell, not PowerShell.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test "$(id -un)" = 22173342
ACTION="${1:-smoke}"
export FULL_ROOT="${FULL_ROOT:?Choose and export a fresh FULL_ROOT first; retain it for resuming}"
[[ "$FULL_ROOT" = /* ]] || { printf 'FULL_ROOT must be absolute\n' >&2; exit 1; }
PARTITION="${SD_PARTITION:-hopper140}"
mkdir -p "$FULL_ROOT/slurm" "$FULL_ROOT/receipts"
common=(--parsable --partition="$PARTITION" --nodes=1 --ntasks=1 --gres=gpu:1
        --cpus-per-task=4 --mem=30G --chdir="$PWD" --export=ALL)
# 30G = 30720 MiB, below this cluster's 32000 MiB host RAM; do NOT request 32G.
stamp="$(date -u +%Y%m%dT%H%M%S)_$$"
record_submission() {
    local receipt="$1" reply="$2" job
    job="${reply%%;*}"
    [[ "$job" =~ ^[0-9]+$ ]] || { printf 'Invalid sbatch response: %s\n' "$reply" >&2; exit 1; }
    printf '%s\t%s\t%s\t%s\n' "$job" "$ACTION" "$FULL_ROOT" "$PWD" > "$receipt"
    printf 'Submitted job %s; receipt: %s\n' "$job" "$receipt"
}
case "$ACTION" in
    smoke)
        reply="$(FULL_ACTION=smoke sbatch "${common[@]}" --job-name=sd4b_smoke --time=04:00:00 \
            --output="$FULL_ROOT/slurm/smoke_%j.out" --error="$FULL_ROOT/slurm/smoke_%j.err" \
            scripts/wolffe_full_job.sh)"
        record_submission "$FULL_ROOT/receipts/smoke_$stamp.tsv" "$reply"
        ;;
    full)
        test -f "$FULL_ROOT/smoke_success.json" || {
            printf 'First wait for smoke_success.json. Full jobs have NOT been submitted.\n' >&2; exit 1;
        }
        # Prevent an accidental duplicate launch against the same mutable checkpoints.
        lock="$FULL_ROOT/.submission_lock"
        mkdir "$lock" || { printf 'Another submission helper owns %s\n' "$lock" >&2; exit 1; }
        trap 'rmdir "$lock"' EXIT
        if [[ -f "$FULL_ROOT/latest_job_ids.tsv" ]]; then
            while IFS=$'\t' read -r prior label; do
                active="$(squeue -h -j "$prior" -o '%i' 2>/dev/null || true)"
                [[ -z "$active" ]] || {
                    printf 'Previous %s job %s is still queued/running. No duplicate submission.\n' "$label" "$prior" >&2; exit 1;
                }
            done < "$FULL_ROOT/latest_job_ids.tsv"
        fi
        # Submit OPSD first, then CDSG only after every OPSD arm succeeds.
        gate_reply="$(FULL_ACTION=gate sbatch "${common[@]}" --job-name=sd4b_gate --time=12:00:00 \
            --output="$FULL_ROOT/slurm/gate_%j.out" --error="$FULL_ROOT/slurm/gate_%j.err" \
            scripts/wolffe_full_job.sh)"
        record_submission "$FULL_ROOT/receipts/gate_$stamp.tsv" "$gate_reply"
        gate_job="${gate_reply%%;*}"
        printf '%s\tgate\n' "$gate_job" > "$FULL_ROOT/latest_job_ids.tsv"
        opsd_reply="$(FULL_ACTION=run sbatch "${common[@]}" --job-name=sd4b_opsd --time=7-00:00:00 \
            --array=0-6%1 --dependency="afterok:$gate_job" \
            --output="$FULL_ROOT/slurm/opsd_%A_%a.out" --error="$FULL_ROOT/slurm/opsd_%A_%a.err" \
            scripts/wolffe_full_job.sh)"
        record_submission "$FULL_ROOT/receipts/opsd_$stamp.tsv" "$opsd_reply"
        opsd_job="${opsd_reply%%;*}"
        printf '%s\topsd\n' "$opsd_job" >> "$FULL_ROOT/latest_job_ids.tsv"
        cdsg_reply="$(FULL_ACTION=run sbatch "${common[@]}" --job-name=sd4b_cdsg --time=7-00:00:00 \
            --array=7-13%1 --dependency="afterok:$opsd_job" \
            --output="$FULL_ROOT/slurm/cdsg_%A_%a.out" --error="$FULL_ROOT/slurm/cdsg_%A_%a.err" \
            scripts/wolffe_full_job.sh)"
        record_submission "$FULL_ROOT/receipts/cdsg_$stamp.tsv" "$cdsg_reply"
        printf '%s\tcdsg\n' "${cdsg_reply%%;*}" >> "$FULL_ROOT/latest_job_ids.tsv"
        ;;
    *) printf 'Usage: bash scripts/wolffe_submit_full.sh smoke|full\n' >&2; exit 2 ;;
esac
squeue -u 22173342
