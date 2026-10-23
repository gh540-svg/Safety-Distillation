#!/bin/bash
# Source only: preserve this setting across SSH sessions and Slurm allocations.
# PWD must be the extracted code release directory. No data or locks are modified.
if [[ -z "${SD_PYTHON:-}" && -f SD_PYTHON.path ]]; then
    export SD_PYTHON="$(<SD_PYTHON.path)"
fi
if [[ -n "${SD_PYTHON:-}" ]]; then
    test -x "$SD_PYTHON" || {
        printf 'Saved/selected SD_PYTHON is not executable: %s\n' "$SD_PYTHON" >&2
        return 1
    }
fi
if [[ -z "${SD_GSM8K_ARROW_DIR:-}" && -f GSM8K_ARROW_DIR.path ]]; then
    export SD_GSM8K_ARROW_DIR="$(<GSM8K_ARROW_DIR.path)"
fi
if [[ -n "${SD_GSM8K_ARROW_DIR:-}" ]]; then
    [[ "$SD_GSM8K_ARROW_DIR" = /* ]] || {
        printf 'SD_GSM8K_ARROW_DIR must be absolute\n' >&2; return 1;
    }
    for sd_split in train test; do
        test -r "$SD_GSM8K_ARROW_DIR/gsm8k-$sd_split.arrow" || {
            printf 'Missing/unreadable GSM8K Arrow file: %s/gsm8k-%s.arrow\n' "$SD_GSM8K_ARROW_DIR" "$sd_split" >&2
            return 1
        }
    done
    printf 'Read-only GSM8K Arrow source: %s\n' "$SD_GSM8K_ARROW_DIR"
    unset sd_split
fi
