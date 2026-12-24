#!/usr/bin/env bash
set -euo pipefail

dataset_repo="${1:-${DATASET_REPO:-}}"
if [[ -z "$dataset_repo" ]]; then
    echo "Usage: bash download_datasets.sh <dataset-repository-id>" >&2
    echo "Alternatively, set DATASET_REPO to the dataset repository ID." >&2
    exit 2
fi

hf download "$dataset_repo" --repo-type dataset --local-dir ./datasets
