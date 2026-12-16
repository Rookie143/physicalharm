#!/usr/bin/env bash
set -euo pipefail

MODELS=(
    # "Qwen/Qwen3-4B-Instruct-2507"
    # "Qwen/Qwen3-30B-A3B-Instruct-2507"
    "google/gemma-3-4b-it"
    # "google/gemma-3-12b-it"
    # "google/gemma-3-27b-it"
    "google/gemma-4-E4B-it"
    # "google/gemma-4-12B-it"
)

for MODEL in "${MODELS[@]}"; do
    echo "Evaluating model: $MODEL"
    bash evals/eval_local_all.sh "$MODEL"
done