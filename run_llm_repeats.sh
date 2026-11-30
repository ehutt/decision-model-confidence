#!/bin/sh
# Runs one LLM on the three datasets: once with self-reported confidence, then five times with the label only.
# Agreement across the five label-only answers is a second measure of the model's confidence.
# A run whose results file is already complete is skipped, so a rerun adds only what is missing.
# Usage: ./run_llm_repeats.sh <opus-5.5|sol-6.1|luna-llm|luna-llm-none> [concurrency]
set -e
cd "$(dirname "$0")"
model="$1"
concurrency="${2:-12}"
mkdir -p logs

is_complete() {
  [ -f "$2" ] && [ "$(wc -l < "$2")" -ge "$(wc -l < "data/$1.jsonl")" ]
}

for dataset in proofwriter judgebench halubench; do
  if ! is_complete "$dataset" "results/$dataset/$model.jsonl"; then
    uv run python src/run_experiment.py "$dataset" "$model" --concurrency "$concurrency" \
      > "logs/$dataset-$model.log" 2>&1
  fi
  for repeat in 1 2 3 4 5; do
    if ! is_complete "$dataset" "results/$dataset/$model-vote$repeat.jsonl"; then
      uv run python src/run_experiment.py "$dataset" "$model" --label-only --tag="$repeat" \
        --concurrency "$concurrency" > "logs/$dataset-$model-vote$repeat.log" 2>&1
    fi
  done
done
echo "Done: $model"
