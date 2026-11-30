#!/bin/sh
# Runs one decision model through every experiment in the study, then rebuilds the analysis.
# Usage: ./run_decision_model.sh gemini, with the model API keys in the environment.
set -e
model="${1:?usage: run_decision_model.sh MODEL (jev, luna, or gemini)}"
mkdir -p logs

echo "Checking that $model answers one item..."
uv run python src/models.py proofwriter "$model" 1

for dataset in proofwriter judgebench halubench halubench-extra; do
  uv run python src/run_experiment.py "$dataset" "$model" > "logs/$dataset-$model.log" 2>&1
done
for dataset in proofwriter judgebench; do
  uv run python src/run_experiment.py "$dataset" "$model" --tag=-rep2 > "logs/$dataset-$model-rep2.log" 2>&1
  uv run python src/run_experiment.py "$dataset" "$model" --drop-in > "logs/$dataset-$model-dropin.log" 2>&1
done
for variant in reversed xy; do
  uv run python src/run_experiment.py judgebench "$model" --variant "$variant" > "logs/judgebench-$model-$variant.log" 2>&1
done

uv run python src/analyze.py > /dev/null
uv run python src/followup.py > /dev/null
uv run python src/followup_new_runs.py > /dev/null
uv run python src/error_overlap.py > /dev/null
uv run python src/error_patterns.py > /dev/null
uv run python src/significance.py > /dev/null
uv run python src/llm_repeats.py > /dev/null
uv run python src/halubench_extra.py > /dev/null
echo "Done. Results are in analysis/summary.json, analysis/followup.json, and analysis/followup_new_runs.json."
