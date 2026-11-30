# Reproduce the study

All commands run from the repository root and use [uv](https://docs.astral.sh/uv/).

## Check the numbers without running any model

The raw model outputs are in `results/`. To recompute the numbers from them, first rebuild the dataset files,
which hold the labels:

```bash
uv run python src/download.py && uv run python src/download_sources.py && uv run python src/download_halubench.py
```

```bash
uv run python src/build_datasets.py
```

The build is seeded, so it produces the same items the results refer to: the 2,380 in the main study and the
1,980 extra HaluBench items.

To rebuild every file in `analysis/`, run:

```bash
uv run python src/verify_labels.py && uv run python src/analyze.py && uv run python src/followup.py && uv run python src/followup_new_runs.py && uv run python src/error_overlap.py && uv run python src/error_patterns.py && uv run python src/significance.py && uv run python src/llm_repeats.py && uv run python src/halubench_extra.py
```

To run the second, independent implementation, run:

```bash
for script in analysis/independent_check*.py; do uv run python "$script"; done
```

To redraw the charts, run:

```bash
uv run python src/build_figures.py figures
```

## Rerun the models

Each run is a [Phoenix](https://github.com/Arize-ai/phoenix) experiment, so you need a Phoenix server. Set
`PHOENIX_BASE_URL` to its address, for example `http://localhost:6006`.

Set the API keys for the models you run:

| Model argument | Environment variable |
| --- | --- |
| `jev` | `TYPESAFE_API_KEY` |
| `luna`, `sol-6.1`, `luna-llm`, `luna-llm-none` | `OPENAI_API_KEY` |
| `opus-5.5` | `ANTHROPIC_API_KEY` |
| `gemini` | `GOOGLE_GENERATIVE_AI_API_KEY` |

A finished run replays from `results/` without calling the model. To call the model again, delete or rename that
run's file in `results/` first.

To run one model on one dataset (`proofwriter`, `judgebench`, `halubench`, or `halubench-extra`), run:

```bash
uv run python src/run_experiment.py proofwriter jev
```

The options are:

- `--tag=-rep2` repeats a run under a new name.
- `--drop-in` sends the prompt the way an LLM-judge library does: the whole prompt as input, a generic question,
  and labels without descriptions.
- `--variant reversed` lists option B before option A. `--variant xy` renames A and B to X and Y. Both apply to
  JudgeBench only.
- `--label-only` asks an LLM for the label with no self-reported confidence. Add `--tag=1` to `--tag=5` to name
  each repeat.
- `--limit N` runs the first N items.

To run a decision model through every experiment in the study and rebuild the analysis, run:

```bash
./run_decision_model.sh jev
```

To run an LLM once with a self-reported confidence and five times with the label only, run:

```bash
./run_llm_repeats.sh sol-6.1
```

The LLM arguments are `opus-5.5`, `sol-6.1`, `luna-llm` (gpt-6-luna as a text model at high reasoning effort), and
`luna-llm-none` (the same model with reasoning off). The script skips any run whose results file is complete.

## Add another decision model

Add a runner to `src/models.py` that returns a label and a probability for each label, and register it in
`RUNNERS`. The analysis scripts pick up any run they find in `results/`. The `gemini` runner shows the shape.
