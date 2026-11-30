"""Tests whether a larger HaluBench sample can rank the decision models. Writes analysis/halubench_extra.json.

The first 600 items produced the hypotheses, so the 1,980 new items are the confirmatory sample. The plan in
analysis/halubench_extra_plan.md fixes the tests before any model answered the new items.
"""

import itertools
import json
import pathlib
from typing import Any

import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from followup import expected_calibration_error
from followup_new_runs import load_run
from significance import fisher, holm, wilson

SAMPLES = {"first": "halubench", "new": "halubench-extra"}
DECISION_MODELS = ["jev", "luna", "gemini"]
FRONTIER_MODELS = ["opus-5.5", "sol-6.1"]
CONFIDENT = 0.95
OUT = pathlib.Path("analysis")


def load_sample(sample: str) -> pd.DataFrame:
    """Returns one row per item with each model's correctness and confidence. A failed call leaves both empty."""
    dataset = SAMPLES[sample]
    frame = None
    for model in DECISION_MODELS + FRONTIER_MODELS:
        run = load_run(dataset, model).set_index("id")
        if frame is None:
            frame = pd.DataFrame({"sample": sample, "source": run["source"], "expected": run["expected"]})
        answered = run["error"].isna()
        frame[f"{model}_correct"] = run["correct"].where(answered)
        frame[f"{model}_confidence"] = run["confidence"].where(answered)
    assert frame is not None
    frame["trusted"] = frame["opus-5.5_correct"].eq(True) & frame["sol-6.1_correct"].eq(True)
    return frame


def wrong_of_confident(frame: pd.DataFrame, model: str) -> tuple[int, int]:
    confident = frame[frame[f"{model}_confidence"] >= CONFIDENT]
    return int(confident[f"{model}_correct"].eq(False).sum()), len(confident)


def summarize(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    answered = frame[frame[f"{model}_correct"].notna()]
    correct = answered[f"{model}_correct"].astype(bool).to_numpy()
    confidence = answered[f"{model}_confidence"].astype(float).to_numpy()
    counts = wrong_of_confident(answered, model)
    return {
        "n": len(answered),
        "accuracy": round(float(correct.mean()), 4),
        "wrong_at_0.95_or_higher": list(counts),
        "wrong_at_0.95_or_higher_ci95": wilson(counts),
        "calibration_error": round(float(expected_calibration_error(confidence, correct)), 4),
        "auroc": round(float(roc_auc_score(correct, confidence)), 4) if 0 < correct.sum() < len(correct) else None,
    }


def pairwise_confident_errors(frame: pd.DataFrame, models: list[str]) -> dict[str, Any]:
    tests = {}
    for first, second in itertools.combinations(models, 2):
        counts = wrong_of_confident(frame, first), wrong_of_confident(frame, second)
        tests[f"{first} vs {second}"] = {
            first: list(counts[0]),
            second: list(counts[1]),
            "p_fisher": fisher(first=counts[0], second=counts[1]),
        }
    adjusted = holm({name: test["p_fisher"] for name, test in tests.items()})
    for name, test in tests.items():
        test["p_holm"] = adjusted[name]
    return tests


def drop_against_other_sources(frame: pd.DataFrame, models: list[str]) -> dict[str, Any]:
    tests = {}
    for model in models:
        on_drop = wrong_of_confident(frame[frame["source"] == "DROP"], model)
        elsewhere = wrong_of_confident(frame[frame["source"] != "DROP"], model)
        tests[model] = {
            "drop": list(on_drop),
            "other": list(elsewhere),
            "p_fisher": fisher(first=on_drop, second=elsewhere),
        }
    adjusted = holm({name: test["p_fisher"] for name, test in tests.items()})
    for name, test in tests.items():
        test["p_holm"] = adjusted[name]
    return tests


def pairwise_accuracy(frame: pd.DataFrame, models: list[str]) -> dict[str, Any]:
    tests = {}
    for first, second in itertools.combinations(models, 2):
        both = frame[[f"{first}_correct", f"{second}_correct"]].dropna().astype(bool)
        only_first = int((both[f"{first}_correct"] & ~both[f"{second}_correct"]).sum())
        only_second = int((~both[f"{first}_correct"] & both[f"{second}_correct"]).sum())
        tests[f"{first} vs {second}"] = {
            f"only_{first}_correct": only_first,
            f"only_{second}_correct": only_second,
            "p_mcnemar": float(stats.binomtest(only_first, only_first + only_second).pvalue),
        }
    return tests


def describe(frame: pd.DataFrame, models: list[str]) -> dict[str, Any]:
    trusted = frame[frame["trusted"]]
    return {
        "num_items": len(frame),
        "num_trusted": len(trusted),
        "num_both_frontier_models_reject_label": int(
            (frame["opus-5.5_correct"].eq(False) & frame["sol-6.1_correct"].eq(False)).sum()
        ),
        "all_labels": {model: summarize(frame, model) for model in models + FRONTIER_MODELS},
        "trusted_labels": {model: summarize(trusted, model) for model in models},
        "trusted_labels_by_source": {
            model: {source: list(wrong_of_confident(group, model)) for source, group in trusted.groupby("source")}
            for model in models
        },
        "confident_errors_on_trusted_labels": pairwise_confident_errors(trusted, models),
        "confident_errors_on_all_labels": pairwise_confident_errors(frame, models),
        "drop_against_other_sources_on_trusted_labels": drop_against_other_sources(trusted, models),
        "accuracy": pairwise_accuracy(frame, models),
    }


def main() -> None:
    models = [
        model
        for model in DECISION_MODELS
        if all(pathlib.Path(f"results/{dataset}/{model}.jsonl").exists() for dataset in SAMPLES.values())
    ]
    samples = {sample: load_sample(sample) for sample in SAMPLES}
    summary = {
        "confident_threshold": CONFIDENT,
        "new_items_confirmatory": describe(samples["new"], models),
        "first_items": describe(samples["first"], models),
        "combined_items": describe(pd.concat(samples.values()), models),
    }
    with open(OUT / "halubench_extra.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
