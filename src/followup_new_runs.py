"""Analyze the follow-up runs. Writes analysis/followup_new_runs.json.

1. HaluBench: a typical judge task (is the answer faithful to the document), all four models.
2. JudgeBench answer-option variants for the decision models:
   reversed lists option B before option A; xy renames the responses and labels from A/B to X/Y.
"""

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from followup import summarize_confidence

OUT = pathlib.Path("analysis")
LLMS = ["opus-5.5", "sol-6.1"]


def decision_models(dataset: str) -> list[str]:
    """The decision models that have a main run on this dataset."""
    return [model for model in ("jev", "luna", "gemini") if pathlib.Path(f"results/{dataset}/{model}.jsonl").exists()]


def load_run(dataset: str, run: str) -> pd.DataFrame:
    with open(f"data/{dataset}.jsonl") as f:
        items = {item["id"]: item for item in map(json.loads, f)}
    rows = {}
    with open(f"results/{dataset}/{run}.jsonl") as f:
        for line in f:
            row = json.loads(line)
            item, result = items[row["id"]], row["result"]
            rows[row["id"]] = {
                "id": row["id"],
                "expected": item["expected"],
                "label": result.get("label"),
                "confidence": result.get("confidence"),
                "error": result.get("error"),
                **item["metadata"],
            }
    frame = pd.DataFrame(rows.values())
    frame["correct"] = frame["label"] == frame["expected"]
    return frame


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    answered = frame[frame["error"].isna()]
    confidence, correct = answered["confidence"].to_numpy(), answered["correct"].to_numpy().astype(float)
    summary = {
        "n": len(answered),
        "num_failed_calls": int(frame["error"].notna().sum()),
        "accuracy": round(float(correct.mean()), 4),
        **summarize_confidence(confidence, correct),
    }
    for cutoff in (0.9, 0.99):
        mask = confidence >= cutoff
        summary[f"num_at_or_above_{cutoff}"] = int(mask.sum())
        summary[f"wrong_at_or_above_{cutoff}"] = int((1 - correct[mask]).sum())
    return summary


def halubench() -> dict[str, Any]:
    runs = {model: load_run("halubench", model) for model in decision_models("halubench") + LLMS}
    summary: dict[str, Any] = {"models": {model: summarize(frame) for model, frame in runs.items()}}
    summary["by_source"] = {
        model: frame.groupby("source")
        .agg(n=("correct", "size"), accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"))
        .round(3)
        .reset_index()
        .to_dict(orient="records")
        for model, frame in runs.items()
        if model not in LLMS
    }
    llm_correct = {model: runs[model].set_index("id")["correct"] for model in ("opus-5.5", "sol-6.1")}
    llm_answered = {model: runs[model].set_index("id")["error"].isna() for model in ("opus-5.5", "sol-6.1")}
    confident_errors = {}
    for model in decision_models("halubench"):
        frame = runs[model]
        cutoff = frame["confidence"].quantile(0.75)
        flagged = frame[(frame["confidence"] >= cutoff) & ~frame["correct"]].copy()
        for llm in llm_correct:
            flagged[f"{llm}_correct"] = flagged["id"].map(llm_correct[llm])
            flagged[f"{llm}_answered"] = flagged["id"].map(llm_answered[llm])
        both_answered = flagged["opus-5.5_answered"] & flagged["sol-6.1_answered"]
        flagged.to_csv(OUT / f"halubench_{model}_confident_wrong_top_quartile.csv", index=False)
        confident_errors[model] = {
            "n": len(flagged),
            "by_source": flagged["source"].value_counts().to_dict(),
            "by_model_label": flagged["label"].value_counts().to_dict(),
            "both_llms_correct": int((both_answered & flagged["opus-5.5_correct"] & flagged["sol-6.1_correct"]).sum()),
            "both_llms_side_with_decision_model": int(
                (both_answered & ~flagged["opus-5.5_correct"] & ~flagged["sol-6.1_correct"]).sum()
            ),
        }
    summary["confident_errors"] = confident_errors
    # The labels are noisy, so report each decision model on three nested sets of items: every item, the items
    # the frontier models do not both reject, and the items where both frontier models agree with the label.
    both_wrong = llm_answered["opus-5.5"] & llm_answered["sol-6.1"] & ~llm_correct["opus-5.5"] & ~llm_correct["sol-6.1"]
    both_right = llm_answered["opus-5.5"] & llm_answered["sol-6.1"] & llm_correct["opus-5.5"] & llm_correct["sol-6.1"]
    subsets = {
        "all_items": ~both_wrong | both_wrong,
        "not_rejected_by_both_llms": ~both_wrong,
        "both_llms_agree": both_right,
    }
    summary["by_label_agreement"] = {
        name: {
            model: summarize(runs[model][runs[model]["id"].map(mask).to_numpy()])
            for model in decision_models("halubench")
        }
        for name, mask in subsets.items()
    }
    summary["num_items_both_llms_reject_label"] = int(both_wrong.sum())
    return summary


def judgebench_variants() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model in decision_models("judgebench"):
        summary[model] = {}
        for run in (model, f"{model}-reversed", f"{model}-xy"):
            if not pathlib.Path(f"results/judgebench/{run}.jsonl").exists():
                continue
            frame = load_run("judgebench", run)
            wide = frame.pivot(index="pair_id", columns="order", values="correct")
            entry = summarize(frame)
            entry["share_first_response"] = round(float((frame["label"] == "A").mean()), 4)
            entry["pairs_flipping_with_order"] = int((wide["orig"] != wide["swap"]).sum())
            summary[model][run] = entry
    return summary


if __name__ == "__main__":
    result = {"halubench": halubench(), "judgebench_variants": judgebench_variants()}
    with open(OUT / "followup_new_runs.json", "w") as f:
        json.dump(
            result, f, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)
        )
    print(json.dumps(result, indent=1, default=str))
