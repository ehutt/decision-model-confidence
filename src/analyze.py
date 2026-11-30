"""Analyze confident errors. Reads results/, writes analysis/summary.json and CSVs.

High confidence is defined relative to each model's own confidence distribution
on a dataset: at or above its 75th percentile (top quartile) or 90th percentile
(top decile). Absolute cutoffs (0.95, 0.99) are reported alongside.
"""

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DECISION_MODELS = ["jev", "luna", "gemini"]
LLMS = ["opus-5.5", "sol-6.1"]
DATASETS = ["proofwriter", "judgebench"]
RELATIVE_QUANTILES = {"top_quartile": 0.75, "top_decile": 0.90}
ABSOLUTE_CUTOFFS = [0.95, 0.99]
NUM_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261126
OUT = pathlib.Path("analysis")


def load_results(dataset: str, tag: str = "") -> pd.DataFrame:
    with open(f"data/{dataset}.jsonl") as f:
        items = {item["id"]: item for item in map(json.loads, f)}
    rows = []
    for model in DECISION_MODELS + LLMS:
        path = pathlib.Path(f"results/{dataset}/{model}{tag}.jsonl")
        if not path.exists():
            continue
        seen = set()
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                item, result = items[row["id"]], row["result"]
                metadata = {key: value for key, value in item["metadata"].items() if key != "proofs"}
                rows.append(
                    {
                        "id": row["id"],
                        "model": model,
                        "expected": item["expected"],
                        "label": result.get("label"),
                        "confidence": result.get("confidence"),
                        "provider_confidence": result.get("provider_confidence"),
                        "error": result.get("error"),
                        **metadata,
                    }
                )
    frame = pd.DataFrame(rows)
    if "error" not in frame:
        frame["error"] = None
    frame["correct"] = frame["label"] == frame["expected"]
    frame["cluster"] = frame["pair_id"] if "pair_id" in frame else frame["id"]
    return frame


def wilson_interval(num_successes: int, num_trials: int) -> list[float]:
    if num_trials == 0:
        return [float("nan"), float("nan")]
    z = 1.96
    proportion = num_successes / num_trials
    denominator = 1 + z**2 / num_trials
    center = (proportion + z**2 / (2 * num_trials)) / denominator
    half_width = z * np.sqrt(proportion * (1 - proportion) / num_trials + z**2 / (4 * num_trials**2)) / denominator
    return [round(center - half_width, 4), round(center + half_width, 4)]


def cluster_bootstrap_mean(frame: pd.DataFrame, column: str) -> list[float]:
    per_cluster = frame.groupby("cluster")[column].agg(["sum", "count"]).to_numpy()
    # A fresh generator for each call keeps one model's interval the same when another model is added.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(per_cluster), size=(NUM_BOOTSTRAP, len(per_cluster)))
    sums = per_cluster[indices]
    means = sums[:, :, 0].sum(axis=1) / sums[:, :, 1].sum(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def expected_calibration_error(frame: pd.DataFrame, num_bins: int = 10) -> float:
    bins = np.clip((frame["confidence"] * num_bins).astype(int), 0, num_bins - 1)
    gaps = frame.groupby(bins).apply(
        lambda group: len(group) * abs(group["correct"].mean() - group["confidence"].mean()), include_groups=False
    )
    return round(float(gaps.sum() / len(frame)), 4)


def summarize_model(frame: pd.DataFrame) -> dict[str, Any]:
    num_failed_calls = int(frame["error"].notna().sum())
    # A refused or failed call has no label or confidence, so it is reported separately.
    frame = frame[frame["error"].isna()]
    num_items = len(frame)
    num_wrong = int((~frame["correct"]).sum())
    summary: dict[str, Any] = {
        "n": num_items,
        "accuracy": round(float(frame["correct"].mean()), 4),
        "accuracy_ci": cluster_bootstrap_mean(frame, "correct"),
        "num_wrong": num_wrong,
        "num_failed_calls": num_failed_calls,
        "confidence_quantiles": {
            str(q): round(float(frame["confidence"].quantile(q)), 3) for q in (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)
        },
        "mean_confidence": round(float(frame["confidence"].mean()), 4),
        "mean_confidence_when_wrong": round(float(frame.loc[~frame["correct"], "confidence"].mean()), 4),
        "mean_confidence_when_correct": round(float(frame.loc[frame["correct"], "confidence"].mean()), 4),
        "ece": expected_calibration_error(frame),
        "auroc_confidence_predicts_correct": (
            round(float(roc_auc_score(frame["correct"], frame["confidence"])), 4) if 0 < num_wrong < num_items else None
        ),
        "high_confidence": {},
    }
    cutoffs = {name: float(frame["confidence"].quantile(q)) for name, q in RELATIVE_QUANTILES.items()}
    cutoffs.update({f"abs_{cutoff}": cutoff for cutoff in ABSOLUTE_CUTOFFS})
    for name, cutoff in cutoffs.items():
        high = frame[frame["confidence"] >= cutoff]
        num_high_wrong = int((~high["correct"]).sum())
        summary["high_confidence"][name] = {
            "cutoff": round(cutoff, 3),
            "n": len(high),
            "num_wrong": num_high_wrong,
            "error_rate": round(num_high_wrong / len(high), 4) if len(high) else None,
            "error_rate_ci": wilson_interval(num_high_wrong, len(high)),
            "share_of_all_errors": round(num_high_wrong / num_wrong, 4) if num_wrong else None,
        }
    return summary


def confident_errors(frame: pd.DataFrame, model: str, quantile: float) -> pd.DataFrame:
    """Rows where `model` is wrong at or above its own confidence quantile, with every model's answer."""
    own = frame[frame["model"] == model]
    cutoff = own["confidence"].quantile(quantile)
    flagged = own[(own["confidence"] >= cutoff) & ~own["correct"]].copy()
    for other in frame["model"].unique():
        if other == model:
            continue
        other_rows = frame[frame["model"] == other].set_index("id")
        flagged[f"{other}_label"] = flagged["id"].map(other_rows["label"])
        flagged[f"{other}_confidence"] = flagged["id"].map(other_rows["confidence"])
        flagged[f"{other}_correct"] = flagged["id"].map(other_rows["correct"])
    return flagged.sort_values("confidence", ascending=False)


def overlap_with_llms(flagged: pd.DataFrame, model_label_column: str = "label") -> dict[str, Any]:
    llms = [llm for llm in LLMS if f"{llm}_correct" in flagged]
    overlap: dict[str, Any] = {"n": len(flagged)}
    for llm in llms:
        overlap[f"{llm}_also_wrong"] = int((flagged[f"{llm}_correct"] == False).sum())  # noqa: E712
    if len(llms) == 2:
        both_wrong = (flagged[f"{llms[0]}_correct"] == False) & (flagged[f"{llms[1]}_correct"] == False)  # noqa: E712
        same_label = (flagged[f"{llms[0]}_label"] == flagged[model_label_column]) & (
            flagged[f"{llms[1]}_label"] == flagged[model_label_column]
        )
        overlap["both_llms_wrong"] = int(both_wrong.sum())
        overlap["both_llms_agree_with_decision_model"] = int((both_wrong & same_label).sum())
        overlap["both_llms_correct"] = int(
            ((flagged[f"{llms[0]}_correct"] == True) & (flagged[f"{llms[1]}_correct"] == True)).sum()  # noqa: E712
        )
    return overlap


def judgebench_pairs(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    """Pair-level view: a pair is robustly wrong when the model picks the incorrect response in both orders."""
    own = frame[frame["model"] == model]
    # A refused call has no verdict, so its pair is left out instead of counted as wrong.
    own = own[~own["pair_id"].isin(own.loc[own["error"].notna(), "pair_id"])]
    cutoff = own["confidence"].quantile(RELATIVE_QUANTILES["top_quartile"])
    wide = own.pivot(index="pair_id", columns="order", values=["correct", "confidence", "label"])
    both_wrong = (wide[("correct", "orig")] == False) & (wide[("correct", "swap")] == False)  # noqa: E712
    both_correct = (wide[("correct", "orig")] == True) & (wide[("correct", "swap")] == True)  # noqa: E712
    min_confidence = wide["confidence"].min(axis=1)
    robust = both_wrong & (min_confidence >= cutoff)
    return {
        "num_pairs": len(wide),
        "share_label_a": round(float((own["label"] == "A").mean()), 4),
        "both_orders_correct": int(both_correct.sum()),
        "both_orders_wrong": int(both_wrong.sum()),
        "flipped_with_order": int((~both_wrong & ~both_correct).sum()),
        "top_quartile_cutoff": round(float(cutoff), 3),
        "robust_confident_wrong_pairs": int(robust.sum()),
        "robust_confident_wrong_pair_ids": sorted(wide.index[robust]),
    }


def proofwriter_by_depth(frame: pd.DataFrame, model: str) -> list[dict[str, Any]]:
    own = frame[frame["model"] == model]
    cutoff = own["confidence"].quantile(RELATIVE_QUANTILES["top_quartile"])
    rows = []
    for depth, group in own.groupby("depth"):
        high = group[group["confidence"] >= cutoff]
        rows.append(
            {
                "depth": int(depth),
                "n": len(group),
                "accuracy": round(float(group["correct"].mean()), 4),
                "mean_confidence": round(float(group["confidence"].mean()), 4),
                "num_high_confidence": len(high),
                "num_high_confidence_wrong": int((~high["correct"]).sum()),
            }
        )
    return rows


def compare_prompt_forms(native: pd.DataFrame, drop_in: pd.DataFrame, model: str) -> dict[str, Any]:
    """Checks whether confident errors survive the phoenix-evals style drop-in prompt."""
    first = native[native["model"] == model].set_index("id")
    second = drop_in[drop_in["model"] == model].set_index("id")
    quantile = RELATIVE_QUANTILES["top_quartile"]
    first_flagged = set(first.index[(first["confidence"] >= first["confidence"].quantile(quantile)) & ~first["correct"]])
    second_flagged = set(
        second.index[(second["confidence"] >= second["confidence"].quantile(quantile)) & ~second["correct"]]
    )
    return {
        "drop_in": summarize_model(drop_in[drop_in["model"] == model]),
        "label_agreement_with_native": round(float((first["label"] == second["label"].reindex(first.index)).mean()), 4),
        "confident_wrong_native": len(first_flagged),
        "confident_wrong_drop_in": len(second_flagged),
        "confident_wrong_in_both_forms": len(first_flagged & second_flagged),
        "native_confident_wrong_still_wrong_in_drop_in": int((~second.loc[sorted(first_flagged), "correct"]).sum()),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    summary: dict[str, Any] = {}
    for dataset in DATASETS:
        frame = load_results(dataset)
        label_check_path = OUT / "judgebench_label_check.csv"
        if dataset == "judgebench" and label_check_path.exists():
            label_check = pd.read_csv(label_check_path).set_index("pair_id")["label_check"]
            frame["label_check"] = frame["pair_id"].map(label_check)
        frame.to_csv(OUT / f"{dataset}_all_runs.csv", index=False)
        dataset_summary: dict[str, Any] = {"models": {}, "confident_errors": {}}
        for model, group in frame.groupby("model"):
            dataset_summary["models"][model] = summarize_model(group)
        for model in [model for model in DECISION_MODELS if model in set(frame["model"])]:
            entry: dict[str, Any] = {}
            for name, quantile in RELATIVE_QUANTILES.items():
                flagged = confident_errors(frame, model, quantile)
                flagged.to_csv(OUT / f"{dataset}_{model}_confident_wrong_{name}.csv", index=False)
                entry[name] = overlap_with_llms(flagged)
                if "label_check" in flagged:
                    entry[name]["by_label_check"] = flagged["label_check"].value_counts().to_dict()
            if pathlib.Path(f"results/{dataset}/{model}-dropin.jsonl").exists():
                entry["prompt_forms"] = compare_prompt_forms(frame, load_results(dataset, tag="-dropin"), model)
            if dataset == "judgebench":
                entry["pairs"] = judgebench_pairs(frame, model)
                entry["by_category"] = (
                    frame[frame["model"] == model]
                    .groupby("category")
                    .agg(n=("correct", "size"), accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"))
                    .round(4)
                    .reset_index()
                    .to_dict(orient="records")
                )
            else:
                entry["by_depth"] = proofwriter_by_depth(frame, model)
            dataset_summary["confident_errors"][model] = entry
        if dataset == "judgebench":
            dataset_summary["llm_pairs"] = {
                llm: judgebench_pairs(frame, llm) for llm in LLMS if llm in set(frame["model"])
            }
        else:
            dataset_summary["llm_by_depth"] = {
                llm: proofwriter_by_depth(frame, llm) for llm in LLMS if llm in set(frame["model"])
            }
        summary[dataset] = dataset_summary
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
