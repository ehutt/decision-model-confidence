"""Compares three confidence signals: an LLM's self-reported confidence, the agreement across its repeated answers,
and a decision model's probability. Writes analysis/llm_repeats.json.

Each LLM answers every item once with a self-reported confidence and five times with the label only. Agreement is
the share of the five label-only answers that match a given label. It measures how stable the model's answer is
under its own sampling, which is a confidence signal the model does not have to report.
"""

import json
import pathlib
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from followup import expected_calibration_error
from followup_new_runs import load_run
from significance import cluster_of

DATASETS = ["proofwriter", "judgebench", "halubench"]
LLMS = ["opus-5.5", "sol-6.1", "luna-llm", "luna-llm-none"]
DECISION_MODELS = ["jev", "luna", "gemini"]
NUM_REPEATS = 5
CONFIDENT = 0.95
NUM_BOOTSTRAP = 2000
# US dollars per input token and per output token, read on November 28, 2026. LLM prices come from the model cost
# manifest in Phoenix 22.1.0, and their output tokens include reasoning tokens. Decision API prices come from each
# vendor's documentation: all three charge for input tokens only. Gemini's is the paid-tier price.
PRICES_PER_TOKEN = {
    "opus-5.5": (4e-06, 2e-05),
    "sol-6.1": (2e-06, 1e-05),
    "luna-llm": (1e-07, 5e-07),
    "luna-llm-none": (1e-07, 5e-07),
    "jev": (4.2e-08, 0.0),
    "luna": (1e-07, 0.0),
    "gemini": (1e-07, 0.0),
}
OUT = pathlib.Path("analysis")


def exists(dataset: str, run: str) -> bool:
    return pathlib.Path(f"results/{dataset}/{run}.jsonl").exists()


def has_repeats(dataset: str, model: str) -> bool:
    return exists(dataset, model) and all(exists(dataset, f"{model}-vote{n}") for n in range(1, NUM_REPEATS + 1))


def load_repeats(*, dataset: str, model: str) -> pd.DataFrame:
    """Returns one row per item answered in the self-report run and in all five label-only runs."""
    self_report = load_run(dataset, model).set_index("id")
    frame = pd.DataFrame(
        {
            "expected": self_report["expected"],
            "self_label": self_report["label"].where(self_report["error"].isna()),
            "self_confidence": self_report["confidence"].where(self_report["error"].isna()),
        }
    )
    frame["cluster"] = cluster_of(dataset=dataset, frame=self_report.reset_index()).to_numpy()
    for column in ("depth", "pair_id", "order", "source", "category"):
        if column in self_report:
            frame[column] = self_report[column]
    vote_columns = []
    for repeat in range(1, NUM_REPEATS + 1):
        run = load_run(dataset, f"{model}-vote{repeat}").set_index("id")
        frame[f"vote{repeat}"] = run["label"].where(run["error"].isna())
        vote_columns.append(f"vote{repeat}")
    num_items = len(frame)
    frame = frame.dropna(subset=["self_label", "self_confidence", *vote_columns]).copy()
    frame.attrs["num_dropped"] = num_items - len(frame)

    votes = frame[vote_columns].to_numpy()
    majorities, shares = [], []
    for row in votes:
        # Ties go to the label that appears first among the five answers, so the result is deterministic.
        label, count = Counter(row).most_common(1)[0]
        majorities.append(label)
        shares.append(count / NUM_REPEATS)
    frame["majority_label"] = majorities
    frame["agreement"] = shares
    frame["unanimous"] = frame["agreement"] == 1.0
    frame["majority_correct"] = frame["majority_label"] == frame["expected"]
    frame["self_correct"] = frame["self_label"] == frame["expected"]
    frame["share_matching_self_label"] = (votes == frame["self_label"].to_numpy()[:, None]).mean(axis=1)
    frame["single_answer_accuracy"] = (votes == frame["expected"].to_numpy()[:, None]).mean(axis=1)
    return frame


def auroc(correct: np.ndarray, score: np.ndarray) -> float | None:
    if correct.all() or not correct.any():
        return None
    return round(float(roc_auc_score(correct, score)), 4)


def wrong_of(frame: pd.DataFrame, mask: pd.Series, correct_column: str) -> list[int]:
    return [int((~frame.loc[mask, correct_column]).sum()), int(mask.sum())]


def bootstrap_auroc_difference(frame: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    """Returns the interval of AUROC(self-reported confidence) minus AUROC(agreement), for the same answer."""
    rng = np.random.default_rng(seed)
    groups = [group for _, group in frame.groupby("cluster", sort=False)]
    differences = []
    for _ in range(NUM_BOOTSTRAP):
        resampled = pd.concat([groups[index] for index in rng.integers(0, len(groups), len(groups))])
        correct = resampled["self_correct"].to_numpy()
        if correct.all() or not correct.any():
            continue
        differences.append(
            roc_auc_score(correct, resampled["self_confidence"])
            - roc_auc_score(correct, resampled["share_matching_self_label"])
        )
    if not differences:
        return {"ci95": None, "p_bootstrap": None}
    values = np.array(differences)
    tail = min(float((values <= 0).mean()), float((values >= 0).mean()))
    return {
        "ci95": [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)],
        "p_bootstrap": round(max(2 * tail, 1 / (len(values) + 1)), 5),
    }


def mean_usage(dataset: str, run: str) -> dict[str, float]:
    totals, count = Counter(), 0
    with open(f"results/{dataset}/{run}.jsonl") as f:
        for line in f:
            result = json.loads(line)["result"]
            if "error" in result:
                continue
            count += 1
            totals["latency_s"] += result.get("latency_s") or 0
            for key, value in (result.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    totals[key] += value
    if not count:
        return {}
    means = {key: round(value / count, 2) for key, value in totals.items()}
    prices = PRICES_PER_TOKEN.get(run.split("-vote")[0])
    if prices:
        dollars = totals["input_tokens"] * prices[0] + totals.get("output_tokens", 0) * prices[1]
        means["dollars_per_1000_answers"] = round(1000 * dollars / count, 3)
    return means


def summarize_llm(*, dataset: str, model: str, seed: int) -> dict[str, Any]:
    frame = load_repeats(dataset=dataset, model=model)
    self_correct = frame["self_correct"].to_numpy()
    self_confidence = frame["self_confidence"].to_numpy(dtype=float)
    matching = frame["share_matching_self_label"].to_numpy()
    confident = frame["self_confidence"] >= CONFIDENT
    correlation = stats.spearmanr(self_confidence, matching)
    return {
        "n": len(frame),
        "num_dropped_for_a_failed_call": frame.attrs["num_dropped"],
        "accuracy": {
            "self_report_run": round(float(self_correct.mean()), 4),
            "mean_single_label_only_answer": round(float(frame["single_answer_accuracy"].mean()), 4),
            "majority_of_five": round(float(frame["majority_correct"].mean()), 4),
        },
        "stability": {
            "share_unanimous": round(float(frame["unanimous"].mean()), 4),
            "num_not_unanimous": int((~frame["unanimous"]).sum()),
            "share_where_majority_differs_from_self_report_label": round(
                float((frame["majority_label"] != frame["self_label"]).mean()), 4
            ),
        },
        "majority_wrong_by_agreement": {
            str(level): wrong_of(frame, frame["agreement"] == level, "majority_correct")
            for level in sorted(frame["agreement"].unique())
        },
        "self_report": {
            "mean_confidence": round(float(self_confidence.mean()), 4),
            "share_at_0.95_or_higher": round(float(confident.mean()), 4),
            "wrong_at_0.95_or_higher": wrong_of(frame, confident, "self_correct"),
            "auroc": auroc(self_correct, self_confidence),
            "calibration_error": round(float(expected_calibration_error(self_confidence, self_correct)), 4),
            "mean_confidence_when_unanimous": round(float(frame.loc[frame["unanimous"], "self_confidence"].mean()), 4),
            "mean_confidence_when_not_unanimous": round(
                float(frame.loc[~frame["unanimous"], "self_confidence"].mean()), 4
            )
            if (~frame["unanimous"]).any()
            else None,
            "at_0.95_or_higher_when_not_unanimous": [
                int((confident & ~frame["unanimous"]).sum()),
                int((~frame["unanimous"]).sum()),
            ],
        },
        # Both signals score the same answer: the label from the self-report run.
        "agreement_with_self_report_label": {
            "auroc": auroc(self_correct, matching),
            "calibration_error": round(float(expected_calibration_error(matching, self_correct)), 4),
            "wrong_when_all_five_match": wrong_of(frame, frame["share_matching_self_label"] == 1.0, "self_correct"),
            "wrong_when_fewer_match": wrong_of(frame, frame["share_matching_self_label"] < 1.0, "self_correct"),
        },
        "self_report_auroc_minus_agreement_auroc": bootstrap_auroc_difference(frame, seed=seed),
        "spearman_self_confidence_vs_agreement": {
            "rho": round(float(correlation.statistic), 4) if not np.isnan(correlation.statistic) else None,
            "p": float(correlation.pvalue) if not np.isnan(correlation.pvalue) else None,
        },
        "mean_per_call": {
            "self_report": mean_usage(dataset, model),
            "label_only": mean_usage(dataset, f"{model}-vote1"),
        },
    }


def decision_frame(dataset: str, model: str) -> pd.DataFrame:
    run = load_run(dataset, model).set_index("id")
    return run[run["error"].isna()]


def compare_decision_with_llm(*, dataset: str, decision: str, llm: str) -> dict[str, Any]:
    """Compares a decision model's probability with an LLM's agreement on the items both answered."""
    decisions = decision_frame(dataset, decision)
    repeats = load_repeats(dataset=dataset, model=llm)
    shared = decisions.index.intersection(repeats.index)
    decisions, repeats = decisions.loc[shared], repeats.loc[shared]
    votes = repeats[[f"vote{n}" for n in range(1, NUM_REPEATS + 1)]].to_numpy()
    share_matching_decision = (votes == decisions["label"].to_numpy()[:, None]).mean(axis=1)
    correlation = stats.spearmanr(decisions["confidence"].to_numpy(dtype=float), share_matching_decision)
    confident_wrong = (decisions["confidence"] >= CONFIDENT) & ~decisions["correct"]
    return {
        "n": len(shared),
        "share_same_label_as_llm_majority": round(float((decisions["label"] == repeats["majority_label"]).mean()), 4),
        "spearman_decision_probability_vs_llm_share_for_that_label": round(float(correlation.statistic), 4),
        "decision_confident_errors": int(confident_wrong.sum()),
        "of_those_llm_unanimous_and_correct": int(
            (confident_wrong & repeats["unanimous"] & repeats["majority_correct"]).sum()
        ),
        "of_those_llm_majority_also_wrong": int((confident_wrong & ~repeats["majority_correct"]).sum()),
    }


def position_and_direction(*, dataset: str, labels: pd.Series, frame: pd.DataFrame) -> dict[str, Any]:
    """Returns the task-specific error shape of one set of answers: answer position or direction of error."""
    if dataset == "judgebench":
        letters = pd.DataFrame({"pair_id": frame["pair_id"], "order": frame["order"], "label": labels})
        pairs = letters.pivot(index="pair_id", columns="order", values="label").dropna()
        return {
            "share_picking_first_response": round(float((labels == "A").mean()), 4),
            "pairs": len(pairs),
            "pairs_same_letter_in_both_orders": int((pairs["orig"] == pairs["swap"]).sum()),
        }
    if dataset == "proofwriter":
        wrong = labels != frame["expected"]
        return {
            "errors": int(wrong.sum()),
            "errors_answering_unknown_when_provable": int((wrong & (labels == "Unknown")).sum()),
            "errors_asserting_when_unknown": int((wrong & (frame["expected"] == "Unknown")).sum()),
            "accuracy_at_0_or_1_steps": round(float((~wrong)[frame["depth"] <= 1].mean()), 4),
            "accuracy_at_2_to_5_steps": round(float((~wrong)[frame["depth"] >= 2].mean()), 4),
        }
    return {}


def luna_interface(dataset: str) -> dict[str, Any] | None:
    """Compares gpt-6-luna through the Decisions API with the same model as a no-reasoning LLM."""
    if not (exists(dataset, "luna") and has_repeats(dataset, "luna-llm-none")):
        return None
    decisions = decision_frame(dataset, "luna")
    repeats = load_repeats(dataset=dataset, model="luna-llm-none")
    shared = decisions.index.intersection(repeats.index)
    decisions, repeats = decisions.loc[shared], repeats.loc[shared]
    with open(f"results/{dataset}/luna.jsonl") as f:
        probabilities = {row["id"]: row["result"].get("probabilities") or {} for row in map(json.loads, f)}
    votes = repeats[[f"vote{n}" for n in range(1, NUM_REPEATS + 1)]].to_numpy()
    labels = sorted(set(decisions["expected"]))
    distances = []
    for item_id, row in zip(shared, votes):
        shares = Counter(row)
        distances.append(
            0.5
            * sum(abs(probabilities[item_id].get(label, 0.0) - shares.get(label, 0) / NUM_REPEATS) for label in labels)
        )
    share_matching_decision = (votes == decisions["label"].to_numpy()[:, None]).mean(axis=1)
    return {
        "n": len(shared),
        "accuracy_decisions_api": round(float(decisions["correct"].mean()), 4),
        "accuracy_llm_single_answer": round(float(repeats["single_answer_accuracy"].mean()), 4),
        "accuracy_llm_majority_of_five": round(float(repeats["majority_correct"].mean()), 4),
        "share_same_label": round(float((decisions["label"] == repeats["majority_label"]).mean()), 4),
        "mean_total_variation_between_probabilities_and_vote_shares": round(float(np.mean(distances)), 4),
        "mean_decision_probability_of_chosen_label": round(float(decisions["confidence"].mean()), 4),
        "mean_llm_share_for_that_label": round(float(share_matching_decision.mean()), 4),
        "calibration_error_decision_probability": round(
            float(
                expected_calibration_error(
                    decisions["confidence"].to_numpy(dtype=float), decisions["correct"].to_numpy()
                )
            ),
            4,
        ),
        "calibration_error_llm_agreement": round(
            float(expected_calibration_error(repeats["agreement"].to_numpy(), repeats["majority_correct"].to_numpy())),
            4,
        ),
        "auroc_decision_probability": auroc(
            decisions["correct"].to_numpy(), decisions["confidence"].to_numpy(dtype=float)
        ),
        "auroc_llm_agreement": auroc(repeats["majority_correct"].to_numpy(), repeats["agreement"].to_numpy()),
    }


def main() -> None:
    summary: dict[str, Any] = {"num_repeats": NUM_REPEATS, "confident_threshold": CONFIDENT}
    seed = 20261128
    for dataset in DATASETS:
        entry: dict[str, Any] = {"llms": {}, "decision_vs_llm": {}, "answer_shape": {}}
        llms = [model for model in LLMS if has_repeats(dataset, model)]
        for model in llms:
            seed += 1
            entry["llms"][model] = summarize_llm(dataset=dataset, model=model, seed=seed)
            repeats = load_repeats(dataset=dataset, model=model)
            entry["answer_shape"][f"{model}, self-report run"] = position_and_direction(
                dataset=dataset, labels=repeats["self_label"], frame=repeats
            )
            entry["answer_shape"][f"{model}, majority of five"] = position_and_direction(
                dataset=dataset, labels=repeats["majority_label"], frame=repeats
            )
        for decision in DECISION_MODELS:
            if not exists(dataset, decision):
                continue
            decisions = decision_frame(dataset, decision)
            entry["answer_shape"][decision] = position_and_direction(
                dataset=dataset, labels=decisions["label"], frame=decisions
            )
            for model in llms:
                entry["decision_vs_llm"][f"{decision} vs {model}"] = compare_decision_with_llm(
                    dataset=dataset, decision=decision, llm=model
                )
        entry["luna_decisions_api_vs_luna_llm_no_reasoning"] = luna_interface(dataset)
        entry["mean_per_call_decision_models"] = {
            decision: mean_usage(dataset, decision) for decision in DECISION_MODELS if exists(dataset, decision)
        }
        summary[dataset] = entry
    with open(OUT / "llm_repeats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
