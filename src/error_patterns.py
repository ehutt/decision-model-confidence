"""Breaks down each decision model's confident errors by question type. Writes analysis/error_patterns.json.

A confident answer has a confidence of 0.95 or higher. For each dataset, the script groups a model's answers by the
properties the dataset records (proof depth, label, subject, source dataset, position of the correct response) and
counts the confident answers and the confident errors in each group.
"""

import json
import pathlib
from typing import Any

import pandas as pd

from followup_new_runs import load_run

DECISION_MODELS = ["jev", "luna", "gemini"]
FRONTIER_MODELS = ["opus-5.5", "sol-6.1"]
CONFIDENT = 0.95
OUT = pathlib.Path("analysis")


def load_answers(*, dataset: str, model: str) -> pd.DataFrame:
    run = load_run(dataset, model)
    answers = run[run["error"].isna()].copy()
    answers["confident"] = answers["confidence"] >= CONFIDENT
    return answers


def count_by(*, answers: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    """Returns the number of answers, accuracy, confident answers, and confident errors for each value of a column."""
    counts = {}
    for value, group in answers.groupby(column):
        confident = group[group["confident"]]
        counts[str(value)] = {
            "n": len(group),
            "accuracy": round(float(group["correct"].mean()), 4),
            "num_confident": len(confident),
            "num_confident_wrong": int((~confident["correct"]).sum()),
        }
    return counts


def count_confident_errors(*, answers: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    errors = answers[answers["confident"] & ~answers["correct"]]
    return {" / ".join(map(str, key)): int(count) for key, count in errors.groupby(columns).size().items()}


def proofwriter(model: str) -> dict[str, Any]:
    answers = load_answers(dataset="proofwriter", model=model)
    with open("data/proofwriter.jsonl") as f:
        statements = {item["id"]: item["state"].rsplit("Statement: ", 1)[1] for item in map(json.loads, f)}
    answers["statement_negated"] = answers["id"].map(statements).str.contains(r"\bnot\b")
    answers["steps"] = answers["depth"].map(lambda depth: "0 or 1" if depth <= 1 else "2 to 5")
    multi_step = answers[answers["depth"] >= 2]
    # Negation is compared within the Unknown label only: nearly every False item is a negated statement and nearly
    # every True item is a positive one, so a comparison across all items would measure the label instead.
    underivable = answers[answers["expected"] == "Unknown"]
    return {
        "by_label": count_by(answers=answers, column="expected"),
        "by_steps": count_by(answers=answers, column="steps"),
        "by_label_at_2_to_5_steps": count_by(answers=multi_step, column="expected"),
        "unknown_label_by_statement_negated": count_by(answers=underivable, column="statement_negated"),
        "unknown_label_answers_by_statement_negated": {
            " / ".join(map(str, key)): int(count)
            for key, count in underivable.groupby(["statement_negated", "label"]).size().items()
        },
        "by_theory_type": count_by(answers=answers, column="theory_type"),
        "confident_errors_by_label_and_answer": count_confident_errors(answers=answers, columns=["expected", "label"]),
    }


def judgebench(model: str) -> dict[str, Any]:
    answers = load_answers(dataset="judgebench", model=model)
    answers["correct_response_position"] = answers["expected"].map({"A": "first", "B": "second"})
    knowledge = answers[answers["category"] == "mmlu"]
    return {
        "by_category": count_by(answers=answers, column="category"),
        "by_correct_response_position": count_by(answers=answers, column="correct_response_position"),
        "by_mmlu_subject": count_by(answers=knowledge, column="source"),
        "confident_errors_by_answer": count_confident_errors(answers=answers, columns=["label"]),
    }


def halubench(model: str) -> dict[str, Any]:
    answers = load_answers(dataset="halubench", model=model)
    frontier_runs = [load_run("halubench", frontier).set_index("id") for frontier in FRONTIER_MODELS]
    agreed_ids = set(frontier_runs[0].index)
    for run in frontier_runs:
        agreed_ids &= set(run.index[run["error"].isna() & run["correct"]])
    agreed = answers[answers["id"].isin(agreed_ids)]
    return {
        "all_items": {
            "by_source": count_by(answers=answers, column="source"),
            "by_label": count_by(answers=answers, column="expected"),
            "confident_errors_by_source_and_label": count_confident_errors(
                answers=answers, columns=["source", "expected"]
            ),
        },
        "both_llms_agree": {
            "n": len(agreed),
            "by_source": count_by(answers=agreed, column="source"),
            "by_label": count_by(answers=agreed, column="expected"),
            "confident_errors_by_source_and_label": count_confident_errors(
                answers=agreed, columns=["source", "expected"]
            ),
        },
    }


def main() -> None:
    summary: dict[str, Any] = {"confident_threshold": CONFIDENT}
    for dataset, analyze in [("proofwriter", proofwriter), ("judgebench", judgebench), ("halubench", halubench)]:
        summary[dataset] = {
            model: analyze(model)
            for model in DECISION_MODELS
            if pathlib.Path(f"results/{dataset}/{model}.jsonl").exists()
        }
    with open(OUT / "error_patterns.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
