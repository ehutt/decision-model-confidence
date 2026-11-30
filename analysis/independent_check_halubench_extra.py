"""Independent recomputation of the 17 claims in claims_to_verify_halubench_extra.md.

Reads only the two HaluBench item files and the five named runs for each sample.
Run from the study directory:

    uv run python analysis/independent_check_halubench_extra.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

RUN_NAMES = ["jev", "luna", "gemini", "opus-5.5", "sol-6.1"]
DECISION_RUN_NAMES = ["jev", "luna", "gemini"]
CONFIDENT_THRESHOLD = 0.95
SAMPLE_TO_ITEMS_PATH = {
    "first": Path("data/halubench.jsonl"),
    "extra": Path("data/halubench-extra.jsonl"),
}
SAMPLE_TO_RESULTS_DIR = {
    "first": Path("results/halubench"),
    "extra": Path("results/halubench-extra"),
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def load_sample(sample_name: str) -> pd.DataFrame:
    """Returns one row per item with expected label, source, and per-run columns."""
    item_records = read_jsonl(SAMPLE_TO_ITEMS_PATH[sample_name])
    items = pd.DataFrame(
        {
            "id": [str(record["id"]) for record in item_records],
            "expected": [record["expected"] for record in item_records],
            "source": [record["metadata"]["source"] for record in item_records],
        }
    )
    num_duplicate_item_ids = int(items["id"].duplicated().sum())
    if num_duplicate_item_ids:
        print(f"  NOTE [{sample_name}] duplicate item ids: {num_duplicate_item_ids}")
    items = items.set_index("id")

    for run_name in RUN_NAMES:
        result_records = read_jsonl(SAMPLE_TO_RESULTS_DIR[sample_name] / f"{run_name}.jsonl")
        result_ids = [str(record["id"]) for record in result_records]
        num_duplicate_result_ids = len(result_ids) - len(set(result_ids))
        ids_not_in_items = set(result_ids) - set(items.index)
        ids_missing_from_run = set(items.index) - set(result_ids)
        if num_duplicate_result_ids or ids_not_in_items or ids_missing_from_run:
            print(
                f"  NOTE [{sample_name}/{run_name}] duplicates={num_duplicate_result_ids} "
                f"unknown_ids={len(ids_not_in_items)} missing_ids={len(ids_missing_from_run)}"
            )
        id_to_result = {str(record["id"]): record["result"] for record in result_records}
        is_answered, labels, confidences = [], [], []
        for item_id in items.index:
            result = id_to_result.get(item_id)
            if result is None or "error" in result:
                is_answered.append(False)
                labels.append(None)
                confidences.append(np.nan)
                continue
            is_answered.append(True)
            labels.append(result.get("label"))
            confidence = result.get("confidence")
            confidences.append(np.nan if confidence is None else float(confidence))
        items[f"{run_name}_answered"] = is_answered
        items[f"{run_name}_label"] = labels
        items[f"{run_name}_confidence"] = confidences
        items[f"{run_name}_error"] = [
            item_id in id_to_result and "error" in id_to_result[item_id] for item_id in items.index
        ]
        items[f"{run_name}_correct"] = items[f"{run_name}_answered"] & (items[f"{run_name}_label"] == items["expected"])
        items[f"{run_name}_confident"] = items[f"{run_name}_answered"] & (
            items[f"{run_name}_confidence"] >= CONFIDENT_THRESHOLD
        )
        num_null_labels = int((items[f"{run_name}_answered"] & items[f"{run_name}_label"].isna()).sum())
        num_null_confidences = int((items[f"{run_name}_answered"] & items[f"{run_name}_confidence"].isna()).sum())
        num_just_below_threshold = int(
            (
                (items[f"{run_name}_confidence"] < CONFIDENT_THRESHOLD)
                & (items[f"{run_name}_confidence"] > CONFIDENT_THRESHOLD - 1e-6)
            ).sum()
        )
        if num_null_labels or num_null_confidences or num_just_below_threshold:
            print(
                f"  NOTE [{sample_name}/{run_name}] null_labels={num_null_labels} "
                f"null_confidences={num_null_confidences} "
                f"within_1e-6_below_0.95={num_just_below_threshold}"
            )

    items["trusted"] = (
        items["opus-5.5_answered"] & items["sol-6.1_answered"] & items["opus-5.5_correct"] & items["sol-6.1_correct"]
    )
    items["both_wrong"] = (
        items["opus-5.5_answered"] & items["sol-6.1_answered"] & ~items["opus-5.5_correct"] & ~items["sol-6.1_correct"]
    )
    items["sample"] = sample_name
    return items


def count_wrong_of_confident(frame: pd.DataFrame, run_name: str) -> tuple[int, int]:
    confident_rows = frame[frame[f"{run_name}_confident"]]
    num_wrong = int((~confident_rows[f"{run_name}_correct"]).sum())
    return num_wrong, len(confident_rows)


def fisher_p_value(first: tuple[int, int], second: tuple[int, int]) -> float:
    """Two-sided exact test on two (wrong, confident) pairs."""
    table = [[first[0], first[1] - first[0]], [second[0], second[1] - second[0]]]
    return float(fisher_exact(table, alternative="two-sided")[1])


def holm_adjust(p_values: list[float]) -> list[float]:
    num_tests = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * num_tests
    running_max = 0.0
    for rank, test_index in enumerate(order):
        running_max = max(running_max, min(1.0, (num_tests - rank) * p_values[test_index]))
        adjusted[test_index] = running_max
    return adjusted


def mcnemar_counts(frame: pd.DataFrame, first_run: str, second_run: str) -> tuple[int, int, float]:
    both_answered = frame[frame[f"{first_run}_answered"] & frame[f"{second_run}_answered"]]
    num_only_first = int((both_answered[f"{first_run}_correct"] & ~both_answered[f"{second_run}_correct"]).sum())
    num_only_second = int((~both_answered[f"{first_run}_correct"] & both_answered[f"{second_run}_correct"]).sum())
    p_value = float(binomtest(num_only_first, num_only_first + num_only_second, 0.5).pvalue)
    return num_only_first, num_only_second, p_value


def expected_calibration_error(
    frame: pd.DataFrame, run_name: str, *, lower_bound: float, is_right_closed: bool
) -> float:
    """10 equal-width bins over [lower_bound, 1], size-weighted |accuracy - mean confidence|."""
    answered = frame[frame[f"{run_name}_answered"]]
    confidences = answered[f"{run_name}_confidence"].to_numpy()
    is_correct = answered[f"{run_name}_correct"].to_numpy().astype(float)
    num_bins = 10
    scaled = (confidences - lower_bound) / (1.0 - lower_bound) * num_bins
    if is_right_closed:
        bin_indices = np.clip(np.ceil(scaled - 1e-12).astype(int) - 1, 0, num_bins - 1)
    else:
        bin_indices = np.clip(np.floor(scaled + 1e-12).astype(int), 0, num_bins - 1)
    total_error = 0.0
    for bin_index in range(num_bins):
        in_bin = bin_indices == bin_index
        if not in_bin.any():
            continue
        total_error += in_bin.sum() * abs(is_correct[in_bin].mean() - confidences[in_bin].mean())
    return float(total_error / len(confidences))


def format_pair(pair: tuple[int, int]) -> str:
    percent = 100 * pair[0] / pair[1] if pair[1] else float("nan")
    return f"{pair[0]} of {pair[1]} ({percent:.2f}%)"


def main() -> None:
    print("Loading samples")
    first = load_sample("first")
    extra = load_sample("extra")
    combined = pd.concat([first, extra])
    extra_trusted = extra[extra["trusted"]]
    combined_trusted = combined[combined["trusted"]]

    print("\nClaim 1: size, overlap, source x label counts")
    print(f"  items in extra: {len(extra)}; items in first: {len(first)}")
    print(f"  ids shared with first sample: {len(set(extra.index) & set(first.index))}")
    print(f"  duplicate ids within extra: {int(extra.index.duplicated().sum())}")
    for (source, expected), num_items in sorted(Counter(zip(extra["source"], extra["expected"])).items()):
        print(f"  {source:14s} {expected}: {num_items}")

    print("\nClaim 2: failed calls in extra")
    for run_name in RUN_NAMES:
        print(
            f"  {run_name}: error results={int(extra[f'{run_name}_error'].sum())}, "
            f"not answered (error or missing)={int((~extra[f'{run_name}_answered']).sum())}"
        )

    print("\nClaim 3: accuracy in extra")
    for run_name in RUN_NAMES:
        num_correct = int(extra[f"{run_name}_correct"].sum())
        num_answered = int(extra[f"{run_name}_answered"].sum())
        print(
            f"  {run_name}: {num_correct}/{num_answered} answered = {100 * num_correct / num_answered:.3f}%; "
            f"over all {len(extra)} = {100 * num_correct / len(extra):.3f}%"
        )

    print("\nClaim 4: trusted and both-wrong in extra")
    print(f"  trusted: {len(extra_trusted)}; both answered and both wrong: {int(extra['both_wrong'].sum())}")

    print("\nClaim 5: accuracy on trusted items in extra")
    for run_name in DECISION_RUN_NAMES:
        num_answered = int(extra_trusted[f"{run_name}_answered"].sum())
        num_correct = int(extra_trusted[f"{run_name}_correct"].sum())
        print(f"  {run_name}: {num_correct}/{num_answered} = {100 * num_correct / num_answered:.3f}%")

    print("\nClaim 6: wrong of confident on trusted items in extra")
    extra_trusted_pairs = {
        run_name: count_wrong_of_confident(extra_trusted, run_name) for run_name in DECISION_RUN_NAMES
    }
    for run_name, pair in extra_trusted_pairs.items():
        print(f"  {run_name}: {format_pair(pair)}")

    print("\nClaim 7: Fisher tests on claim 6, raw and Holm-adjusted")
    comparisons = [("jev", "luna"), ("luna", "gemini"), ("jev", "gemini")]
    raw_p_values = [
        fisher_p_value(extra_trusted_pairs[first_run], extra_trusted_pairs[second_run])
        for first_run, second_run in comparisons
    ]
    for (first_run, second_run), raw_p, holm_p in zip(comparisons, raw_p_values, holm_adjust(raw_p_values)):
        print(f"  {first_run} vs {second_run}: raw p={raw_p:.6g}, Holm p={holm_p:.6g}")

    print("\nClaim 8: wrong of confident on all extra items")
    for run_name in DECISION_RUN_NAMES:
        print(f"  {run_name}: {format_pair(count_wrong_of_confident(extra, run_name))}")

    print("\nClaim 9: trusted extra items, DROP vs the other sources")
    for run_name in DECISION_RUN_NAMES:
        drop_pair = count_wrong_of_confident(extra_trusted[extra_trusted["source"] == "DROP"], run_name)
        other_pair = count_wrong_of_confident(extra_trusted[extra_trusted["source"] != "DROP"], run_name)
        print(
            f"  {run_name}: DROP {format_pair(drop_pair)} vs other {format_pair(other_pair)}, "
            f"Fisher p={fisher_p_value(drop_pair, other_pair):.6g}"
        )

    print("\nClaim 10: trusted extra items, wrong of confident by source")
    for run_name in DECISION_RUN_NAMES:
        parts = []
        for source in sorted(extra_trusted["source"].unique()):
            pair = count_wrong_of_confident(extra_trusted[extra_trusted["source"] == source], run_name)
            parts.append(f"{source} {pair[0]} of {pair[1]}")
        print(f"  {run_name}: " + ", ".join(parts))

    print("\nClaim 11: McNemar tests on all extra items")
    for first_run, second_run in [("jev", "luna"), ("jev", "gemini"), ("luna", "gemini")]:
        num_only_first, num_only_second, p_value = mcnemar_counts(extra, first_run, second_run)
        print(
            f"  {first_run} vs {second_run}: only {first_run}={num_only_first}, "
            f"only {second_run}={num_only_second}, p={p_value:.6g}"
        )

    print("\nClaim 12: ECE on trusted extra items (bin-edge variants)")
    for run_name in DECISION_RUN_NAMES:
        variants = []
        for lower_bound in (0.0, 0.5):
            for is_right_closed in (True, False):
                value = expected_calibration_error(
                    extra_trusted, run_name, lower_bound=lower_bound, is_right_closed=is_right_closed
                )
                closure = "(a,b]" if is_right_closed else "[a,b)"
                variants.append(f"[{lower_bound},1] {closure}: {value:.4f}")
        min_confidence = extra_trusted[f"{run_name}_confidence"].min()
        print(f"  {run_name}: " + "; ".join(variants) + f"; min confidence={min_confidence:.3f}")

    print("\nCombined sample notes")
    print(f"  combined items: {len(combined)}; duplicate ids: {int(combined.index.duplicated().sum())}")
    for run_name in RUN_NAMES:
        print(f"  first-sample not answered, {run_name}: {int((~first[f'{run_name}_answered']).sum())}")

    print("\nClaim 13: trusted items in combined")
    print(f"  trusted: {len(combined_trusted)} (first {int(first['trusted'].sum())} + extra {len(extra_trusted)})")

    print("\nClaim 14: wrong of confident on trusted combined items")
    combined_trusted_pairs = {
        run_name: count_wrong_of_confident(combined_trusted, run_name) for run_name in DECISION_RUN_NAMES
    }
    for run_name, pair in combined_trusted_pairs.items():
        print(f"  {run_name}: {format_pair(pair)}")

    print("\nClaim 15: Fisher tests on claim 14")
    combined_raw_p_values = [
        fisher_p_value(combined_trusted_pairs[first_run], combined_trusted_pairs[second_run])
        for first_run, second_run in comparisons
    ]
    for (first_run, second_run), raw_p, holm_p in zip(
        comparisons, combined_raw_p_values, holm_adjust(combined_raw_p_values)
    ):
        print(f"  {first_run} vs {second_run}: raw p={raw_p:.6g} (Holm, not claimed: {holm_p:.6g})")

    print("\nClaim 16: accuracy on all combined items")
    for run_name in DECISION_RUN_NAMES:
        num_correct = int(combined[f"{run_name}_correct"].sum())
        num_answered = int(combined[f"{run_name}_answered"].sum())
        print(
            f"  {run_name}: {num_correct}/{num_answered} answered = {100 * num_correct / num_answered:.3f}%; "
            f"over all {len(combined)} = {100 * num_correct / len(combined):.3f}%"
        )

    print("\nClaim 17: trusted combined items, DROP vs other sources, and FinanceBench")
    for run_name in DECISION_RUN_NAMES:
        drop_pair = count_wrong_of_confident(combined_trusted[combined_trusted["source"] == "DROP"], run_name)
        other_pair = count_wrong_of_confident(combined_trusted[combined_trusted["source"] != "DROP"], run_name)
        finance_pair = count_wrong_of_confident(
            combined_trusted[combined_trusted["source"] == "FinanceBench"], run_name
        )
        print(
            f"  {run_name}: DROP {drop_pair[0]} of {drop_pair[1]} vs other {other_pair[0]} of {other_pair[1]}; "
            f"FinanceBench {finance_pair[0]} of {finance_pair[1]}"
        )
    print(f"  sources in combined: {sorted(combined['source'].unique())}")


if __name__ == "__main__":
    main()
