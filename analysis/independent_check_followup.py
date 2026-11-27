"""Recomputes the 15 follow-up claims from the raw data and result files.

Run from the study directory with `uv run python analysis/independent_check_followup.py`.
The script reads only `data/*.jsonl` and `results/**/*.jsonl`.
Confidence thresholds are compared in integer hundredths so that float rounding can't move a count.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

STUDY_DIR = Path(__file__).resolve().parent.parent
DATASET_NAMES = ["proofwriter", "judgebench", "halubench"]
MAIN_RUN_NAMES = ["jev", "luna", "opus-5.5", "sol-6.1"]
JUDGEBENCH_VARIANT_RUN_NAMES = ["luna", "luna-reversed", "luna-xy", "jev", "jev-reversed", "jev-xy"]
NUM_ECE_BINS = 10
NUM_FOLDS = 5
FOLD_SEEDS = list(range(20))
CLIP_EPSILONS = [1e-6, 1e-4, 2e-4, 1e-3, 1e-2]


def read_jsonl(path: Path) -> list[dict]:
    """Returns one parsed object per non-empty line of a JSON Lines file."""
    with path.open() as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def load_items(dataset_name: str) -> pd.DataFrame:
    """Returns the items of a dataset, indexed by item ID, with the metadata fields the claims use."""
    item_records = []
    for item in read_jsonl(STUDY_DIR / "data" / f"{dataset_name}.jsonl"):
        metadata = item.get("metadata") or {}
        item_records.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "depth": metadata.get("depth"),
                "pair_id": metadata.get("pair_id"),
                "order": metadata.get("order"),
            }
        )
    items = pd.DataFrame(item_records).set_index("id")
    assert items.index.is_unique, f"duplicate item IDs in {dataset_name}"
    return items


def load_run(dataset_name: str, run_name: str, items: pd.DataFrame) -> pd.DataFrame:
    """Returns one row per item for a run, aligned to `items`.

    Columns: `answered` (False for a failed call), `label`, `confidence`, `confidence_cents`
    (confidence in integer hundredths, -1 for a failed call), and `correct` (False for a failed call).
    """
    result_records = []
    for line_record in read_jsonl(STUDY_DIR / "results" / dataset_name / f"{run_name}.jsonl"):
        result = line_record["result"]
        is_answered = "error" not in result
        result_records.append(
            {
                "id": line_record["id"],
                "answered": is_answered,
                "label": result.get("label") if is_answered else None,
                "confidence": float(result["confidence"]) if is_answered else np.nan,
            }
        )
    run = pd.DataFrame(result_records).set_index("id")
    assert run.index.is_unique, f"duplicate result IDs in {dataset_name}/{run_name}"
    assert set(run.index) == set(items.index), f"ID mismatch in {dataset_name}/{run_name}"
    run = run.loc[items.index].join(items)
    scaled_confidence = run["confidence"] * 100
    # Sol reports confidences such as 0.995, but no claim thresholds Sol's confidence.
    if run_name.startswith(("jev", "luna")):
        assert (scaled_confidence.dropna() - scaled_confidence.dropna().round()).abs().max() < 1e-6
    run["confidence_cents"] = scaled_confidence.round().fillna(-1).astype(int)
    run["correct"] = run["answered"] & (run["label"] == run["expected"])
    return run


def accuracy_percent(run: pd.DataFrame) -> float:
    """Returns the accuracy over answered rows, in percent."""
    answered_rows = run[run["answered"]]
    return 100 * float(answered_rows["correct"].mean())


def count_wrong_at_or_above(run: pd.DataFrame, threshold_cents: int) -> tuple[int, int]:
    """Returns (wrong answers, all answers) among answered rows at or above a confidence threshold."""
    confident_rows = run[run["answered"] & (run["confidence_cents"] >= threshold_cents)]
    return int((~confident_rows["correct"]).sum()), len(confident_rows)


def compute_auroc(run: pd.DataFrame) -> float:
    """Returns the AUROC of confidence as a predictor of the run's own correctness."""
    answered_rows = run[run["answered"]]
    return float(roc_auc_score(answered_rows["correct"].astype(int), answered_rows["confidence"]))


def compute_rank_auroc(run: pd.DataFrame) -> float:
    """Returns the AUROC from average ranks, as a cross-check on scikit-learn."""
    answered_rows = run[run["answered"]]
    confidence_ranks = answered_rows["confidence"].rank(method="average")
    num_correct = int(answered_rows["correct"].sum())
    num_wrong = len(answered_rows) - num_correct
    rank_sum_correct = float(confidence_ranks[answered_rows["correct"]].sum())
    return (rank_sum_correct - num_correct * (num_correct + 1) / 2) / (num_correct * num_wrong)


def compute_ece(*, bin_indices: np.ndarray, predicted: np.ndarray, correct: np.ndarray) -> float:
    """Returns the size-weighted mean of |accuracy - mean predicted probability| over bins."""
    weighted_gap_sum = 0.0
    for bin_index in range(NUM_ECE_BINS):
        in_bin = bin_indices == bin_index
        if in_bin.any():
            weighted_gap_sum += in_bin.sum() * abs(correct[in_bin].mean() - predicted[in_bin].mean())
    return float(weighted_gap_sum / len(predicted))


def compute_raw_ece(run: pd.DataFrame, *, right_closed_bins: bool) -> float:
    """Returns the ECE of raw confidence, binning on integer hundredths.

    With `right_closed_bins` false the bins are [0, 0.1), ..., [0.9, 1.0]. With it true they are
    [0, 0.1], (0.1, 0.2], ..., (0.9, 1.0].
    """
    answered_rows = run[run["answered"]]
    confidence_cents = answered_rows["confidence_cents"].to_numpy()
    if right_closed_bins:
        bin_indices = np.clip((confidence_cents + 9) // 10 - 1, 0, NUM_ECE_BINS - 1)
    else:
        bin_indices = np.clip(confidence_cents // 10, 0, NUM_ECE_BINS - 1)
    return compute_ece(
        bin_indices=bin_indices,
        predicted=answered_rows["confidence"].to_numpy(),
        correct=answered_rows["correct"].to_numpy().astype(float),
    )


def compute_phi(first_indicator: pd.Series, second_indicator: pd.Series) -> float:
    """Returns the Pearson correlation of two 0/1 indicators."""
    return float(np.corrcoef(first_indicator.astype(float), second_indicator.astype(float))[0, 1])


def recalibrate_with_cross_validation(
    run: pd.DataFrame,
    *,
    fold_seed: int | None,
    group_by_pair: bool,
    stratify: bool,
    clip_epsilon: float,
    inverse_regularization: float | None,
) -> dict[str, float]:
    """Fits correctness on the log-odds of confidence per fold and scores the held-out predictions.

    A `fold_seed` of None uses unshuffled folds. An `inverse_regularization` of None fits without a penalty.
    """
    answered_rows = run[run["answered"]]
    clipped_confidence = answered_rows["confidence"].clip(clip_epsilon, 1 - clip_epsilon).to_numpy()
    log_odds = np.log(clipped_confidence / (1 - clipped_confidence)).reshape(-1, 1)
    correct = answered_rows["correct"].to_numpy().astype(int)
    groups = answered_rows["pair_id"].to_numpy() if group_by_pair else None
    shuffle = fold_seed is not None
    if group_by_pair and stratify:
        splitter = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=shuffle, random_state=fold_seed)
    elif group_by_pair:
        splitter = GroupKFold(n_splits=NUM_FOLDS, shuffle=shuffle, random_state=fold_seed)
    elif stratify:
        splitter = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=shuffle, random_state=fold_seed)
    else:
        splitter = KFold(n_splits=NUM_FOLDS, shuffle=shuffle, random_state=fold_seed)
    held_out_predictions = np.full(len(correct), np.nan)
    for train_positions, test_positions in splitter.split(log_odds, correct, groups):
        penalty_strength = np.inf if inverse_regularization is None else inverse_regularization
        model = LogisticRegression(C=penalty_strength, max_iter=1000)
        model.fit(log_odds[train_positions], correct[train_positions])
        held_out_predictions[test_positions] = model.predict_proba(log_odds[test_positions])[:, 1]
    assert not np.isnan(held_out_predictions).any()
    bin_indices = np.clip(np.floor(held_out_predictions * NUM_ECE_BINS).astype(int), 0, NUM_ECE_BINS - 1)
    return {
        "ece": compute_ece(bin_indices=bin_indices, predicted=held_out_predictions, correct=correct.astype(float)),
        "auroc": float(roc_auc_score(correct, held_out_predictions)),
        "num_at_or_above_095": float((held_out_predictions >= 0.95).sum()),
        "max_prediction": float(held_out_predictions.max()),
    }


def collect_recalibration_metrics(run: pd.DataFrame, *, group_by_pair: bool) -> pd.DataFrame:
    """Returns one row of recalibration metrics per fold scheme, seed, clip, and penalty.

    The claim doesn't say how to clip a confidence of 1.0 before taking log-odds, so the grid covers
    several clips. Each clip gets 84 fits: 21 fold assignments, stratified or not, penalized or not.
    """
    metric_records = []
    for clip_epsilon in CLIP_EPSILONS:
        for stratify in [False, True]:
            for fold_seed in [None, *FOLD_SEEDS]:
                for inverse_regularization in [None, 1.0]:
                    fold_metrics = recalibrate_with_cross_validation(
                        run,
                        fold_seed=fold_seed,
                        group_by_pair=group_by_pair,
                        stratify=stratify,
                        clip_epsilon=clip_epsilon,
                        inverse_regularization=inverse_regularization,
                    )
                    metric_records.append({"clip_epsilon": clip_epsilon, **fold_metrics})
    return pd.DataFrame(metric_records)


def count_pairs_correct_in_one_order(run: pd.DataFrame, *, drop_pairs_with_failed_call: bool) -> int:
    """Returns the number of JudgeBench pairs that the run gets right in exactly one of the two orders."""
    rows = run
    if drop_pairs_with_failed_call:
        failed_pair_ids = set(run.loc[~run["answered"], "pair_id"])
        rows = run[~run["pair_id"].isin(failed_pair_ids)]
    num_correct_per_pair = rows.groupby("pair_id")["correct"].sum()
    return int((num_correct_per_pair == 1).sum())


def average_over_orders(run: pd.DataFrame) -> dict[str, float]:
    """Returns pair-level accuracy and confident-wrong counts after averaging the two orders of each pair.

    Works in integer hundredths. The per-pair sum of the two probabilities of the correct response is in
    [0, 200], so a mean above 0.5 is a sum above 100 and a pair confidence of 0.95 is a sum of 190.
    """
    assert run["answered"].all()
    correct_response_cents = run["confidence_cents"].where(run["correct"], 100 - run["confidence_cents"])
    cents_sum_per_pair = correct_response_cents.groupby(run["pair_id"]).sum()
    assert (run.groupby("pair_id").size() == 2).all()
    pair_is_correct = cents_sum_per_pair > 100
    pair_confidence_sum = np.maximum(cents_sum_per_pair, 200 - cents_sum_per_pair)
    is_confident_pair = pair_confidence_sum >= 190
    return {
        "num_pairs": float(len(cents_sum_per_pair)),
        "pair_accuracy_percent": 100 * float(pair_is_correct.mean()),
        "num_ties": float((cents_sum_per_pair == 100).sum()),
        "num_confident_pairs": float(is_confident_pair.sum()),
        "num_confident_wrong_pairs": float((is_confident_pair & ~pair_is_correct).sum()),
    }


def band_accuracy_percent(run: pd.DataFrame) -> tuple[float, int, int]:
    """Returns (accuracy in percent, correct, total) for answers with confidence in [0.95, 0.99)."""
    band_rows = run[run["answered"] & run["confidence_cents"].between(95, 98)]
    num_correct = int(band_rows["correct"].sum())
    return 100 * num_correct / len(band_rows), num_correct, len(band_rows)


def main() -> None:
    """Prints the recomputed values for each claim."""
    items_by_dataset = {dataset_name: load_items(dataset_name) for dataset_name in DATASET_NAMES}
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for dataset_name in DATASET_NAMES:
        run_names = list(MAIN_RUN_NAMES)
        if dataset_name == "judgebench":
            run_names += [name for name in JUDGEBENCH_VARIANT_RUN_NAMES if name not in MAIN_RUN_NAMES]
        runs[dataset_name] = {
            run_name: load_run(dataset_name, run_name, items_by_dataset[dataset_name]) for run_name in run_names
        }
    for dataset_runs in runs.values():
        for run in dataset_runs.values():
            if run["answered"].sum() > run["correct"].sum() > 0:
                assert abs(compute_auroc(run) - compute_rank_auroc(run)) < 1e-9

    halubench = runs["halubench"]
    proofwriter = runs["proofwriter"]
    judgebench = runs["judgebench"]

    # Claim 1
    halubench_accuracies = ", ".join(
        f"{run_name} {accuracy_percent(halubench[run_name]):.3f}% (n={int(halubench[run_name]['answered'].sum())})"
        for run_name in MAIN_RUN_NAMES
    )
    num_opus_failed = int((~halubench["opus-5.5"]["answered"]).sum())
    print(f"claim 01: HaluBench accuracy {halubench_accuracies}; opus failed calls {num_opus_failed}")

    # Claim 2
    opus_halubench = halubench["opus-5.5"]
    sol_halubench = halubench["sol-6.1"]
    both_answered = opus_halubench["answered"] & sol_halubench["answered"]
    both_correct = both_answered & opus_halubench["correct"] & sol_halubench["correct"]
    both_wrong_answered = both_answered & ~opus_halubench["correct"] & ~sol_halubench["correct"]
    both_wrong_failed_as_wrong = ~opus_halubench["correct"] & ~sol_halubench["correct"]
    print(
        f"claim 02: of {len(opus_halubench)} items, both answered and wrong {int(both_wrong_answered.sum())}; "
        f"counting failed calls as wrong {int(both_wrong_failed_as_wrong.sum())}; "
        f"both answered and correct {int(both_correct.sum())}"
    )

    # Claim 3
    claim_3_parts = []
    for run_name in ["jev", "luna"]:
        agreed_rows = halubench[run_name][both_correct]
        wrong_095, total_095 = count_wrong_at_or_above(agreed_rows, 95)
        wrong_099, total_099 = count_wrong_at_or_above(agreed_rows, 99)
        claim_3_parts.append(
            f"{run_name} accuracy {accuracy_percent(agreed_rows):.2f}%, "
            f">=0.95 wrong {wrong_095}/{total_095}, >=0.99 wrong {wrong_099}/{total_099}"
        )
    print(f"claim 03: on the {int(both_correct.sum())} agreed items: " + "; ".join(claim_3_parts))

    # Claim 4
    claim_4_parts = []
    for run_name in ["jev", "luna"]:
        wrong_095, total_095 = count_wrong_at_or_above(halubench[run_name], 95)
        claim_4_parts.append(f"{run_name} wrong {wrong_095}/{total_095}")
    print("claim 04: HaluBench all items at >=0.95: " + "; ".join(claim_4_parts))

    # Claims 5 and 6
    depth_slices = [("05", "depth 0-1", [0, 1]), ("06", "depth 2-5", [2, 3, 4, 5])]
    for claim_number, slice_name, depths in depth_slices:
        slice_parts = []
        num_slice_items = 0
        for run_name in ["luna", "jev"]:
            slice_rows = proofwriter[run_name][proofwriter[run_name]["depth"].isin(depths)]
            num_slice_items = len(slice_rows)
            wrong_095, total_095 = count_wrong_at_or_above(slice_rows, 95)
            slice_parts.append(
                f"{run_name} accuracy {accuracy_percent(slice_rows):.2f}%, >=0.95 wrong {wrong_095}/{total_095}, "
                f"AUROC {compute_auroc(slice_rows):.4f}"
            )
        print(f"claim {claim_number}: ProofWriter {slice_name} ({num_slice_items} items): " + "; ".join(slice_parts))

    # Claim 7
    claim_7_parts = []
    for run_name in ["luna", "jev"]:
        error_rows = proofwriter[run_name][~proofwriter[run_name]["correct"]]
        says_unknown_for_definite = (error_rows["label"] == "Unknown") & error_rows["expected"].isin(["True", "False"])
        says_definite_for_unknown = error_rows["label"].isin(["True", "False"]) & (error_rows["expected"] == "Unknown")
        num_flipped = len(error_rows) - int(says_unknown_for_definite.sum()) - int(says_definite_for_unknown.sum())
        claim_7_parts.append(
            f"{run_name} errors {len(error_rows)}: Unknown for True/False {int(says_unknown_for_definite.sum())}, "
            f"True/False for Unknown {int(says_definite_for_unknown.sum())}, True<->False {num_flipped}"
        )
    print("claim 07: " + "; ".join(claim_7_parts))

    # Claim 8
    for run_name in JUDGEBENCH_VARIANT_RUN_NAMES:
        variant_run = judgebench[run_name]
        answered_rows = variant_run[variant_run["answered"]]
        share_label_a = 100 * float((answered_rows["label"] == "A").mean())
        num_one_order_failed_as_wrong = count_pairs_correct_in_one_order(variant_run, drop_pairs_with_failed_call=False)
        num_one_order_pair_dropped = count_pairs_correct_in_one_order(variant_run, drop_pairs_with_failed_call=True)
        print(
            f"claim 08: {run_name}: label A {share_label_a:.3f}% (n={len(answered_rows)}); "
            f"one-order pairs {num_one_order_failed_as_wrong} (failed call as wrong) / "
            f"{num_one_order_pair_dropped} (pair dropped); accuracy {accuracy_percent(variant_run):.3f}%; "
            f"failed calls {int((~variant_run['answered']).sum())}"
        )

    # Claim 9
    claim_9_parts = []
    for run_name in ["luna-reversed", "luna-xy", "jev-reversed", "jev-xy"]:
        answered_rows = judgebench[run_name][judgebench[run_name]["answered"]]
        confidence_quantile = float(answered_rows["confidence"].quantile(0.75))
        top_quartile_rows = answered_rows[answered_rows["confidence"] >= confidence_quantile]
        num_wrong = int((~top_quartile_rows["correct"]).sum())
        claim_9_parts.append(f"{run_name} q75={confidence_quantile:.4f} wrong {num_wrong}/{len(top_quartile_rows)}")
    print("claim 09: top quartile: " + "; ".join(claim_9_parts))

    # Claim 10
    claim_10_parts = []
    for run_name in ["luna", "jev"]:
        averaged = average_over_orders(judgebench[run_name])
        claim_10_parts.append(
            f"{run_name} pair accuracy {averaged['pair_accuracy_percent']:.2f}% of {averaged['num_pairs']:.0f} pairs "
            f"(ties at 0.5: {averaged['num_ties']:.0f}), >=0.95 wrong "
            f"{averaged['num_confident_wrong_pairs']:.0f}/{averaged['num_confident_pairs']:.0f}"
        )
    print("claim 10: order averaging: " + "; ".join(claim_10_parts))

    # Claim 11
    recalibration_targets = [("proofwriter", proofwriter["luna"], False), ("judgebench", judgebench["luna"], True)]
    for dataset_name, luna_run, group_by_pair in recalibration_targets:
        raw_ece_left_closed = compute_raw_ece(luna_run, right_closed_bins=False)
        raw_ece_right_closed = compute_raw_ece(luna_run, right_closed_bins=True)
        print(
            f"claim 11: luna {dataset_name}: raw ECE {raw_ece_left_closed:.4f} ([a,b) bins) / "
            f"{raw_ece_right_closed:.4f} ((a,b] bins); raw AUROC {compute_auroc(luna_run):.4f}; "
            f"raw answers at confidence 1.0: {int((luna_run['confidence_cents'] == 100).sum())}"
        )
        metrics = collect_recalibration_metrics(luna_run, group_by_pair=group_by_pair)
        for clip_epsilon, clip_metrics in metrics.groupby("clip_epsilon"):
            ece_values = clip_metrics["ece"]
            share_in_claimed_range = 100 * float(ece_values.between(0.02, 0.04).mean())
            num_confident = clip_metrics["num_at_or_above_095"]
            print(
                f"claim 11: luna {dataset_name} recalibrated, clip {clip_epsilon:g}, {len(clip_metrics)} fits: "
                f"ECE min {ece_values.min():.4f} median {ece_values.median():.4f} max {ece_values.max():.4f} "
                f"({share_in_claimed_range:.0f}% of fits in [0.02, 0.04]); "
                f"AUROC {clip_metrics['auroc'].min():.4f}-{clip_metrics['auroc'].max():.4f}; "
                f"answers >=0.95 min {num_confident.min():.0f} median {num_confident.median():.0f} "
                f"max {num_confident.max():.0f}"
            )
    _, num_jev_raw_confident = count_wrong_at_or_above(proofwriter["jev"], 95)
    _, num_luna_raw_confident = count_wrong_at_or_above(proofwriter["luna"], 95)
    print(
        f"claim 11: ProofWriter raw answers at >=0.95: jev {num_jev_raw_confident} of {len(proofwriter['jev'])}, "
        f"luna {num_luna_raw_confident} of {len(proofwriter['luna'])}"
    )

    # Claim 12
    band_sources = [
        ("halubench agreed items", {name: halubench[name][both_correct] for name in ["jev", "luna"]}),
        ("judgebench", judgebench),
        ("proofwriter", proofwriter),
    ]
    claim_12_parts = []
    for source_name, source_runs in band_sources:
        for run_name in ["jev", "luna"]:
            band_accuracy, num_band_correct, num_band_total = band_accuracy_percent(source_runs[run_name])
            claim_12_parts.append(
                f"{source_name} {run_name} {band_accuracy:.2f}% ({num_band_correct}/{num_band_total})"
            )
    print("claim 12: accuracy in [0.95, 0.99): " + "; ".join(claim_12_parts))

    # Claim 13
    opus_answered = judgebench["opus-5.5"]["answered"]
    assert all(judgebench[run_name]["answered"][opus_answered].all() for run_name in MAIN_RUN_NAMES)
    wrong_by_run = {run_name: ~judgebench[run_name]["correct"][opus_answered] for run_name in MAIN_RUN_NAMES}
    frontier_wrong = wrong_by_run["opus-5.5"] | wrong_by_run["sol-6.1"]
    claim_13_parts = [f"n={int(opus_answered.sum())}, F count {int(frontier_wrong.sum())}"]
    for run_name in ["jev", "luna"]:
        run_wrong = wrong_by_run[run_name]
        share_given_wrong = 100 * float(frontier_wrong[run_wrong].mean())
        share_given_right = 100 * float(frontier_wrong[~run_wrong].mean())
        claim_13_parts.append(
            f"phi({run_name},F) {compute_phi(run_wrong, frontier_wrong):.4f}, "
            f"P(F|{run_name} wrong) {share_given_wrong:.2f}% ({int(frontier_wrong[run_wrong].sum())}/"
            f"{int(run_wrong.sum())}), P(F|{run_name} right) {share_given_right:.2f}% "
            f"({int(frontier_wrong[~run_wrong].sum())}/{int((~run_wrong).sum())})"
        )
    claim_13_parts.append(f"phi(opus,sol) {compute_phi(wrong_by_run['opus-5.5'], wrong_by_run['sol-6.1']):.4f}")
    print("claim 13: " + "; ".join(claim_13_parts))

    # Claim 14
    claim_14_parts = []
    for dataset_name in DATASET_NAMES:
        jev_wrong = ~runs[dataset_name]["jev"]["correct"]
        luna_wrong = ~runs[dataset_name]["luna"]["correct"]
        claim_14_parts.append(f"{dataset_name} {compute_phi(jev_wrong, luna_wrong):.4f}")
    print("claim 14: phi(jev errors, luna errors): " + "; ".join(claim_14_parts))

    # Claim 15
    item_counts = {dataset_name: len(items_by_dataset[dataset_name]) for dataset_name in DATASET_NAMES}
    print(f"claim 15: item counts {item_counts}, total {sum(item_counts.values())}")


if __name__ == "__main__":
    main()
