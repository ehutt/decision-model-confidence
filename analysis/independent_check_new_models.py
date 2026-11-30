"""Independent recomputation of the 42 claims in claims_to_verify_new_models.md.

Reads only data/*.jsonl and results/<dataset>/<run>.jsonl. Run from the
decision-confidence directory:

    uv run python analysis/independent_check_new_models.py
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

DATASETS = ["proofwriter", "judgebench", "halubench"]
SHORT = {"proofwriter": "PW", "judgebench": "JB", "halubench": "HB"}
LLMS = ["opus-5.5", "sol-6.1", "luna-llm", "luna-llm-none"]
CONFIDENT = 0.95


# ---------------------------------------------------------------- loading


def load_items(dataset: str) -> pd.DataFrame:
    rows = []
    for line in Path(f"data/{dataset}.jsonl").read_text().splitlines():
        item = json.loads(line)
        row = {"id": item["id"], "expected": item["expected"], "state": item["state"]}
        row.update({f"meta_{key}": value for key, value in item["metadata"].items() if key != "proofs"})
        rows.append(row)
    return pd.DataFrame(rows).set_index("id")


def load_run(dataset: str, run: str) -> pd.DataFrame:
    """Return one row per successful call, joined to the item, indexed by id."""
    rows = []
    for line in Path(f"results/{dataset}/{run}.jsonl").read_text().splitlines():
        record = json.loads(line)
        result = record["result"]
        if "error" in result:
            continue
        usage = result.get("usage") or {}
        rows.append(
            {
                "id": record["id"],
                "label": result.get("label"),
                "confidence": result.get("confidence"),
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "latency_s": result.get("latency_s"),
            }
        )
    frame = pd.DataFrame(rows).set_index("id")
    assert frame.index.is_unique, (dataset, run)
    frame = frame.join(ITEMS[dataset], how="left")
    assert frame["expected"].notna().all(), (dataset, run)
    frame["correct"] = frame["label"] == frame["expected"]
    frame["confidence"] = frame["confidence"].astype(float)
    return frame


def num_failed(dataset: str, run: str) -> int:
    lines = Path(f"results/{dataset}/{run}.jsonl").read_text().splitlines()
    return sum("error" in json.loads(line)["result"] for line in lines)


ITEMS = {dataset: load_items(dataset) for dataset in DATASETS}
_cache: dict[tuple[str, str], pd.DataFrame] = {}


def run(dataset: str, name: str) -> pd.DataFrame:
    if (dataset, name) not in _cache:
        _cache[(dataset, name)] = load_run(dataset, name)
    return _cache[(dataset, name)]


# ---------------------------------------------------------------- statistics


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def wrong_of(frame: pd.DataFrame, mask: pd.Series) -> tuple[int, int]:
    selected = frame[mask]
    return int((~selected["correct"]).sum()), len(selected)


def wrong_of_confident(frame: pd.DataFrame, threshold: float = CONFIDENT) -> tuple[int, int]:
    return wrong_of(frame, frame["confidence"] >= threshold)


def ece(frame: pd.DataFrame, right_closed: bool = False) -> float:
    """10 equal-width bins on [0, 1]. Default bins are [lo, hi) with 1.0 in the last bin."""
    confidence = frame["confidence"].to_numpy()
    correct = frame["correct"].to_numpy().astype(float)
    if right_closed:
        bin_index = np.clip(np.ceil(confidence * 10 - 1e-12).astype(int) - 1, 0, 9)
    else:
        bin_index = np.clip(np.floor(confidence * 10 + 1e-12).astype(int), 0, 9)
    total = 0.0
    for bin_number in range(10):
        in_bin = bin_index == bin_number
        if in_bin.any():
            total += in_bin.sum() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return total / len(frame)


def auroc(correct: pd.Series, score: pd.Series) -> float:
    if correct.nunique() < 2:
        return float("nan")
    return roc_auc_score(correct.astype(int), score)


def fisher(wrong_a: int, total_a: int, wrong_b: int, total_b: int) -> float:
    return stats.fisher_exact([[wrong_a, total_a - wrong_a], [wrong_b, total_b - wrong_b]])[1]


def mcnemar(frame_a: pd.DataFrame, frame_b: pd.DataFrame) -> tuple[int, int, float]:
    """Exact McNemar on items both runs answered. Returns (a only right, b only right, p)."""
    shared = frame_a.index.intersection(frame_b.index)
    a_correct = frame_a.loc[shared, "correct"]
    b_correct = frame_b.loc[shared, "correct"]
    a_only = int((a_correct & ~b_correct).sum())
    b_only = int((~a_correct & b_correct).sum())
    p_value = stats.binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return a_only, b_only, p_value


def majority_first_tie(labels: list[str]) -> str:
    """Most common label; ties go to the label that appears first in the list."""
    counts = Counter(labels)
    top = max(counts.values())
    return next(label for label in labels if counts[label] == top)


def pair_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per JudgeBench pair with the orig and swap labels and correctness."""
    wide = frame.pivot(index="meta_pair_id", columns="meta_order", values=["label", "correct"])
    return wide.dropna()


def order_stats(frame: pd.DataFrame, first_label: str = "A") -> dict[str, float]:
    pairs = pair_table(frame)
    same = pairs[("label", "orig")] == pairs[("label", "swap")]
    first_first = same & (pairs[("label", "orig")] == first_label)
    both_wrong = (~pairs[("correct", "orig")].astype(bool)) & (~pairs[("correct", "swap")].astype(bool))
    return {
        "share_first": (frame["label"] == first_label).mean(),
        "num_pairs": len(pairs),
        "same_letter": int(same.sum()),
        "first_first": int(first_first.sum()),
        "second_second": int((same & ~first_first).sum()),
        "both_wrong": int(both_wrong.sum()),
    }


def statement_is_negated(state: str) -> bool:
    statement = state.rsplit("Statement: ", 1)[1]
    return re.search(r"\bnot\b", statement) is not None


def mean_cost_per_1000(frame: pd.DataFrame, input_price: float, output_price: float) -> float:
    cost = frame["input_tokens"] * input_price / 1e6 + frame["output_tokens"] * output_price / 1e6
    return 1000 * cost.mean()


def repeat_table(dataset: str, llm: str) -> pd.DataFrame:
    """Items where the self-report run and all five label-only runs succeeded."""
    base = run(dataset, llm)
    votes = [run(dataset, f"{llm}-vote{vote_number}") for vote_number in range(1, 6)]
    shared = base.index
    for vote in votes:
        shared = shared.intersection(vote.index)
    table = base.loc[shared, ["label", "confidence", "expected", "correct"]].copy()
    for vote_number, vote in enumerate(votes, start=1):
        table[f"vote{vote_number}"] = vote.loc[shared, "label"]
    vote_columns = [f"vote{vote_number}" for vote_number in range(1, 6)]
    vote_labels = table[vote_columns]
    table["num_matching"] = vote_labels.eq(table["label"], axis=0).sum(axis=1)
    table["matching_share"] = table["num_matching"] / 5
    table["votes_unanimous"] = vote_labels.nunique(axis=1) == 1
    table["majority"] = [majority_first_tie(list(row)) for row in vote_labels.to_numpy()]
    table["majority_has_tie"] = [
        sorted(Counter(row).values(), reverse=True)[:2].count(max(Counter(row).values())) > 1
        for row in vote_labels.to_numpy()
    ]
    table["single_vote_accuracy"] = vote_labels.eq(table["expected"], axis=0).mean(axis=1)
    return table


def header(number: int, text: str = "") -> None:
    print(f"\n[{number}] {text}")


# ---------------------------------------------------------------- section A

header(1, "Gemini accuracy and failed calls")
for dataset in DATASETS:
    frame = run(dataset, "gemini")
    print(
        f"  {SHORT[dataset]}: acc {pct(frame['correct'].mean())}  n={len(frame)}  failed={num_failed(dataset, 'gemini')}"
    )

header(2, "Gemini wrong of top quartile")
for dataset in DATASETS:
    frame = run(dataset, "gemini")
    cutoff = frame["confidence"].quantile(0.75)
    print(f"  {SHORT[dataset]}: {wrong_of(frame, frame['confidence'] >= cutoff)}  cutoff={cutoff:.6f}")

header(3, "Gemini wrong of confident (>=0.95), then >=0.99")
for dataset in DATASETS:
    frame = run(dataset, "gemini")
    print(f"  {SHORT[dataset]}: {wrong_of_confident(frame)}   >=0.99: {wrong_of_confident(frame, 0.99)}")

header(4, "Gemini ECE and AUROC")
for dataset in DATASETS:
    frame = run(dataset, "gemini")
    print(
        f"  {SHORT[dataset]}: ECE {ece(frame):.4f} (right-closed bins {ece(frame, right_closed=True):.4f})"
        f"  AUROC {auroc(frame['correct'], frame['confidence']):.4f}"
    )

header(5, "Gemini ProofWriter by depth")
gemini_pw = run("proofwriter", "gemini")
for name, mask in [("depth 0-1", gemini_pw["meta_depth"] <= 1), ("depth 2-5", gemini_pw["meta_depth"] >= 2)]:
    subset = gemini_pw[mask]
    print(
        f"  {name}: acc {pct(subset['correct'].mean())} n={len(subset)}  wrong of confident {wrong_of_confident(subset)}"
    )

header(6, "Gemini ProofWriter errors")
errors = gemini_pw[~gemini_pw["correct"]]
print(f"  errors: {len(errors)}")
print(
    f"  answer Unknown, label True/False: {int(((errors['label'] == 'Unknown') & (errors['expected'] != 'Unknown')).sum())}"
)
print(
    f"  answer True/False, label Unknown: {int(((errors['label'] != 'Unknown') & (errors['expected'] == 'Unknown')).sum())}"
)

header(7, "Gemini ProofWriter, items labeled Unknown, positive vs negated")
gemini_unknown = gemini_pw[gemini_pw["expected"] == "Unknown"].copy()
gemini_unknown["negated"] = gemini_unknown["state"].map(statement_is_negated)
for negated in [False, True]:
    subset = gemini_unknown[gemini_unknown["negated"] == negated]
    print(f"  negated={negated}: acc {pct(subset['correct'].mean())} n={len(subset)}")

header(8, "Gemini JudgeBench order")
print(f"  {order_stats(run('judgebench', 'gemini'))}")

header(9, "gemini-reversed vs gemini; gemini-xy order")
gemini_jb = run("judgebench", "gemini")
reversed_jb = run("judgebench", "gemini-reversed").loc[gemini_jb.index]
print(
    f"  n={len(reversed_jb)} same label: {int((reversed_jb['label'] == gemini_jb['label']).sum())}"
    f"  same confidence (exact): {int((reversed_jb['confidence'] == gemini_jb['confidence']).sum())}"
    f"  max |diff|: {(reversed_jb['confidence'] - gemini_jb['confidence']).abs().max():.3g}"
)
xy_jb = run("judgebench", "gemini-xy")
print(f"  gemini-xy labels: {dict(Counter(xy_jb['label']))}")
xy_first_label = "A" if "A" in set(xy_jb["label"]) else "X"
print(f"  gemini-xy (first label {xy_first_label}): {order_stats(xy_jb, xy_first_label)}")

header(10, "gemini-rep2 vs gemini")
for dataset in ["proofwriter", "judgebench"]:
    base = run(dataset, "gemini")
    repeat = run(dataset, "gemini-rep2").loc[base.index]
    print(
        f"  {SHORT[dataset]}: n={len(base)} same label {int((repeat['label'] == base['label']).sum())}"
        f"  same confidence (exact) {int((repeat['confidence'] == base['confidence']).sum())}"
        f"  max |diff| {(repeat['confidence'] - base['confidence']).abs().max():.3g}"
    )

header(11, "Trusted HaluBench, wrong of confident")
opus_hb = run("halubench", "opus-5.5")
sol_hb = run("halubench", "sol-6.1")
both_answered = opus_hb.index.intersection(sol_hb.index)
trusted_ids = both_answered[(opus_hb.loc[both_answered, "correct"] & sol_hb.loc[both_answered, "correct"]).to_numpy()]
print(f"  trusted items: {len(trusted_ids)}")
trusted_confident: dict[str, tuple[int, int]] = {}
for model in ["jev", "luna", "gemini"]:
    frame = run("halubench", model)
    trusted = frame.loc[frame.index.intersection(trusted_ids)]
    trusted_confident[model] = wrong_of_confident(trusted)
    print(f"  {model}: {trusted_confident[model]}")
gemini_trusted = run("halubench", "gemini").loc[trusted_ids]
gemini_trusted_errors = gemini_trusted[(gemini_trusted["confidence"] >= CONFIDENT) & ~gemini_trusted["correct"]]
print(f"  Gemini confident errors by source: {dict(Counter(gemini_trusted_errors['meta_source']))}")

header(12, "HaluBench accuracy on trusted items")
for model in ["jev", "luna", "gemini"]:
    frame = run("halubench", model)
    trusted = frame.loc[frame.index.intersection(trusted_ids)]
    print(f"  {model}: {pct(trusted['correct'].mean())} n={len(trusted)}")

header(13, "Jev and Luna JudgeBench order")
for model in ["jev", "luna"]:
    print(f"  {model}: {order_stats(run('judgebench', model))}")

# ---------------------------------------------------------------- section B

LUNA_RUNS = ["luna", "luna-llm-none", "luna-llm"]

header(14, "Luna three ways: accuracy")
for dataset in DATASETS:
    print(
        f"  {SHORT[dataset]}: " + ", ".join(f"{name} {pct(run(dataset, name)['correct'].mean())}" for name in LUNA_RUNS)
    )

header(15, "Luna three ways: wrong of confident")
for dataset in DATASETS:
    print(f"  {SHORT[dataset]}: " + ", ".join(f"{name} {wrong_of_confident(run(dataset, name))}" for name in LUNA_RUNS))
    for name in LUNA_RUNS:
        num_missing = int(run(dataset, name)["confidence"].isna().sum())
        if num_missing:
            print(f"    note: {name} has {num_missing} successful calls with no confidence")

header(16, "Luna three ways: ECE")
for dataset in DATASETS:
    print(
        f"  {SHORT[dataset]}: "
        + ", ".join(
            f"{name} {ece(run(dataset, name)):.4f} (rc {ece(run(dataset, name), right_closed=True):.4f})"
            for name in LUNA_RUNS
        )
    )

header(17, "ProofWriter errors answering Unknown when label is True/False")
for name in LUNA_RUNS:
    frame = run("proofwriter", name)
    errors = frame[~frame["correct"]]
    print(
        f"  {name}: {int(((errors['label'] == 'Unknown') & (errors['expected'] != 'Unknown')).sum())} of {len(errors)}"
    )

header(18, "Luna three ways: JudgeBench order")
for name in LUNA_RUNS:
    result = order_stats(run("judgebench", name))
    print(f"  {name}: first {pct(result['share_first'])}  same letter {result['same_letter']}")

header(19, "luna confident errors where the luna-llm-none 5-vote majority is also wrong")
for dataset in DATASETS:
    luna = run(dataset, "luna")
    confident_errors = luna[(luna["confidence"] >= CONFIDENT) & ~luna["correct"]]
    votes = [run(dataset, f"luna-llm-none-vote{vote_number}") for vote_number in range(1, 6)]
    num_majority_wrong = 0
    num_with_all_votes = 0
    num_ties = 0
    for item_id, row in confident_errors.iterrows():
        if not all(item_id in vote.index for vote in votes):
            continue
        num_with_all_votes += 1
        labels = [vote.at[item_id, "label"] for vote in votes]
        counts = sorted(Counter(labels).values(), reverse=True)
        num_ties += len(counts) > 1 and counts[0] == counts[1]
        num_majority_wrong += majority_first_tie(labels) != row["expected"]
    print(
        f"  {SHORT[dataset]}: {num_majority_wrong} of {len(confident_errors)}"
        f"  (with all five votes: {num_with_all_votes}; ties: {num_ties})"
    )

header(20, "McNemar luna vs luna-llm-none")
for dataset in DATASETS:
    a_only, b_only, p_value = mcnemar(run(dataset, "luna"), run(dataset, "luna-llm-none"))
    print(f"  {SHORT[dataset]}: luna-only right {a_only}, none-only right {b_only}, p={p_value:.4g}")

header(21, "Mean latency per call (s)")
for dataset in ["proofwriter", "judgebench"]:
    print(
        f"  {SHORT[dataset]}: "
        + ", ".join(f"{name} {run(dataset, name)['latency_s'].mean():.4f}" for name in LUNA_RUNS)
    )

header(22, "JudgeBench mean cost per 1,000 answers at $0.10 in / $0.50 out")
for name in LUNA_RUNS:
    frame = run("judgebench", name)
    print(
        f"  {name}: ${mean_cost_per_1000(frame, 0.10, 0.50):.4f}"
        f"  (mean in {frame['input_tokens'].mean():.1f}, out {frame['output_tokens'].mean():.1f})"
    )

# ---------------------------------------------------------------- section C

REPEATS = {(dataset, llm): repeat_table(dataset, llm) for dataset in DATASETS for llm in LLMS}

header(23, "Items used")
for llm in LLMS:
    print(f"  {llm}: " + ", ".join(f"{SHORT[dataset]} {len(REPEATS[dataset, llm])}" for dataset in DATASETS))

header(24, "All five repeats equal the original: wrong of count")
for llm in LLMS:
    parts = []
    for dataset in DATASETS:
        table = REPEATS[dataset, llm]
        all_match = table[table["num_matching"] == 5]
        parts.append(f"{SHORT[dataset]} {int((~all_match['correct']).sum())} of {len(all_match)}")
    print(f"  {llm}: " + ", ".join(parts))

header(25, "Wrong of confident by self-report (repeat subset | all successful calls)")
for llm in ["opus-5.5", "sol-6.1"]:
    parts = []
    for dataset in DATASETS:
        parts.append(
            f"{SHORT[dataset]} {wrong_of_confident(REPEATS[dataset, llm])} | {wrong_of_confident(run(dataset, llm))}"
        )
    print(f"  {llm}: " + ", ".join(parts))

header(26, "AUROC self-report, AUROC matching share (repeat subset)")
for llm in LLMS:
    parts = []
    for dataset in DATASETS:
        table = REPEATS[dataset, llm]
        parts.append(
            f"{SHORT[dataset]} {auroc(table['correct'], table['confidence']):.4f} and"
            f" {auroc(table['correct'], table['matching_share']):.4f} (errors {int((~table['correct']).sum())})"
        )
    print(f"  {llm}: " + "; ".join(parts))

header(27, "Mean self-reported confidence: repeats unanimous among themselves vs not")
for llm in ["opus-5.5", "luna-llm-none"]:
    parts = []
    for dataset in DATASETS:
        table = REPEATS[dataset, llm]
        unanimous = table[table["votes_unanimous"]]
        split = table[~table["votes_unanimous"]]
        equal_original = table[table["num_matching"] == 5]
        not_equal_original = table[table["num_matching"] < 5]
        parts.append(
            f"{SHORT[dataset]} {unanimous['confidence'].mean():.6f} (n={len(unanimous)}) and"
            f" {split['confidence'].mean():.6f} (n={len(split)})"
            f" [alt, all five equal original: {equal_original['confidence'].mean():.4f} and"
            f" {not_equal_original['confidence'].mean():.4f}]"
        )
    print(f"  {llm}: " + "; ".join(parts))

header(28, "Accuracy of a single label-only answer, then majority of five")
for llm in LLMS:
    parts = []
    for dataset in DATASETS:
        table = REPEATS[dataset, llm]
        majority_accuracy = (table["majority"] == table["expected"]).mean()
        parts.append(
            f"{SHORT[dataset]} {pct(table['single_vote_accuracy'].mean())} and {pct(majority_accuracy)}"
            f" (ties {int(table['majority_has_tie'].sum())})"
        )
    print(f"  {llm}: " + "; ".join(parts))

header(29, "Share with self-reported confidence >= 0.95 (repeat subset | all successful calls)")
for llm in ["luna-llm-none", "luna-llm", "opus-5.5"]:
    parts = []
    for dataset in DATASETS:
        subset_share = (REPEATS[dataset, llm]["confidence"] >= CONFIDENT).mean()
        full_share = (run(dataset, llm)["confidence"] >= CONFIDENT).mean()
        parts.append(f"{SHORT[dataset]} {pct(subset_share)} | {pct(full_share)}")
    print(f"  {llm}: " + ", ".join(parts))

header(30, "JudgeBench mean cost per 1,000 answers (all successful calls | repeat subset)")
opus_jb = run("judgebench", "opus-5.5")
sol_jb = run("judgebench", "sol-6.1")
print(
    f"  opus-5.5: ${mean_cost_per_1000(opus_jb, 4, 20):.4f}"
    f" | ${mean_cost_per_1000(opus_jb.loc[REPEATS['judgebench', 'opus-5.5'].index], 4, 20):.4f}"
)
print(
    f"  sol-6.1: ${mean_cost_per_1000(sol_jb, 2, 10):.4f}"
    f" | ${mean_cost_per_1000(sol_jb.loc[REPEATS['judgebench', 'sol-6.1'].index], 2, 10):.4f}"
)
print(f"  jev: ${mean_cost_per_1000(run('judgebench', 'jev'), 0.042, 0):.4f}")
print(f"  gemini: ${mean_cost_per_1000(run('judgebench', 'gemini'), 0.10, 0):.4f}")

header(31, "JudgeBench mean latency (s) (all successful calls | repeat subset where relevant)")
for model in ["jev", "gemini"]:
    print(f"  {model}: {run('judgebench', model)['latency_s'].mean():.4f}")
for llm in ["opus-5.5", "sol-6.1"]:
    frame = run("judgebench", llm)
    print(
        f"  {llm}: {frame['latency_s'].mean():.4f} | {frame.loc[REPEATS['judgebench', llm].index, 'latency_s'].mean():.4f}"
    )

# ---------------------------------------------------------------- section D

CONF = {
    (dataset, model): wrong_of_confident(run(dataset, model))
    for dataset in DATASETS
    for model in ["jev", "luna", "gemini", "luna-llm"]
}

header(32, "Luna vs Jev, wrong of confident (Fisher)")
for dataset in DATASETS:
    luna_counts, jev_counts = CONF[dataset, "luna"], CONF[dataset, "jev"]
    print(f"  {SHORT[dataset]}: luna {luna_counts} vs jev {jev_counts}  p={fisher(*luna_counts, *jev_counts):.4g}")

header(33, "Luna vs Gemini, wrong of confident (Fisher)")
for dataset in DATASETS:
    luna_counts, gemini_counts = CONF[dataset, "luna"], CONF[dataset, "gemini"]
    print(
        f"  {SHORT[dataset]}: luna {luna_counts} vs gemini {gemini_counts}  p={fisher(*luna_counts, *gemini_counts):.4g}"
    )

header(34, "Jev vs Gemini, wrong of confident (Fisher)")
for dataset in DATASETS:
    jev_counts, gemini_counts = CONF[dataset, "jev"], CONF[dataset, "gemini"]
    print(
        f"  {SHORT[dataset]}: jev {jev_counts} vs gemini {gemini_counts}  p={fisher(*jev_counts, *gemini_counts):.4g}"
    )

header(35, "Trusted HaluBench, wrong of confident (Fisher)")
for model_a, model_b in [("jev", "luna"), ("luna", "gemini"), ("jev", "gemini")]:
    p_value = fisher(*trusted_confident[model_a], *trusted_confident[model_b])
    print(f"  {model_a} {trusted_confident[model_a]} vs {model_b} {trusted_confident[model_b]}: p={p_value:.4g}")

header(36, "Items labeled Unknown: errors on negated vs positive (Fisher)")
for model in ["jev", "gemini"]:
    frame = run("proofwriter", model)
    unknown = frame[frame["expected"] == "Unknown"].copy()
    unknown["negated"] = unknown["state"].map(statement_is_negated)
    negated_counts = wrong_of(unknown, unknown["negated"])
    positive_counts = wrong_of(unknown, ~unknown["negated"])
    print(
        f"  {model}: negated {negated_counts} vs positive {positive_counts}  p={fisher(*negated_counts, *positive_counts):.4g}"
    )

header(37, "Luna JudgeBench wrong of confident: correct response second vs first")
luna_jb = run("judgebench", "luna")
luna_jb_confident = luna_jb[luna_jb["confidence"] >= CONFIDENT]
second_counts = wrong_of(luna_jb_confident, luna_jb_confident["expected"] == "B")
first_counts = wrong_of(luna_jb_confident, luna_jb_confident["expected"] == "A")
print(f"  second {second_counts} vs first {first_counts}  p={fisher(*second_counts, *first_counts):.4g}")

header(38, "Sign test, first-first vs second-second")
for model in ["luna", "gemini", "jev"]:
    result = order_stats(run("judgebench", model))
    p_value = stats.binomtest(result["first_first"], result["first_first"] + result["second_second"], 0.5).pvalue
    print(f"  {model}: {result['first_first']} vs {result['second_second']}  p={p_value:.4g}")

header(39, "Jev wrong of confident: MMLU-Pro vs other JudgeBench categories")
jev_jb = run("judgebench", "jev")
print(f"  categories: {dict(Counter(ITEMS['judgebench']['meta_category']))}")
print(f"  sources starting with mmlu: {int(ITEMS['judgebench']['meta_source'].str.startswith('mmlu').sum())}")
jev_jb_confident = jev_jb[jev_jb["confidence"] >= CONFIDENT]
mmlu_counts = wrong_of(jev_jb_confident, jev_jb_confident["meta_category"] == "mmlu")
other_counts = wrong_of(jev_jb_confident, jev_jb_confident["meta_category"] != "mmlu")
print(f"  mmlu {mmlu_counts} vs other {other_counts}  p={fisher(*mmlu_counts, *other_counts):.4g}")

header(40, "McNemar paired accuracy")
for dataset in DATASETS:
    a_only, b_only, p_value = mcnemar(run(dataset, "jev"), run(dataset, "gemini"))
    print(
        f"  jev vs gemini {SHORT[dataset]}: jev-only {a_only}, gemini-only {b_only}, p={p_value:.4g}"
        f"  (acc jev {pct(run(dataset, 'jev')['correct'].mean())}, gemini {pct(run(dataset, 'gemini')['correct'].mean())})"
    )
a_only, b_only, p_value = mcnemar(run("halubench", "jev"), run("halubench", "luna"))
print(f"  jev vs luna HB: jev-only {a_only}, luna-only {b_only}, p={p_value:.4g}")

header(41, "luna-llm vs Jev, wrong of confident (Fisher)")
for dataset in DATASETS:
    llm_counts, jev_counts = CONF[dataset, "luna-llm"], CONF[dataset, "jev"]
    print(f"  {SHORT[dataset]}: luna-llm {llm_counts} vs jev {jev_counts}  p={fisher(*llm_counts, *jev_counts):.4g}")

header(42, "Sample size per model, two-proportion normal approximation, 80% power, alpha 0.05")
jev_wrong, jev_total = trusted_confident["jev"]
luna_wrong, luna_total = trusted_confident["luna"]
rate_jev, rate_luna = jev_wrong / jev_total, luna_wrong / luna_total
z_alpha, z_beta = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
variance_sum = rate_jev * (1 - rate_jev) + rate_luna * (1 - rate_luna)
num_unpooled = (z_alpha + z_beta) ** 2 * variance_sum / (rate_jev - rate_luna) ** 2
rate_mean = (rate_jev + rate_luna) / 2
num_pooled = (z_alpha * math.sqrt(2 * rate_mean * (1 - rate_mean)) + z_beta * math.sqrt(variance_sum)) ** 2 / (
    rate_jev - rate_luna
) ** 2
effect_size = 2 * math.asin(math.sqrt(rate_luna)) - 2 * math.asin(math.sqrt(rate_jev))
num_arcsine = 2 * ((z_alpha + z_beta) / effect_size) ** 2
print(f"  rates: jev {rate_jev:.5f}, luna {rate_luna:.5f}")
print(
    f"  unpooled variance: {num_unpooled:.0f}; pooled null variance: {num_pooled:.0f}; arcsine (Cohen h): {num_arcsine:.0f}"
)

# ---------------------------------------------------------------- section E


def phi(errors_a: pd.Series, errors_b: pd.Series) -> tuple[float, int]:
    """Pearson correlation of two 0/1 error indicators on the shared items."""
    shared = errors_a.index.intersection(errors_b.index)
    values_a = errors_a.loc[shared].astype(float)
    values_b = errors_b.loc[shared].astype(float)
    return float(np.corrcoef(values_a, values_b)[0, 1]), len(shared)


def error_indicator(dataset: str, name: str) -> pd.Series:
    return ~run(dataset, name)["correct"]


def top_quartile_errors(frame: pd.DataFrame) -> pd.DataFrame:
    cutoff = frame["confidence"].quantile(0.75)
    return frame[(frame["confidence"] >= cutoff) & ~frame["correct"]]


def flip_indicator(name: str) -> pd.Series:
    """Per JudgeBench pair: True when the run gives the same letter in both orders."""
    pairs = pair_table(run("judgebench", name))
    return pairs[("label", "orig")] == pairs[("label", "swap")]


header(43, "HaluBench without items where Opus and Sol both answered and are both wrong")
gemini_hb = run("halubench", "gemini")
both_wrong_ids = both_answered[
    (~opus_hb.loc[both_answered, "correct"] & ~sol_hb.loc[both_answered, "correct"]).to_numpy()
]
gemini_kept = gemini_hb.drop(index=both_wrong_ids)
kept_cutoff = gemini_kept["confidence"].quantile(0.75)
full_cutoff = gemini_hb["confidence"].quantile(0.75)
print(f"  removed {len(both_wrong_ids)}, kept {len(gemini_kept)}")
print(f"  accuracy {pct(gemini_kept['correct'].mean())}  wrong of confident {wrong_of_confident(gemini_kept)}")
print(
    f"  top quartile, cutoff from the 552 items: {wrong_of(gemini_kept, gemini_kept['confidence'] >= kept_cutoff)}"
    f" | cutoff from all 600: {wrong_of(gemini_kept, gemini_kept['confidence'] >= full_cutoff)}"
)

header(44, "Gemini ProofWriter AUROC by depth")
for name, mask in [("depth 0-1", gemini_pw["meta_depth"] <= 1), ("depth 2-5", gemini_pw["meta_depth"] >= 2)]:
    subset = gemini_pw[mask]
    print(f"  {name}: {auroc(subset['correct'], subset['confidence']):.4f}")

header(45, "Phi between error indicators")
for dataset, pairs_to_compare in [
    ("judgebench", [("gemini", "jev"), ("gemini", "luna")]),
    ("proofwriter", [("gemini", "luna"), ("gemini", "jev")]),
    ("halubench", [("gemini", "jev"), ("gemini", "luna")]),
]:
    for model_a, model_b in pairs_to_compare:
        value, num_shared = phi(error_indicator(dataset, model_a), error_indicator(dataset, model_b))
        print(f"  {SHORT[dataset]} {model_a} vs {model_b}: {value:.4f} (n={num_shared})")
opus_errors_jb = error_indicator("judgebench", "opus-5.5")
sol_errors_jb = error_indicator("judgebench", "sol-6.1")
frontier_shared = opus_errors_jb.index.intersection(sol_errors_jb.index)
either_frontier_wrong = opus_errors_jb.loc[frontier_shared] | sol_errors_jb.loc[frontier_shared]
value, num_shared = phi(error_indicator("judgebench", "gemini"), either_frontier_wrong)
print(f"  JB gemini vs (opus or sol wrong): {value:.4f} (n={num_shared})")

header(46, "Gemini confident answers by JudgeBench category")
gemini_jb_confident = gemini_jb[gemini_jb["confidence"] >= CONFIDENT]
for category, subset in gemini_jb_confident.groupby("meta_category"):
    print(f"  {category}: {int((~subset['correct']).sum())} wrong of {len(subset)}")

header(47, "Gemini trusted HaluBench, wrong of confident by source")
gemini_trusted_confident = gemini_trusted[gemini_trusted["confidence"] >= CONFIDENT]
for source, subset in gemini_trusted_confident.groupby("meta_source"):
    print(f"  {source}: {int((~subset['correct']).sum())} of {len(subset)}")

header(48, "Gemini ProofWriter depth 2-5, wrong of confident by label; negated Unknown answers")
gemini_deep_confident = gemini_pw[(gemini_pw["meta_depth"] >= 2) & (gemini_pw["confidence"] >= CONFIDENT)]
for column in ["expected", "label"]:
    parts = []
    for label_value in ["True", "False", "Unknown"]:
        subset = gemini_deep_confident[gemini_deep_confident[column] == label_value]
        parts.append(f"{label_value} {int((~subset['correct']).sum())} of {len(subset)}")
    print(f"  by {column}: " + ", ".join(parts))
gemini_negated_unknown = gemini_unknown[gemini_unknown["negated"]]
print(f"  negated Unknown (n={len(gemini_negated_unknown)}): {dict(Counter(gemini_negated_unknown['label']))}")

header(49, "gemini-dropin accuracy; top-quartile errors of gemini still wrong in gemini-dropin")
for dataset in ["proofwriter", "judgebench"]:
    dropin = run(dataset, "gemini-dropin")
    errors = top_quartile_errors(run(dataset, "gemini"))
    still_wrong = int((~dropin.loc[errors.index, "correct"]).sum())
    print(
        f"  {SHORT[dataset]}: dropin acc {pct(dropin['correct'].mean())} (failed {num_failed(dataset, 'gemini-dropin')})"
        f"  still wrong {still_wrong} of {len(errors)}"
    )

header(50, "Gemini JudgeBench order averaging")
gemini_jb_scored = gemini_jb.copy()
gemini_jb_scored["prob_correct"] = np.where(
    gemini_jb_scored["correct"], gemini_jb_scored["confidence"], 1 - gemini_jb_scored["confidence"]
)
pair_prob = gemini_jb_scored.groupby("meta_pair_id")["prob_correct"].agg(["mean", "count"])
assert (pair_prob["count"] == 2).all()
pair_correct = pair_prob["mean"] > 0.5
pair_confidence = np.maximum(pair_prob["mean"], 1 - pair_prob["mean"])
pair_confident = pair_confidence >= CONFIDENT
print(
    f"  pairs {len(pair_prob)}  accuracy {pct(pair_correct.mean())}"
    f"  wrong of confident ({int((~pair_correct & pair_confident).sum())}, {int(pair_confident.sum())})"
    f"  pairs with mean exactly 0.5: {int((pair_prob['mean'] == 0.5).sum())}"
)

header(51, "Gemini top-quartile errors where Opus and Sol are both correct")
for dataset in ["proofwriter", "judgebench"]:
    errors = top_quartile_errors(run(dataset, "gemini"))
    opus_frame, sol_frame = run(dataset, "opus-5.5"), run(dataset, "sol-6.1")
    num_both_correct = 0
    num_missing = 0
    for item_id in errors.index:
        if item_id not in opus_frame.index or item_id not in sol_frame.index:
            num_missing += 1
            continue
        num_both_correct += bool(opus_frame.at[item_id, "correct"] and sol_frame.at[item_id, "correct"])
    print(f"  {SHORT[dataset]}: {num_both_correct} of {len(errors)} (frontier call missing: {num_missing})")

header(52, "luna confident errors where all five frontier label-only answers are the same and correct")
for llm in ["opus-5.5", "sol-6.1"]:
    parts = []
    for dataset in ["proofwriter", "judgebench"]:
        luna = run(dataset, "luna")
        confident_errors = luna[(luna["confidence"] >= CONFIDENT) & ~luna["correct"]]
        votes = [run(dataset, f"{llm}-vote{vote_number}") for vote_number in range(1, 6)]
        num_unanimous_correct = 0
        num_missing = 0
        for item_id, row in confident_errors.iterrows():
            if not all(item_id in vote.index for vote in votes):
                num_missing += 1
                continue
            labels = {vote.at[item_id, "label"] for vote in votes}
            num_unanimous_correct += labels == {row["expected"]}
        parts.append(
            f"{SHORT[dataset]} {num_unanimous_correct} of {len(confident_errors)} (missing a vote: {num_missing})"
        )
    print(f"  {llm}: " + ", ".join(parts))

header(53, "Item AttNeg-OWA-D5-1087-q0")
ITEM_ID = "AttNeg-OWA-D5-1087-q0"
print(f"  expected: {ITEMS['proofwriter'].at[ITEM_ID, 'expected']}")
for name in ["gemini", "luna-llm-none", "luna-llm"]:
    row = run("proofwriter", name).loc[ITEM_ID]
    print(f"  {name}: {row['label']} at {row['confidence']}")
for llm in ["luna-llm-none", "luna-llm"]:
    vote_labels = [run("proofwriter", f"{llm}-vote{vote_number}").at[ITEM_ID, "label"] for vote_number in range(1, 6)]
    print(f"  {llm} votes: {vote_labels}")

header(54, "Share of answers that are confident")
for model in ["jev", "gemini"]:
    print(
        f"  {model}: "
        + ", ".join(
            f"{SHORT[dataset]} {pct((run(dataset, model)['confidence'] >= CONFIDENT).mean())}" for dataset in DATASETS
        )
    )

header(55, "ECE of self-reported confidence, answered items")
for llm in ["opus-5.5", "sol-6.1"]:
    print(
        f"  {llm}: "
        + ", ".join(
            f"{SHORT[dataset]} {ece(run(dataset, llm)):.4f} (rc {ece(run(dataset, llm), right_closed=True):.4f},"
            f" no confidence: {int(run(dataset, llm)['confidence'].isna().sum())})"
            for dataset in DATASETS
        )
    )

header(56, "McNemar paired accuracy: luna vs gemini; luna-llm-none vs luna-llm")
for model_a, model_b in [("luna", "gemini"), ("luna-llm-none", "luna-llm")]:
    for dataset in DATASETS:
        a_only, b_only, p_value = mcnemar(run(dataset, model_a), run(dataset, model_b))
        print(f"  {model_a} vs {model_b} {SHORT[dataset]}: {a_only} vs {b_only}, p={p_value:.4g}")

header(57, "McNemar on JudgeBench pair flips (same letter in both orders)")
for model_a, model_b in [("luna", "jev"), ("gemini", "jev"), ("luna", "gemini")]:
    flips_a, flips_b = flip_indicator(model_a), flip_indicator(model_b)
    shared_pairs = flips_a.index.intersection(flips_b.index)
    a_only = int((flips_a.loc[shared_pairs] & ~flips_b.loc[shared_pairs]).sum())
    b_only = int((~flips_a.loc[shared_pairs] & flips_b.loc[shared_pairs]).sum())
    p_value = stats.binomtest(a_only, a_only + b_only, 0.5).pvalue
    print(f"  {model_a} only {a_only} vs {model_b} only {b_only}  p={p_value:.4g}  (pairs {len(shared_pairs)})")

header(58, "Fisher exact tests, wrong of confident")
luna_pw = run("proofwriter", "luna")
luna_pw_confident = luna_pw[luna_pw["confidence"] >= CONFIDENT]
deep_counts = wrong_of(luna_pw_confident, luna_pw_confident["meta_depth"] >= 2)
shallow_counts = wrong_of(luna_pw_confident, luna_pw_confident["meta_depth"] <= 1)
print(f"  luna PW depth 2-5 {deep_counts} vs 0-1 {shallow_counts}  p={fisher(*deep_counts, *shallow_counts):.4g}")
for model in ["jev", "luna", "gemini"]:
    trusted = run("halubench", model).loc[trusted_ids]
    trusted_conf = trusted[trusted["confidence"] >= CONFIDENT]
    drop_counts = wrong_of(trusted_conf, trusted_conf["meta_source"] == "DROP")
    rest_counts = wrong_of(trusted_conf, trusted_conf["meta_source"] != "DROP")
    print(
        f"  trusted HB {model}: DROP {drop_counts} vs other {rest_counts}  p={fisher(*drop_counts, *rest_counts):.4g}"
    )
mmlu_counts = wrong_of(luna_jb_confident, luna_jb_confident["meta_category"] == "mmlu")
other_counts = wrong_of(luna_jb_confident, luna_jb_confident["meta_category"] != "mmlu")
print(f"  luna JB mmlu {mmlu_counts} vs other {other_counts}  p={fisher(*mmlu_counts, *other_counts):.4g}")
for dataset in DATASETS:
    luna_counts = wrong_of_confident(run(dataset, "luna"))
    none_counts = wrong_of_confident(run(dataset, "luna-llm-none"))
    print(
        f"  luna {luna_counts} vs luna-llm-none {none_counts} {SHORT[dataset]}:"
        f" p={fisher(*luna_counts, *none_counts):.4g}"
    )
