"""Independent recomputation of the 15 claims in claims_to_verify.md.

Reads only data/*.jsonl and results/<dataset>/<run>.jsonl.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["proofwriter", "judgebench"]
MAIN_RUNS = {"jev": "jev", "luna": "luna", "opus": "opus-5.5", "sol": "sol-6.1"}
EXTRA_RUNS = ["jev-rep2", "jev-dropin", "luna-rep2", "luna-dropin"]


def load_items(dataset: str) -> pd.DataFrame:
    rows = []
    for line in (ROOT / "data" / f"{dataset}.jsonl").open():
        item = json.loads(line)
        metadata = item["metadata"]
        rows.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "depth": metadata.get("depth"),
                "pair_id": metadata.get("pair_id"),
                "order": metadata.get("order"),
            }
        )
    frame = pd.DataFrame(rows)
    assert frame["id"].is_unique
    return frame


def load_run(dataset: str, run: str, items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for line in (ROOT / "results" / dataset / f"{run}.jsonl").open():
        record = json.loads(line)
        result = record["result"]
        rows.append(
            {
                "id": record["id"],
                "label": result.get("label"),
                "confidence": result.get("confidence"),
                "failed": "error" in result,
            }
        )
    frame = pd.DataFrame(rows)
    assert frame["id"].is_unique
    merged = items.merge(frame, on="id", how="left", validate="one_to_one")
    assert merged["label"].notna().sum() + merged["failed"].sum() == len(items), (dataset, run)
    merged["correct"] = merged["label"] == merged["expected"]
    return merged


ITEMS = {dataset: load_items(dataset) for dataset in DATASETS}
RUNS = {
    dataset: {run: load_run(dataset, run, ITEMS[dataset]) for run in list(MAIN_RUNS.values()) + EXTRA_RUNS}
    for dataset in DATASETS
}


def ok(dataset: str, model: str) -> pd.DataFrame:
    """Rows of the main run for a model with failed calls dropped."""
    frame = RUNS[dataset][MAIN_RUNS.get(model, model)]
    return frame[~frame["failed"]]


def top_quartile(dataset: str, model: str) -> tuple[float, pd.DataFrame]:
    frame = ok(dataset, model)
    cutoff = frame["confidence"].quantile(0.75)
    return cutoff, frame[frame["confidence"] >= cutoff]


def header(text: str) -> None:
    print(f"\n=== {text} ===")


# ---------------------------------------------------------------- claim 1
header("1 accuracy")
for model in MAIN_RUNS:
    for dataset in DATASETS:
        full = RUNS[dataset][MAIN_RUNS[model]]
        frame = ok(dataset, model)
        print(
            f"{model:5s} {dataset:11s} acc={100 * frame['correct'].mean():.2f}% "
            f"({frame['correct'].sum()}/{len(frame)}) failed={int(full['failed'].sum())} "
            f"acc_counting_failed_as_wrong={100 * full['correct'].sum() / len(full):.2f}%"
        )

# ---------------------------------------------------------------- claim 2
header("2 top quartile cutoff / n / wrong")
for model in MAIN_RUNS:
    for dataset in DATASETS:
        cutoff, top = top_quartile(dataset, model)
        frame = ok(dataset, model)
        strictly_above = int((frame["confidence"] > cutoff).sum())
        print(
            f"{model:5s} {dataset:11s} cutoff={cutoff!r} n={len(top)} wrong={int((~top['correct']).sum())} "
            f"(strictly above cutoff: {strictly_above}; n_valid={len(frame)})"
        )

# ---------------------------------------------------------------- claim 3
header("3 wrong at confidence >= 0.99")
for model in MAIN_RUNS:
    for dataset in DATASETS:
        frame = ok(dataset, model)
        high = frame[frame["confidence"] >= 0.99]
        high_rounded = frame[frame["confidence"].round(6) >= 0.99]
        print(
            f"{model:5s} {dataset:11s} wrong={int((~high['correct']).sum())} of {len(high)} "
            f"(rounded-compare n={len(high_rounded)})"
        )

# ---------------------------------------------------------------- claim 4
header("4 thresholds")
frame = ok("proofwriter", "jev")
high = frame[frame["confidence"] >= 0.90]
print(f"jev proofwriter >=0.90: wrong={int((~high['correct']).sum())} of {len(high)}")
for dataset in DATASETS:
    frame = ok(dataset, "opus")
    high = frame[frame["confidence"] >= 0.95]
    print(f"opus {dataset} >=0.95: wrong={int((~high['correct']).sum())} of {len(high)}")

# ---------------------------------------------------------------- claim 5
header("5 luna proofwriter top quartile by depth")
_, luna_pw_top = top_quartile("proofwriter", "luna")
by_depth = luna_pw_top.groupby("depth")["correct"].agg(correct="sum", n="count")
by_depth["wrong"] = by_depth["n"] - by_depth["correct"]
print(by_depth[["correct", "wrong"]].to_string())
luna_pw_wrong = luna_pw_top[~luna_pw_top["correct"]]
print("labels of wrong:", luna_pw_wrong["label"].value_counts().to_dict())
print("expected of wrong:", luna_pw_wrong["expected"].value_counts().to_dict())

# ---------------------------------------------------------------- claim 6
header("6 luna proofwriter accuracy / mean confidence by depth")
frame = ok("proofwriter", "luna")
print(
    frame.groupby("depth")
    .agg(n=("correct", "count"), acc=("correct", "mean"), mean_conf=("confidence", "mean"))
    .round(4)
    .to_string()
)


def both_status(dataset: str, ids: pd.Series) -> dict[str, int]:
    opus = RUNS[dataset]["opus-5.5"].set_index("id").loc[ids]
    sol = RUNS[dataset]["sol-6.1"].set_index("id").loc[ids]
    opus_correct = opus["correct"].to_numpy()
    sol_correct = sol["correct"].to_numpy()
    return {
        "n": len(ids),
        "both_correct": int((opus_correct & sol_correct).sum()),
        "both_wrong": int((~opus_correct & ~sol_correct).sum()),
        "only_opus_correct": int((opus_correct & ~sol_correct).sum()),
        "only_sol_correct": int((~opus_correct & sol_correct).sum()),
        "opus_failed_calls_in_set": int(opus["failed"].sum()),
        "sol_failed_calls_in_set": int(sol["failed"].sum()),
    }


# ---------------------------------------------------------------- claim 7
header("7 luna 27 proofwriter top-quartile errors vs opus/sol")
print(both_status("proofwriter", luna_pw_wrong["id"]))

# ---------------------------------------------------------------- claim 8
header("8 judgebench top-quartile errors vs opus/sol")
top_errors = {}
for model in ["luna", "jev"]:
    _, top = top_quartile("judgebench", model)
    wrong = top[~top["correct"]]
    top_errors[model] = wrong
    print(model, both_status("judgebench", wrong["id"]), "labels:", wrong["label"].value_counts().to_dict())

# ---------------------------------------------------------------- claim 9
header("9 judgebench share of label A")
for model in ["luna", "jev", "opus", "sol"]:
    frame = ok("judgebench", model)
    full = RUNS["judgebench"][MAIN_RUNS[model]]
    print(
        f"{model:5s} A={int((frame['label'] == 'A').sum())}/{len(frame)} = "
        f"{100 * (frame['label'] == 'A').mean():.2f}% (over all 1240: "
        f"{100 * (full['label'] == 'A').sum() / len(full):.2f}%)"
    )


def pair_table(model: str) -> pd.DataFrame:
    frame = RUNS["judgebench"][MAIN_RUNS.get(model, model)]
    wide = frame.pivot(index="pair_id", columns="order", values=["correct", "confidence", "failed"])
    assert set(frame["order"]) == {"orig", "swap"}
    return wide


# ---------------------------------------------------------------- claim 10
header("10 judgebench pairs: flips and wrong in both orders")
print("pairs:", ITEMS["judgebench"]["pair_id"].nunique())
pair_stats = {}
for model in ["luna", "jev", "sol", "opus"]:
    wide = pair_table(model)
    any_failed = wide["failed"]["orig"].astype(bool) | wide["failed"]["swap"].astype(bool)
    valid = wide[~any_failed]
    correct_orig = valid["correct"]["orig"].astype(bool)
    correct_swap = valid["correct"]["swap"].astype(bool)
    flips = int((correct_orig != correct_swap).sum())
    both_wrong = (~correct_orig) & (~correct_swap)
    pair_stats[model] = set(both_wrong[both_wrong].index)
    print(
        f"{model:5s} valid_pairs={len(valid)} excluded_pairs={int(any_failed.sum())} flips={flips} "
        f"wrong_both={int(both_wrong.sum())} correct_both={int((correct_orig & correct_swap).sum())}"
    )

# ---------------------------------------------------------------- claim 11
header("11 wrong in both orders with confidence >= top-quartile cutoff in both orders")
for model in ["luna", "jev"]:
    cutoff, _ = top_quartile("judgebench", model)
    wide = pair_table(model)
    correct_orig = wide["correct"]["orig"].astype(bool)
    correct_swap = wide["correct"]["swap"].astype(bool)
    confident_both = (wide["confidence"]["orig"].astype(float) >= cutoff) & (
        wide["confidence"]["swap"].astype(float) >= cutoff
    )
    print(model, "cutoff", cutoff, "count", int((~correct_orig & ~correct_swap & confident_both).sum()))

# ---------------------------------------------------------------- claim 12
header("12 repeat runs")
for model in ["luna", "jev"]:
    for dataset in DATASETS:
        base = RUNS[dataset][model].set_index("id")
        repeat = RUNS[dataset][f"{model}-rep2"].set_index("id").loc[base.index]
        label_diff = base["label"] != repeat["label"]
        conf_diff = (base["confidence"] - repeat["confidence"]).abs()
        print(
            f"{model:5s} {dataset:11s} label_diff={int(label_diff.sum())}/{len(base)} "
            f"({100 * label_diff.mean():.2f}%) conf_changed={int((conf_diff > 0).sum())} "
            f"mean_abs_conf_diff={conf_diff.mean():.4f} max={conf_diff.max():.4f}"
        )

# ---------------------------------------------------------------- claim 13
header("13 drop-in runs")
for model in ["jev", "luna"]:
    dropin = RUNS["judgebench"][f"{model}-dropin"].set_index("id")
    subset = dropin.loc[top_errors[model]["id"]]
    print(f"{model}: main-run top-quartile errors={len(subset)}, wrong in dropin={int((~subset['correct']).sum())}")
frame = RUNS["proofwriter"]["luna-dropin"]
high = frame[frame["confidence"] >= 0.99]
print(f"luna-dropin proofwriter >=0.99: wrong={int((~high['correct']).sum())} of {len(high)}")

# ---------------------------------------------------------------- claim 14
header("14 pairs where both opus and sol wrong in both orders")
print("count:", len(pair_stats["opus"] & pair_stats["sol"]))
opus_wide = pair_table("opus")
refused_pairs = set(
    opus_wide.index[opus_wide["failed"]["orig"].astype(bool) | opus_wide["failed"]["swap"].astype(bool)]
)
print("opus refused pairs:", refused_pairs, "in sol wrong-both:", bool(refused_pairs & pair_stats["sol"]))

# ---------------------------------------------------------------- claim 15
header("15 accuracy by confidence bin")
BINS = [(0.6, 0.7, 0.645), (0.7, 0.8, 0.745), (0.8, 0.9, 0.845), (0.9, 0.95, 0.92), (0.95, 0.99, 0.965)]
for model in ["luna", "jev"]:
    for dataset in DATASETS:
        frame = ok(dataset, model)
        for low, high_edge, midpoint in BINS:
            in_bin = frame[(frame["confidence"] >= low) & (frame["confidence"] < high_edge)]
            accuracy = in_bin["correct"].mean() if len(in_bin) else float("nan")
            print(
                f"{model:5s} {dataset:11s} [{low},{high_edge}) n={len(in_bin):4d} acc={100 * accuracy:6.2f}% "
                f"acc-midpoint={100 * (accuracy - midpoint):+6.2f}pt "
                f"acc-mean_conf={100 * (accuracy - in_bin['confidence'].mean()):+6.2f}pt"
            )

header("confidence value granularity (for tie/float checks)")
for model in MAIN_RUNS:
    for dataset in DATASETS:
        values = np.sort(ok(dataset, model)["confidence"].unique())
        print(model, dataset, "n_unique", len(values), "max", values[-5:])
