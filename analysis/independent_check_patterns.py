"""Independent recomputation of the 13 error-pattern claims.

Written only from analysis/claims_to_verify_patterns.md. Reads data/*.jsonl and
results/<dataset>/{jev,luna,opus-5.5,sol-6.1}.jsonl. Run from the working directory:

    uv run python analysis/independent_check_patterns.py
"""

import json
import re
from pathlib import Path

import pandas as pd

CONFIDENT_THRESHOLD = 0.95
RUN_NAMES = ["jev", "luna", "opus-5.5", "sol-6.1"]


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def load_dataset(dataset_name: str) -> pd.DataFrame:
    """Returns one row per item with a label and confidence column per run.

    A failed call (a result with an `error` key) gets `<run>_ok == False`, and its
    label and confidence are left empty.
    """
    items = read_jsonl(Path("data") / f"{dataset_name}.jsonl")
    frame = pd.DataFrame(
        {
            "id": [item["id"] for item in items],
            "state": [item["state"] for item in items],
            "expected": [item["expected"] for item in items],
            "metadata": [item["metadata"] for item in items],
        }
    )
    assert frame["id"].is_unique
    for run_name in RUN_NAMES:
        results = read_jsonl(Path("results") / dataset_name / f"{run_name}.jsonl")
        result_by_id = {row["id"]: row["result"] for row in results}
        assert len(result_by_id) == len(results), f"duplicate ids in {dataset_name}/{run_name}"
        assert set(result_by_id) == set(frame["id"]), f"id mismatch in {dataset_name}/{run_name}"
        is_ok, labels, confidences = [], [], []
        for item_id in frame["id"]:
            result = result_by_id[item_id]
            failed = "error" in result
            is_ok.append(not failed)
            labels.append(None if failed else result["label"])
            confidences.append(None if failed else result["confidence"])
        frame[f"{run_name}_ok"] = is_ok
        frame[f"{run_name}_label"] = labels
        frame[f"{run_name}_confidence"] = pd.to_numeric(pd.Series(confidences), errors="coerce")
        frame[f"{run_name}_correct"] = frame[f"{run_name}_ok"] & (frame[f"{run_name}_label"] == frame["expected"])
        frame[f"{run_name}_confident"] = frame[f"{run_name}_ok"] & (
            frame[f"{run_name}_confidence"] >= CONFIDENT_THRESHOLD
        )
        frame[f"{run_name}_confident_error"] = frame[f"{run_name}_confident"] & ~frame[f"{run_name}_correct"]
        print(
            f"  loaded {dataset_name}/{run_name}: {len(results)} rows, {(~frame[f'{run_name}_ok']).sum()} failed calls"
        )
    return frame


def wrong_of_confident(frame: pd.DataFrame, run_name: str) -> str:
    num_confident = int(frame[f"{run_name}_confident"].sum())
    num_confident_errors = int(frame[f"{run_name}_confident_error"].sum())
    return f"{num_confident_errors} of {num_confident}"


def heading(claim_number: int, title: str) -> None:
    print(f"\n=== Claim {claim_number}: {title} ===")


# --------------------------------------------------------------------------- ProofWriter
print("Loading ProofWriter")
proofwriter = load_dataset("proofwriter")
proofwriter["depth"] = proofwriter["metadata"].map(lambda metadata: metadata["depth"])
proofwriter["statement"] = proofwriter["state"].map(lambda state: state.rsplit("Statement: ", 1)[1].strip())
assert proofwriter["state"].str.contains("Statement: ", regex=False).all()
# Two readings of "contains the word `not`": whole word (primary) and raw substring.
proofwriter["is_negated"] = proofwriter["statement"].map(
    lambda statement: re.search(r"\bnot\b", statement, flags=re.IGNORECASE) is not None
)
proofwriter["is_negated_substring"] = proofwriter["statement"].str.lower().str.contains("not", regex=False)
num_negation_disagreements = int((proofwriter["is_negated"] != proofwriter["is_negated_substring"]).sum())
print(f"  negation: whole-word vs substring readings disagree on {num_negation_disagreements} items")
print(f"  depth values: {sorted(proofwriter['depth'].unique().tolist())}")

heading(1, "ProofWriter, Luna confident errors")
luna_confident_errors = proofwriter[proofwriter["luna_confident_error"]]
print(f"total confident errors: {len(luna_confident_errors)}")
print(luna_confident_errors.groupby(["expected", "luna_label"]).size().to_string())

heading(2, "ProofWriter, Luna, wrong of confident by label")
deep_items = proofwriter[proofwriter["depth"].between(2, 5)]
for expected_label in ["True", "False", "Unknown"]:
    print(
        f"depth 2-5, {expected_label}: "
        f"{wrong_of_confident(deep_items[deep_items['expected'] == expected_label], 'luna')}"
    )
print(f"all depths, Unknown: {wrong_of_confident(proofwriter[proofwriter['expected'] == 'Unknown'], 'luna')}")

heading(3, "ProofWriter, Jev confident errors and confident answers by label")
jev_confident_errors = proofwriter[proofwriter["jev_confident_error"]]
print(f"total confident errors: {len(jev_confident_errors)}")
print(jev_confident_errors.groupby(["expected", "jev_label"]).size().to_string())
print("confident answers by expected label:")
print(proofwriter[proofwriter["jev_confident"]].groupby("expected").size().to_string())
print("(alternate reading) confident answers by Jev's predicted label:")
print(proofwriter[proofwriter["jev_confident"]].groupby("jev_label").size().to_string())

heading(4, "ProofWriter, Unknown items: negation split and accuracy")
unknown_items = proofwriter[proofwriter["expected"] == "Unknown"]
for negation_column in ["is_negated", "is_negated_substring"]:
    print(f"negation reading: {negation_column}")
    print(f"  Unknown items: {len(unknown_items)}")
    for is_negated, group in unknown_items.groupby(negation_column):
        kind = "negated" if is_negated else "positive"
        print(
            f"  {kind}: n={len(group)}, "
            f"jev acc={100 * group['jev_correct'].mean():.1f}% "
            f"({int(group['jev_correct'].sum())}/{int(group['jev_ok'].sum())}), "
            f"luna acc={100 * group['luna_correct'].mean():.1f}% "
            f"({int(group['luna_correct'].sum())}/{int(group['luna_ok'].sum())})"
        )

heading(5, "ProofWriter, negated Unknown items: answer distribution")
negated_unknown_items = unknown_items[unknown_items["is_negated"]]
print(f"negated Unknown items: {len(negated_unknown_items)}")
for run_name in ["jev", "luna"]:
    print(f"{run_name}: {negated_unknown_items[f'{run_name}_label'].value_counts().to_dict()}")

heading(6, "ProofWriter, label by negation")
print(pd.crosstab(proofwriter["expected"], proofwriter["is_negated"]).to_string())

# --------------------------------------------------------------------------- JudgeBench
print("\nLoading JudgeBench")
judgebench = load_dataset("judgebench")
judgebench["category"] = judgebench["metadata"].map(lambda metadata: metadata["category"])
judgebench["source"] = judgebench["metadata"].map(lambda metadata: metadata["source"])
judgebench["correct_position"] = judgebench["expected"].map({"A": "first", "B": "second"})
assert judgebench["correct_position"].notna().all()

heading(7, "JudgeBench, wrong of confident by position of the correct response")
for run_name in ["luna", "jev"]:
    for position in ["second", "first"]:
        subset = judgebench[judgebench["correct_position"] == position]
        print(f"{run_name}, correct response {position}: {wrong_of_confident(subset, run_name)}")

heading(8, "JudgeBench, wrong of confident by category")
for run_name in ["luna", "jev"]:
    for category, group in judgebench.groupby("category"):
        print(f"{run_name}, {category}: {wrong_of_confident(group, run_name)}")
    non_mmlu = judgebench[judgebench["category"] != "mmlu"]
    print(f"{run_name}, all non-mmlu categories: {wrong_of_confident(non_mmlu, run_name)}")

heading(9, "JudgeBench, confident errors by source")
print("jev confident errors by source:")
print(judgebench[judgebench["jev_confident_error"]].groupby("source").size().to_string())
mmlu_items = judgebench[judgebench["category"] == "mmlu"]
luna_mmlu_by_source = (
    mmlu_items.groupby("source")
    .agg(
        num_confident_errors=("luna_confident_error", "sum"),
        num_confident=("luna_confident", "sum"),
    )
    .astype(int)
)
luna_mmlu_by_source["error_rate"] = (
    luna_mmlu_by_source["num_confident_errors"] / luna_mmlu_by_source["num_confident"]
).round(3)
print("luna, MMLU sources, sorted by confident-error count (then by rate):")
print(luna_mmlu_by_source.sort_values(["num_confident_errors", "error_rate"], ascending=False).to_string())

# --------------------------------------------------------------------------- HaluBench
print("\nLoading HaluBench")
halubench = load_dataset("halubench")
halubench["source"] = halubench["metadata"].map(lambda metadata: metadata["source"])
print(f"  items: {len(halubench)}")

heading(10, "HaluBench, confident errors by source, all items")
for run_name in ["jev", "luna"]:
    errors = halubench[halubench[f"{run_name}_confident_error"]]
    print(f"{run_name} ({len(errors)}): {errors['source'].value_counts().to_dict()}")

heading(11, "HaluBench, confident errors by expected label, all items")
for run_name in ["jev", "luna"]:
    errors = halubench[halubench[f"{run_name}_confident_error"]]
    print(f"{run_name}: {errors['expected'].value_counts().to_dict()}")

heading(12, "HaluBench, items where Opus 5.5 and Sol 6.1 both answer and are both correct")
both_correct = halubench[
    halubench["opus-5.5_ok"] & halubench["sol-6.1_ok"] & halubench["opus-5.5_correct"] & halubench["sol-6.1_correct"]
]
print(f"items: {len(both_correct)}")
for run_name in ["jev", "luna"]:
    errors = both_correct[both_correct[f"{run_name}_confident_error"]]
    print(f"{run_name}: {len(errors)} confident errors")
    for source, group in both_correct.groupby("source"):
        print(f"  {source}: {wrong_of_confident(group, run_name)}")

heading(13, "HaluBench, the same subset, item counts by source")
print(both_correct["source"].value_counts().sort_index().to_dict())

# --------------------------------------------------------------------------- Claims 14 to 17
heading(14, "ProofWriter, Jev, wrong of confident by label, depth 2 to 5")
for expected_label in ["True", "False", "Unknown"]:
    print(
        f"depth 2-5, {expected_label}: "
        f"{wrong_of_confident(deep_items[deep_items['expected'] == expected_label], 'jev')}"
    )

heading(15, "ProofWriter, Unknown items Jev gets wrong, and what the reference models answer")
jev_wrong_unknown_items = unknown_items[unknown_items["jev_ok"] & ~unknown_items["jev_correct"]]
print(f"Jev wrong on Unknown items: {len(jev_wrong_unknown_items)}")
for run_name in ["opus-5.5", "sol-6.1"]:
    num_failed = int((~jev_wrong_unknown_items[f"{run_name}_ok"]).sum())
    num_unknown_answers = int((jev_wrong_unknown_items[f"{run_name}_label"] == "Unknown").sum())
    print(
        f"{run_name} answers Unknown on {num_unknown_answers} of {len(jev_wrong_unknown_items)} "
        f"(failed calls among them: {num_failed}); "
        f"labels: {jev_wrong_unknown_items[f'{run_name}_label'].value_counts().to_dict()}"
    )
print("Jev confident-error statements (all labels, all depths):")
for _, row in proofwriter[proofwriter["jev_confident_error"]].iterrows():
    print(
        f"  statement={row['statement']!r} expected={row['expected']} "
        f"jev_label={row['jev_label']} confidence={row['jev_confidence']} depth={row['depth']}"
    )

heading(16, "JudgeBench, Jev, confident answers by category")
for category, group in judgebench.groupby("category"):
    print(f"jev, {category}: {wrong_of_confident(group, 'jev')}")

heading(17, "HaluBench, the claim-12 subset, confident answers by source")
for run_name in ["luna", "jev"]:
    counts = both_correct[both_correct[f"{run_name}_confident"]]["source"].value_counts().sort_index()
    print(f"{run_name}: {counts.to_dict()} (total {int(counts.sum())})")
