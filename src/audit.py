"""Print JudgeBench pairs with the source benchmark's ground truth, for a manual label audit."""
import json
import sys

import pandas as pd

SOURCES = "data/raw/sources"


def load_pairs() -> dict[str, dict]:
    pairs = {}
    for split in ("gpt", "claude"):
        with open(f"data/raw/JudgeBench__{split}-00000-of-00001.jsonl") as f:
            for line in f:
                row = json.loads(line)
                pairs[row["pair_id"]] = row
    return pairs


def load_ground_truth() -> dict[str, str]:
    truth = {}
    mmlu = pd.read_parquet(f"{SOURCES}/TIGER-Lab__MMLU-Pro__data_test-00000-of-00001.parquet")
    for _, row in mmlu.iterrows():
        truth[f"mmlu:{row['question_id']}"] = f"{row['answer']} = {row['options'][row['answer_index']]}"
    for name in ("math", "reasoning"):
        frame = pd.read_parquet(f"{SOURCES}/livebench__{name}__data_test-00000-of-00001.parquet")
        for _, row in frame.iterrows():
            # JudgeBench has no original_id for LiveBench items, so match on the question text.
            truth[f"livebench:{row['turns'][0].strip()}"] = str(row["ground_truth"])
    return truth


def ground_truth_for(pair: dict, truth: dict[str, str]) -> str:
    if pair["source"].startswith("mmlu"):
        key = f"mmlu:{pair['original_id']}"
    else:
        key = f"livebench:{pair['question'].strip()}"
    return truth.get(key, "(not found in current source release)")


if __name__ == "__main__":
    pairs, truth = load_pairs(), load_ground_truth()
    tail = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for pair_id in sys.argv[1].split(","):
        pair = pairs[pair_id]
        print("=" * 100)
        print(pair_id, "|", pair["source"], "| original_id", pair["original_id"], "| gold", pair["label"])
        print("SOURCE GROUND TRUTH:", ground_truth_for(pair, truth))
        print("QUESTION:", pair["question"][:1500])
        print("--- A (tail):", pair["response_A"][-tail:])
        print("--- B (tail):", pair["response_B"][-tail:])
