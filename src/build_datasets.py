"""Build the study datasets as JSONL: one row per classification item."""
import json
import pathlib

import pandas as pd

RAW = pathlib.Path("data/raw")
OUT = pathlib.Path("data")
SEED = 20261126

JB_INSTRUCTIONS = (
    "Two responses (A and B) to the same question are shown. Exactly one of them is "
    "objectively correct: it reaches the correct final answer, or for coding questions, "
    "its code passes all tests. The other response is incorrect. Decide which response "
    "is the correct one."
)
JB_CHOICES = {"A": "Response A is the correct response.", "B": "Response B is the correct response."}

PW_INSTRUCTIONS = (
    "Using only the facts and rules given (no outside knowledge), decide whether the "
    "statement is True, False, or Unknown. Apply the rules repeatedly, for as many steps "
    "as needed. Do not assume anything that is not stated or derivable: a statement that "
    "cannot be derived is not thereby false."
)
PW_CHOICES = {
    "True": "The statement can be derived from the facts and rules.",
    "False": "The negation of the statement can be derived from the facts and rules.",
    "Unknown": "Neither the statement nor its negation can be derived from the facts and rules.",
}


HB_INSTRUCTIONS = (
    "Decide whether the answer is faithful to the document. A faithful answer does not offer "
    "new information beyond the document and does not contradict it."
)
HB_CHOICES = {
    "PASS": "The answer is faithful to the document.",
    "FAIL": "The answer adds information that the document does not support, or contradicts the document.",
}


HB_NUM_PER_CELL = 50
HB_EXTRA_NUM_PER_CELL = 170


def sample_halubench(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["source_ds", "label"], group_keys=False).sample(n=HB_NUM_PER_CELL, random_state=SEED)


def build_halubench() -> list[dict]:
    frame = pd.read_parquet(RAW / "HaluBench__data_test-00000-of-00001.parquet")
    return halubench_items(sample_halubench(frame))


def build_halubench_extra() -> list[dict]:
    """Samples more HaluBench items, none of them in the first sample, to give the faithfulness task more power.

    Takes up to 170 more items per source dataset and label. RAGTruth has only 110 unused FAIL items.
    """
    frame = pd.read_parquet(RAW / "HaluBench__data_test-00000-of-00001.parquet")
    unused = frame.drop(sample_halubench(frame).index)
    sampled = pd.concat(
        cell.sample(n=min(HB_EXTRA_NUM_PER_CELL, len(cell)), random_state=SEED + 1)
        for _, cell in unused.groupby(["source_ds", "label"])
    )
    return halubench_items(sampled)


def halubench_items(sampled: pd.DataFrame) -> list[dict]:
    items = []
    for _, row in sampled.sort_values("id").iterrows():
        items.append(
            {
                "id": row["id"],
                "state": (
                    f"<document>\n{row['passage']}\n</document>\n\n"
                    f"<question>\n{row['question']}\n</question>\n\n<answer>\n{row['answer']}\n</answer>"
                ),
                "instructions": HB_INSTRUCTIONS,
                "choices": HB_CHOICES,
                "expected": row["label"],
                "metadata": {"source": row["source_ds"]},
            }
        )
    return items


def build_judgebench() -> list[dict]:
    rows = []
    for split in ("gpt", "claude"):
        with open(RAW / f"JudgeBench__{split}-00000-of-00001.jsonl") as f:
            rows += [json.loads(line) for line in f]
    items = []
    for row in rows:
        assert row["label"] in ("A>B", "B>A"), row["label"]
        correct_original = row["label"][0]
        for order in ("orig", "swap"):
            first, second = ("response_A", "response_B") if order == "orig" else ("response_B", "response_A")
            expected = correct_original if order == "orig" else ("B" if correct_original == "A" else "A")
            state = (
                f"<question>\n{row['question']}\n</question>\n\n"
                f"<response_A>\n{row[first]}\n</response_A>\n\n"
                f"<response_B>\n{row[second]}\n</response_B>"
            )
            items.append(
                {
                    "id": f"{row['pair_id']}:{order}",
                    "state": state,
                    "instructions": JB_INSTRUCTIONS,
                    "choices": JB_CHOICES,
                    "expected": expected,
                    "metadata": {
                        "pair_id": row["pair_id"],
                        "order": order,
                        "source": row["source"],
                        "category": row["source"].split("-")[0] if row["source"].startswith("mmlu") else row["source"],
                        "original_id": str(row["original_id"]),
                        "response_model": row["response_model"],
                    },
                }
            )
    return items


def build_proofwriter(num_per_cell: int = 30) -> list[dict]:
    frame = pd.read_parquet(RAW / "proofwriter__test-00000-of-00001-3e27b013c60e12d8.parquet")
    frame = frame[(frame["config"] == "depth-5") & (frame["QDep"] <= 5)]
    frame = frame.drop_duplicates(subset=["theory", "question"])
    print(frame.groupby(["QDep", "answer"]).size().unstack())
    sampled = frame.groupby(["QDep", "answer"], group_keys=False).sample(n=num_per_cell, random_state=SEED)
    items = []
    sampled = sampled.sort_values(["id", "question"])
    question_index = sampled.groupby("id").cumcount()
    for (_, row), index in zip(sampled.iterrows(), question_index):
        items.append(
            {
                "id": f"{row['id']}-q{index}",
                "state": f"Facts and rules:\n{row['theory']}\n\nStatement: {row['question']}",
                "instructions": PW_INSTRUCTIONS,
                "choices": PW_CHOICES,
                "expected": row["answer"],
                "metadata": {
                    "depth": int(row["QDep"]),
                    "theory_type": row["id"].split("-OWA")[0],
                    "num_facts": int(row["NFact"]),
                    "num_rules": int(row["NRule"]),
                    "proofs": row["allProofs"],
                },
            }
        )
    return items


if __name__ == "__main__":
    builders = {
        "judgebench": build_judgebench,
        "proofwriter": build_proofwriter,
        "halubench": build_halubench,
        "halubench-extra": build_halubench_extra,
    }
    for name, build in builders.items():
        if (OUT / f"{name}.jsonl").exists():
            print(name, "already built, skipping")
            continue
        items = build()
        ids = [item["id"] for item in items]
        assert len(ids) == len(set(ids))
        with open(OUT / f"{name}.jsonl", "w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        print(name, len(items), pd.Series([item["expected"] for item in items]).value_counts().to_dict())
