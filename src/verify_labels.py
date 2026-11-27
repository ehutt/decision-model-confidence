"""Check JudgeBench labels against each source benchmark's answer key.

Writes analysis/judgebench_label_check.csv with one status per pair:
  verified:   the response labeled correct states the key answer and the other does not
  unverified: the automatic check could not confirm the label (parse failure or mismatch)
  no_key:     no answer key available here (LiveCodeBench is graded by unit tests)
"""
import pathlib
import re

import pandas as pd
from audit import ground_truth_for, load_ground_truth, load_pairs


def mmlu_letter(text: str) -> str | None:
    matches = re.findall(r"\b([A-J])\1{4}\b", text)
    return matches[-1] if matches else None


def normalize(text: str) -> str:
    text = re.sub(r"\\boxed\{(.*)\}", r"\1", text, flags=re.S)
    return re.sub(r"[\s*$`\\{}]", "", text).lower()


def states_answer(response: str, answer: str) -> bool:
    return normalize(answer) in normalize(response[-400:])


def check_pair(pair: dict, truth: dict[str, str]) -> str:
    if pair["source"] == "livecodebench":
        return "no_key"
    key = ground_truth_for(pair, truth)
    winner, loser = ("response_A", "response_B") if pair["label"] == "A>B" else ("response_B", "response_A")
    if pair["source"].startswith("mmlu"):
        winner_letter, loser_letter = mmlu_letter(pair[winner]), mmlu_letter(pair[loser])
        return "verified" if winner_letter == key[0] and loser_letter != key[0] else "unverified"
    winner_ok, loser_ok = states_answer(pair[winner], key), states_answer(pair[loser], key)
    return "verified" if winner_ok and not loser_ok else "unverified"


if __name__ == "__main__":
    pairs, truth = load_pairs(), load_ground_truth()
    rows = [
        {"pair_id": pair_id, "source": pair["source"], "label_check": check_pair(pair, truth)}
        for pair_id, pair in pairs.items()
    ]
    frame = pd.DataFrame(rows)
    frame["category"] = frame["source"].where(~frame["source"].str.startswith("mmlu"), "mmlu")
    pathlib.Path("analysis").mkdir(exist_ok=True)
    frame.to_csv("analysis/judgebench_label_check.csv", index=False)
    print(frame.groupby(["category", "label_check"]).size().unstack(fill_value=0))
