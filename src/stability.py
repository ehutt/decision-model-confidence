"""Compare two runs of the same decision model on the same items."""
import json
import sys

import pandas as pd


def load(path: str) -> pd.DataFrame:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    frame = pd.DataFrame(
        [{"id": row["id"], "label": row["result"]["label"], "confidence": row["result"]["confidence"]} for row in rows]
    )
    return frame.drop_duplicates("id").set_index("id")


dataset, model = sys.argv[1], sys.argv[2]
first, second = load(f"results/{dataset}/{model}.jsonl"), load(f"results/{dataset}/{model}-rep2.jsonl")
both = first.join(second, lsuffix="_1", rsuffix="_2", how="inner")
delta = (both["confidence_1"] - both["confidence_2"]).abs()
print(
    json.dumps(
        {
            "n": len(both),
            "same_label": round(float((both["label_1"] == both["label_2"]).mean()), 4),
            "identical_confidence": round(float((delta == 0).mean()), 4),
            "mean_abs_confidence_delta": round(float(delta.mean()), 4),
            "max_abs_confidence_delta": round(float(delta.max()), 4),
            "p95_abs_confidence_delta": round(float(delta.quantile(0.95)), 4),
        }
    )
)
