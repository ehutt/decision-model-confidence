"""Follow-up analyses on the existing runs. Writes analysis/followup.json.

1. Recalibration: does a cross-validated rescaling of the probabilities remove confident errors?
2. Order averaging: does averaging a model's two JudgeBench verdicts (both A/B orders) fix position bias?
3. Easy regime: is Luna calibrated on ProofWriter items it mostly gets right (proof depth 0 and 1)?
"""

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

DECISION_MODELS = ["jev", "luna", "gemini"]
NUM_FOLDS = 5
OUT = pathlib.Path("analysis")


def load(dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(OUT / f"{dataset}_all_runs.csv")
    return frame[frame["error"].isna()] if "error" in frame else frame


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, num_bins: int = 10) -> float:
    bins = np.clip((confidence * num_bins).astype(int), 0, num_bins - 1)
    total = 0.0
    for index in np.unique(bins):
        mask = bins == index
        total += mask.sum() * abs(correct[mask].mean() - confidence[mask].mean())
    return round(float(total / len(confidence)), 4)


def summarize_confidence(confidence: np.ndarray, correct: np.ndarray) -> dict[str, Any]:
    cutoff = float(np.quantile(confidence, 0.75))
    high = confidence >= cutoff
    return {
        "ece": expected_calibration_error(confidence, correct),
        "auroc": round(float(roc_auc_score(correct, confidence)), 4),
        "top_quartile_cutoff": round(cutoff, 3),
        "top_quartile_n": int(high.sum()),
        "top_quartile_wrong": int((~correct[high].astype(bool)).sum()),
        "num_at_or_above_0.95": int((confidence >= 0.95).sum()),
        "wrong_at_or_above_0.95": int((~correct[confidence >= 0.95].astype(bool)).sum()),
    }


def recalibrate(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    """Fits a confidence-to-accuracy map on four folds and applies it to the fifth, for every fold."""
    own = frame[frame["model"] == model].reset_index(drop=True)
    confidence = own["confidence"].to_numpy()
    correct = own["correct"].to_numpy().astype(float)
    groups = own["cluster"] if "cluster" in own else own["id"]
    clipped = np.clip(confidence, 1e-4, 1 - 1e-4)
    log_odds = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    platt, isotonic = np.zeros_like(confidence), np.zeros_like(confidence)
    for train, test in GroupKFold(n_splits=NUM_FOLDS).split(log_odds, correct, groups):
        platt[test] = LogisticRegression().fit(log_odds[train], correct[train]).predict_proba(log_odds[test])[:, 1]
        isotonic[test] = (
            IsotonicRegression(out_of_bounds="clip").fit(confidence[train], correct[train]).predict(confidence[test])
        )
    return {
        "raw": summarize_confidence(confidence, correct),
        "platt": summarize_confidence(platt, correct),
        "isotonic": summarize_confidence(isotonic, correct),
        "max_confidence_after_platt": round(float(platt.max()), 3),
        "max_confidence_after_isotonic": round(float(isotonic.max()), 3),
    }


def order_average(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    """Scores each JudgeBench pair once, from the mean probability the model gives the correct response."""
    own = frame[frame["model"] == model]
    probability_correct = own["confidence"].where(own["correct"], 1 - own["confidence"])
    per_pair = probability_correct.groupby(own["pair_id"]).mean()
    correct = (per_pair > 0.5).to_numpy()
    ties = int((per_pair == 0.5).sum())
    confidence = np.maximum(per_pair, 1 - per_pair).to_numpy()
    summary = summarize_confidence(confidence, correct.astype(float))
    summary.update({"num_pairs": len(per_pair), "accuracy": round(float(correct.mean()), 4), "ties": ties})
    return summary


def easy_regime(frame: pd.DataFrame, model: str) -> dict[str, Any]:
    result = {}
    for name, depths in (("depth_0_to_1", [0, 1]), ("depth_2_to_5", [2, 3, 4, 5])):
        own = frame[(frame["model"] == model) & frame["depth"].isin(depths)]
        confidence, correct = own["confidence"].to_numpy(), own["correct"].to_numpy().astype(float)
        result[name] = {
            "n": len(own),
            "accuracy": round(float(correct.mean()), 4),
            "mean_confidence": round(float(confidence.mean()), 4),
            **summarize_confidence(confidence, correct),
        }
    return result


def main() -> None:
    proofwriter, judgebench = load("proofwriter"), load("judgebench")
    judgebench["cluster"] = judgebench["pair_id"]
    models = [model for model in DECISION_MODELS if model in set(proofwriter["model"]) & set(judgebench["model"])]
    summary = {
        "recalibration": {
            dataset: {model: recalibrate(frame, model) for model in models}
            for dataset, frame in (("proofwriter", proofwriter), ("judgebench", judgebench))
        },
        "order_average": {model: order_average(judgebench, model) for model in models},
        "easy_regime": {model: easy_regime(proofwriter, model) for model in models},
    }
    with open(OUT / "followup.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
