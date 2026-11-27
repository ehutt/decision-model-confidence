# Follow-up claims to verify independently

Recompute each number from the raw files only. Do not read or import anything in `src/`.

## Data layout

- `data/proofwriter.jsonl`, `data/judgebench.jsonl`, `data/halubench.jsonl`: one item per line with `id`, `expected`,
  `metadata` (`metadata.depth` for ProofWriter; `metadata.pair_id` and `metadata.order` in {orig, swap} for JudgeBench).
- `results/<dataset>/<run>.jsonl`: one line per item, `{"id": ..., "result": {"label", "confidence", ...}}`.
  Runs: `jev`, `luna`, `opus-5.5`, `sol-6.1` on all three datasets, and on JudgeBench also `jev-reversed`, `jev-xy`,
  `luna-reversed`, `luna-xy`. A result with an `error` key is a failed call: exclude it from that model's statistics.
- An answer is correct when `label == expected`.
- In every JudgeBench run, including the variants, label `A` means the response shown first.
- AUROC is the area under the ROC curve of confidence as a predictor of the model's own correctness.
- ECE uses 10 equal-width confidence bins: the size-weighted mean of |accuracy - mean confidence| per bin.

## Claims

1. HaluBench accuracy: Jev 78.3%, Luna 77.2%, Opus 90.1% (4 failed calls), Sol 86.3%.
2. HaluBench: Opus and Sol are both wrong on 48 of the 600 items. Both answer and are correct on 504.
3. On those 504 items: Jev accuracy 87.3%, wrong on 5 of 306 answers at confidence >= 0.95 and 2 of 246 at >= 0.99.
   Luna accuracy 84.9%, wrong on 12 of 342 and 1 of 268.
4. On all 600 items at confidence >= 0.95: Jev wrong on 21 of 328, Luna on 49 of 390.
5. ProofWriter, depth 0 or 1 (180 items): Luna accuracy 88.9%, wrong on 0 of 57 at >= 0.95, AUROC 0.81.
   Jev wrong on 0 of 141, AUROC 0.96.
6. ProofWriter, depth 2 to 5 (360 items): Luna accuracy 54.2%, wrong on 17 of 43 at >= 0.95, AUROC 0.50.
   Jev accuracy 88.9%, wrong on 1 of 172, AUROC 0.87.
7. ProofWriter error direction: 157 of Luna's 185 errors answer Unknown when the label is True or False.
   45 of Jev's 51 errors answer True or False when the label is Unknown.
8. JudgeBench variants. Share of label A / pairs correct in exactly one order / accuracy:
   - `luna` 74.2% / 304 / 63.5%; `luna-reversed` 49.8% / 159 / 67.0%; `luna-xy` 74.8% / 313 / 64.2% (1 failed call;
     how the pair with the failed call is counted may move 313 by one).
   - `jev` 46.1% / 88 / 77.9%; `jev-reversed` 47.1% / 86 / 78.7%; `jev-xy` 46.0% / 96 / 77.6%.
9. Top quartile (confidence >= the run's own 75th percentile, pandas `quantile(0.75)`), wrong of n:
   `luna-reversed` 45 of 311; `luna-xy` 51 of 313; `jev-reversed` 12 of 320; `jev-xy` 15 of 328.
10. Order averaging on the main JudgeBench runs. For each pair, average over the two orders the probability the model
    gives the correct response (confidence if correct, 1 - confidence if wrong). The pair is correct when that mean is
    above 0.5, and its confidence is max(mean, 1 - mean). Luna: pair accuracy 67.7%, wrong on 14 of 95 pairs at
    confidence >= 0.95. Jev: 79.0%, wrong on 1 of 90.
11. Recalibration, approximate because fold assignment can differ. Fit a logistic regression of correctness on the
    log-odds of confidence with 5-fold cross-validation (folds grouped by `pair_id` on JudgeBench) and score the
    held-out predictions. Luna's ECE falls from 0.165 (ProofWriter) and 0.173 (JudgeBench) to between 0.02 and 0.04.
    After rescaling, about 10 of Luna's 540 ProofWriter answers reach 0.95. Raw, 313 of Jev's do. AUROC stays near
    0.60 and 0.68.
12. Accuracy of answers with confidence in [0.95, 0.99): on the 504 HaluBench items from claim 2, Jev 95% and Luna
    85%. On JudgeBench, 96% and 76%. On ProofWriter, 99% and 76%.
13. Error overlap on JudgeBench, over the 1,238 items Opus answered. Let F = Opus or Sol is wrong.
    Phi (Pearson correlation of the two 0/1 error indicators): Jev vs F 0.22, Luna vs F 0.08, Opus vs Sol 0.49.
    P(F | Jev wrong) 17.2% against P(F | Jev right) 3.7%. P(F | Luna wrong) 9.3% against 5.2%.
14. Phi between Jev's and Luna's errors: -0.05 on ProofWriter, 0.21 on JudgeBench, 0.63 on HaluBench.
15. The three datasets total 2,380 items (540 + 1,240 + 600).

## Outcome

The independent script (`analysis/independent_check_followup.py`) reproduces claims 1 to 10 and 12 to 15. Claim 11
holds for the calibration error and AUROC, but the count of rescaled answers at 0.95 or higher depends on how a raw
confidence of 1.00 is clipped before taking log-odds: it ranges from 0 to 21 across clip values and fold assignments.
The write-up reports that range instead of a single count.
