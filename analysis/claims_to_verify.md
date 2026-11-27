# Claims to verify independently

Recompute each number from the raw files only. Do not read or import anything in `src/`.

## Data layout

- `data/proofwriter.jsonl`, `data/judgebench.jsonl`: one item per line with `id`, `expected`, `metadata`
  (`metadata.depth` for ProofWriter; `metadata.pair_id`, `metadata.order` in {orig, swap} for JudgeBench).
- `results/<dataset>/<run>.jsonl`: one line per item, `{"id": ..., "result": {"label", "confidence", ...}}`.
  Runs: `jev`, `luna`, `opus-5.5`, `sol-6.1`, and for jev and luna also `-rep2` and `-dropin`.
  A result with an `error` key is a failed call: exclude it from that model's statistics.
- An answer is correct when `label == expected`.
- "Top quartile" for a model on a dataset: confidence >= that model's 75th percentile of confidence on that
  dataset (pandas `quantile(0.75)`, linear interpolation). Items tied at the cutoff are included.

## Claims

1. Accuracy: Jev 90.6% ProofWriter, 77.9% JudgeBench. Luna 65.7%, 63.5%. Opus 99.3%, 96.1% (2 failed calls on
   JudgeBench). Sol 100%, 94.9%.
2. Top quartile cutoff / n / wrong:
   - Jev ProofWriter 1.00 / 163 / 0; Jev JudgeBench 0.90 / 335 / 13
   - Luna ProofWriter 0.92 / 137 / 27; Luna JudgeBench 0.95 / 317 / 53
   - Opus ProofWriter 0.99 / 214 / 0; Opus JudgeBench 0.97 / 445 / 0
   - Sol ProofWriter 1.00 / 540 / 0; Sol JudgeBench 1.00 / 697 / 1
3. Wrong at confidence >= 0.99 (wrong of n): Jev 0 of 216 and 0 of 55; Luna 1 of 33 and 15 of 156;
   Opus 0 of 214 and 0 of 68; Sol 0 of 540 and 11 of 990.
4. Jev ProofWriter at confidence >= 0.90: 4 wrong of 365. Opus at >= 0.95: 0 wrong of 378 (ProofWriter) and
   0 of 581 (JudgeBench).
5. Luna ProofWriter top-quartile answers by `metadata.depth` (correct, wrong): depth 0 (55, 0), 1 (23, 0),
   2 (8, 10), 3 (8, 5), 4 (5, 8), 5 (11, 4). All 27 wrong ones have Luna label "Unknown".
6. Luna ProofWriter accuracy is 96% at depth 0 and 44% at depth 5; mean confidence 0.89 and 0.74.
7. Of Luna's 27 ProofWriter top-quartile errors, Opus and Sol are both correct on all 27.
8. JudgeBench, Luna's 53 top-quartile errors: Opus and Sol both correct on 43, both wrong on 3; 41 of the 53
   have Luna label "A". Jev's 13: both correct on 9, both wrong on 3.
9. JudgeBench share of label "A": Luna 74%, Jev 46%, Opus 50%, Sol 50%.
10. JudgeBench pairs (620): verdict flips between orders (correct in exactly one order): Luna 304, Jev 88,
    Sol 15, Opus 15 (excluding its 1 refused pair). Wrong in both orders: Luna 74, Jev 93, Opus 17, Sol 24.
11. JudgeBench pairs wrong in both orders with confidence >= the top-quartile cutoff in both orders:
    Luna 10, Jev 3.
12. Repeat runs: `luna-rep2` is identical to `luna` in label and confidence on every item of both datasets.
    `jev-rep2` differs from `jev` in label on about 3% of items on each dataset; mean absolute confidence
    difference about 0.02; maximum 0.22 (ProofWriter).
13. Drop-in runs: of Jev's 13 JudgeBench top-quartile errors (from the main run), all 13 are also wrong in
    `jev-dropin`; of Luna's 53, 52 are wrong in `luna-dropin`. In `luna-dropin` on ProofWriter, 38 of the 176
    answers at confidence >= 0.99 are wrong.
14. Pairs where both Opus and Sol are wrong in both orders: 8.
15. Accuracy by confidence bin for Luna stays 13 to 26 percentage points below the bin midpoint for bins
    [0.6,0.7), [0.7,0.8), [0.8,0.9), [0.9,0.95), [0.95,0.99) on both datasets (midpoints 0.645, 0.745, 0.845,
    0.92, 0.965). For Jev in the bin [0.95, 0.99): 99% ProofWriter, 96% JudgeBench.
