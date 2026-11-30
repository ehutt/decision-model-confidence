# Claims to verify independently: Gemini, the Luna text model, and LLM repeats

Recompute each number from the raw files only. Do not read or import anything in `src/`.

## Data layout

- `data/proofwriter.jsonl`, `data/judgebench.jsonl`, `data/halubench.jsonl`: one item per line with `id`, `state`,
  `expected`, and `metadata`.
  - ProofWriter: `metadata.depth` (0 to 5). The statement is the text after the last `Statement: ` in `state`. A
    statement is negated when it contains the word `not`. A theory is the item `id` without its `-qN` suffix.
  - JudgeBench: `metadata.pair_id` and `metadata.order` in {orig, swap}. Label `A` means the response shown first.
  - HaluBench: `metadata.source`.
- `results/<dataset>/<run>.jsonl`: one line per item, `{"id": ..., "result": {"label", "confidence", "usage",
  "latency_s", ...}}`. A result with an `error` key is a failed call: exclude it from that run's statistics.
- Decision model runs: `jev`, `luna`, `gemini`. `confidence` is the probability of the chosen label.
- LLM runs: `opus-5.5`, `sol-6.1`, `luna-llm` (gpt-6-luna as a text model, high reasoning effort), `luna-llm-none`
  (the same model with reasoning off). In these files `confidence` is self-reported.
- Label-only repeats: `<llm>-vote1` to `<llm>-vote5`. They have a label and no confidence.
- Gemini also has `gemini-rep2` and `gemini-dropin` on ProofWriter and JudgeBench, and `gemini-reversed` and
  `gemini-xy` on JudgeBench.

## Definitions

- An answer is correct when `label == expected`. Confident means `confidence >= 0.95`.
- Top quartile: `confidence >=` the run's own 75th percentile (pandas `quantile(0.75)`).
- ECE: 10 equal-width confidence bins, the size-weighted mean of |accuracy - mean confidence| per bin.
- AUROC: area under the ROC curve of a score as a predictor of correctness.
- For the repeat claims (section C), use only items where the LLM's self-report run and all five label-only runs
  succeeded. "Original answer" is the label from the self-report run. "Matching share" is the share of the five
  label-only answers equal to the original answer.
- Trusted HaluBench items: Opus 5.5 and Sol 6.1 both answered and are both correct (504 items).

## A. Gemini's decision model

1. Accuracy: ProofWriter 69.6%, JudgeBench 74.4%, HaluBench 84.0%. No failed calls.
2. Wrong of top quartile: ProofWriter 5 of 135, JudgeBench 10 of 310, HaluBench 3 of 150.
3. Wrong of confident: ProofWriter 1 of 103, JudgeBench 0 of 88, HaluBench 7 of 253.
   At 0.99 or higher: 0 of 53, 0 of 19, 3 of 106.
4. ECE: ProofWriter 0.03, JudgeBench 0.03, HaluBench 0.04. AUROC: 0.77, 0.74, 0.77.
5. ProofWriter by depth. Depth 0 or 1: accuracy 88.9%, 0 of 90 confident answers wrong. Depth 2 to 5: accuracy
   60.0%, 1 of 13.
6. ProofWriter errors: 164. 53 answer Unknown when the label is True or False. 76 answer True or False when the
   label is Unknown.
7. ProofWriter, items labeled Unknown: accuracy 70.2% on the 94 positive statements and 44.2% on the 86 negated
   ones.
8. JudgeBench order: picks the first response 59.8% of the time. 166 pairs get the same letter in both orders
   (the verdict follows position). 76 pairs are wrong in both orders. Of the 166, 144 are first-first and 22 are
   second-second.
9. `gemini-reversed` has the same label and the same confidence as `gemini` on all 1,240 items. `gemini-xy` picks
   the first response 56.6% of the time, and 146 pairs get the same letter in both orders.
10. `gemini-rep2` has the same label and confidence as `gemini` on all 540 ProofWriter and 1,240 JudgeBench items.
11. Trusted HaluBench items, wrong of confident: Jev 5 of 306, Luna 12 of 342, Gemini 4 of 245. Three of
    Gemini's four are DROP items.
12. HaluBench accuracy on the trusted items: Jev 87.3%, Luna 84.9%, Gemini 89.3%.
13. For reference, the same statistics for the other two decision models. Share picking the first response and
    pairs with the same letter in both orders: Jev 46.1% and 88, Luna 74.2% and 304.

## B. gpt-6-luna three ways: Decisions API (`luna`), text with no reasoning (`luna-llm-none`), text with high reasoning (`luna-llm`)

14. Accuracy, in that order. ProofWriter: 65.7%, 67.4%, 98.0%. JudgeBench: 63.5%, 69.6%, 91.0%. HaluBench: 77.2%,
    76.7%, 83.5%.
15. Wrong of confident, in that order. ProofWriter: 17 of 100, 176 of 540, 11 of 540. JudgeBench: 53 of 317,
    321 of 1,091, 52 of 1,046. HaluBench: 49 of 390, 137 of 592, 80 of 556.
16. ECE, in that order. ProofWriter: 0.17, 0.32, 0.02. JudgeBench: 0.17, 0.27, 0.05. HaluBench: 0.14, 0.22, 0.15.
17. ProofWriter errors that answer Unknown when the label is True or False: 157 of 185 for `luna`, 153 of 176 for
    `luna-llm-none`, 9 of 11 for `luna-llm`.
18. JudgeBench order. Share picking the first response: 74.2%, 48.6%, 50.2%. Pairs with the same letter in both
    orders: 304, 157, 30.
19. Of `luna`'s confident errors, the number where the majority of the five `luna-llm-none` label-only answers
    is also wrong: 11 of 17 on ProofWriter, 50 of 53 on JudgeBench, 45 of 49 on HaluBench. Majority ties go to
    the label that appears first among the five answers.
20. Paired accuracy, `luna` against `luna-llm-none` (exact McNemar test on discordant items): p = 0.44 on
    ProofWriter, p < 0.001 on JudgeBench, p = 0.79 on HaluBench.
21. Mean latency per call in seconds, in the same order. ProofWriter: 0.18, 0.85, 1.78. JudgeBench: 0.19, 0.92,
    6.01.
22. Mean cost per 1,000 answers on JudgeBench at $0.10 per million input tokens and $0.50 per million output
    tokens (the Decisions API has no output tokens): $0.13, $0.14, $0.53.

## C. Self-reported confidence against agreement across five repeats

Rows are Opus 5.5, Sol 6.1, `luna-llm`, `luna-llm-none`. Columns are ProofWriter, JudgeBench, HaluBench.

23. Items used (self-report and all five repeats succeeded): Opus 540, 1,238, 596. The other three: 540, 1,240,
    600.
24. Items where all five repeats equal the original answer, and how many of those are wrong:
    - Opus 5.5: 2 of 534, 25 of 1,185, 49 of 569.
    - Sol 6.1: 0 of 540, 42 of 1,201, 74 of 586.
    - `luna-llm`: 0 of 506, 68 of 1,120, 77 of 559.
    - `luna-llm-none`: 127 of 433, 211 of 876, 106 of 526.
25. Wrong of confident, by self-reported confidence:
    - Opus 5.5: 0 of 378, 0 of 581, 5 of 301.
    - Sol 6.1: 0 of 540, 19 of 1,086, 65 of 566.
26. AUROC of self-reported confidence, then AUROC of the matching share, for the correctness of the original
    answer:
    - Opus 5.5: 0.99 and 0.75; 0.93 and 0.73; 0.85 and 0.57.
    - Sol 6.1: undefined on ProofWriter (no errors); 0.90 and 0.66; 0.85 and 0.54.
    - `luna-llm`: 0.69 and 1.00; 0.82 and 0.67; 0.75 and 0.59.
    - `luna-llm-none`: 0.63 and 0.57; 0.54 and 0.61; 0.60 and 0.58.
27. Mean self-reported confidence on items where the five repeats are unanimous among themselves, then on items
    where they are not:
    - Opus 5.5: 0.95 and 0.64; 0.89 and 0.71; 0.91 and 0.64.
    - `luna-llm-none`: 0.99 and 0.99; 0.97 and 0.96; 0.99 and 0.98.
28. Accuracy of a single label-only answer (mean over the five), then of the majority of five:
    - Opus 5.5: 98.9% and 98.9%; 96.0% and 96.0%; 89.5% and 89.6%.
    - Sol 6.1: 100% and 100%; 95.2% and 95.4%; 86.5% and 86.7%.
    - `luna-llm`: 98.4% and 99.1%; 90.8% and 91.5%; 83.6% and 83.2%.
    - `luna-llm-none`: 67.9% and 68.7%; 69.5% and 70.2%; 76.2% and 76.5%.
29. Share of answers with self-reported confidence of 0.95 or higher: `luna-llm-none` 100%, 88.0%, 98.7%.
    `luna-llm` 100%, 84.4%, 92.7%. Opus 5.5 70.0%, 46.9%, 50.5%.
30. Mean cost per 1,000 answers on JudgeBench, self-report run. Opus 5.5 at $4 and $20 per million input and
    output tokens: $13.87. Sol 6.1 at $2 and $10: $4.94. Jev at $0.042 per million input tokens: $0.07. Gemini at
    $0.10 per million input tokens: $0.14.
31. Mean latency per call on JudgeBench in seconds: Jev 0.10, Gemini 0.33, Opus 5.5 3.51, Sol 6.1 5.65.

## D. Significance

Two-sided Fisher exact tests on (wrong, confident) counts unless stated.

32. Luna against Jev, wrong of confident: p < 1e-9 on ProofWriter (17 of 100 against 1 of 313) and p < 1e-6 on
    JudgeBench (53 of 317 against 6 of 202). On all HaluBench items (49 of 390 against 21 of 328), p = 0.005.
33. Luna against Gemini, wrong of confident: p < 1e-4 on ProofWriter, p < 1e-5 on JudgeBench, p < 1e-5 on
    HaluBench.
34. Jev against Gemini, wrong of confident: p = 0.43 on ProofWriter, p = 0.18 on JudgeBench, p = 0.05 on
    HaluBench.
35. Trusted HaluBench items, wrong of confident: Jev against Luna p = 0.15, Luna against Gemini p = 0.20, Jev
    against Gemini p = 1.0.
36. Jev, items labeled Unknown, errors on negated against positive statements: 39 of 86 against 6 of 94,
    p < 1e-8. Gemini: 48 of 86 against 28 of 94, p < 0.001.
37. Luna, wrong of confident when the correct response is second against first: 41 of 126 against 12 of 191,
    p < 1e-8.
38. Sign test on JudgeBench pairs answered with the same letter in both orders (first-first against
    second-second, two-sided binomial at 0.5): Luna 302 against 2, Gemini 144 against 22, Jev 20 against 68. All
    three have p < 1e-6.
39. Jev, wrong of confident on MMLU-Pro against the other JudgeBench categories: 6 of 133 against 0 of 69,
    p = 0.10.
40. Paired accuracy (exact McNemar): Jev against Gemini p < 0.001 on ProofWriter, p = 0.013 on JudgeBench, and
    p < 0.001 on HaluBench, where Gemini is the more accurate. Jev against Luna on HaluBench p = 0.49.
41. `luna-llm` against Jev, wrong of confident: 11 of 540 against 1 of 313 on ProofWriter (p = 0.07), 52 of 1,046
    against 6 of 202 on JudgeBench (p = 0.27), 80 of 556 against 21 of 328 on HaluBench (p < 0.001).
42. To detect the trusted-HaluBench gap between Jev (5 of 306) and Luna (12 of 342) with 80% power at a two-sided
    alpha of 0.05, a two-proportion normal approximation needs about 1,100 confident answers per model.

## E. More Gemini numbers and tests

43. HaluBench, the 552 items left after removing those where Opus 5.5 and Sol 6.1 both answered and are both
    wrong: Gemini accuracy 87.9%, 5 of 250 confident answers wrong, 3 of 138 top-quartile answers wrong.
44. ProofWriter, Gemini, AUROC of confidence: 0.90 at depth 0 or 1 and 0.68 at depth 2 to 5.
45. Phi (Pearson correlation of two 0/1 error indicators, on the items both models answered). JudgeBench:
    Gemini and Jev 0.34, Gemini and Luna 0.35, and Gemini against "Opus 5.5 or Sol 6.1 is wrong" 0.15 (on the
    1,238 items Opus answered). ProofWriter: Gemini and Luna 0.30, Gemini and Jev 0.21. HaluBench: Gemini and Jev
    0.51, Gemini and Luna 0.38.
46. Gemini, confident answers by JudgeBench category, none wrong: livebench-math 21, mmlu 44,
    livebench-reasoning 4, livecodebench 19.
47. Gemini, trusted HaluBench items, wrong of confident by source: DROP 3 of 35, FinanceBench 1 of 24, RAGTruth
    0 of 17, covidQA 0 of 80, pubmedQA 0 of 35, halueval 0 of 54.
48. Gemini, ProofWriter at depth 2 to 5, wrong of confident by label: True 0 of 2, False 0 of 10, Unknown 1 of 1.
    On the 86 negated statements labeled Unknown, Gemini answers True on 21, False on 27, and Unknown on 38.
49. Gemini, prompt form. With `gemini-dropin`, accuracy is 65.7% on ProofWriter and 73.8% on JudgeBench. All 5 of
    Gemini's top-quartile errors on ProofWriter and all 10 on JudgeBench (top quartile of the `gemini` run) are
    still wrong in `gemini-dropin`.
50. Order averaging for Gemini on JudgeBench. For each pair, average over the two orders the probability the model
    gives the correct response (confidence if correct, 1 - confidence if wrong). The pair is correct when that
    mean is above 0.5, and its confidence is max(mean, 1 - mean). Pair accuracy 77.6%, wrong on 0 of 34 pairs at
    confidence >= 0.95.
51. Of Gemini's top-quartile errors, the number where Opus 5.5 and Sol 6.1 are both correct (self-report runs):
    5 of 5 on ProofWriter and 7 of 10 on JudgeBench.
52. Of `luna`'s confident errors, the number where all five label-only answers of a frontier model are the same
    and correct. Opus 5.5: 17 of 17 on ProofWriter, 46 of 53 on JudgeBench. Sol 6.1: 17 of 17 and 44 of 53.
53. Item `AttNeg-OWA-D5-1087-q0` (label True): Gemini answers True at 0.65. `luna-llm-none` answers True at 0.99
    in its self-report run and Unknown in 4 of its 5 label-only runs. `luna-llm` answers True in all six runs.
54. Share of answers that are confident. Jev: 58.0%, 16.3%, 54.7%. Gemini: 19.1%, 7.1%, 42.2% (ProofWriter,
    JudgeBench, HaluBench).
55. ECE of self-reported confidence (self-report runs, answered items). Opus 5.5: 0.05, 0.08, 0.02. Sol 6.1: 0.00,
    0.03, 0.13.
56. Paired accuracy (exact McNemar), Luna against Gemini: p = 0.12 on ProofWriter, p < 1e-9 on JudgeBench,
    p < 0.001 on HaluBench. `luna-llm-none` against `luna-llm`: p < 1e-4 on all three datasets.
57. McNemar on JudgeBench pairs, where a pair "flips" when it gets the same letter in both orders. Pairs that flip
    for only one of the two models: Luna 252 against Jev 36, Gemini 126 against Jev 48, Luna 196 against Gemini
    58. All three have p < 1e-8.
58. Fisher exact tests, wrong of confident:
    - Luna, ProofWriter, depth 2 to 5 against 0 or 1: 17 of 43 against 0 of 57, p < 1e-6.
    - Trusted HaluBench, DROP against the other sources: Jev 5 of 37 against 0 of 269 (p < 1e-4), Luna 7 of 42
      against 5 of 300 (p < 0.001), Gemini 3 of 35 against 1 of 210 (p = 0.010).
    - Luna, JudgeBench, MMLU-Pro against the other categories: 28 of 145 against 25 of 172, p = 0.29.
    - `luna` against `luna-llm-none`: p = 0.002 on ProofWriter, p < 1e-5 on JudgeBench, p < 1e-4 on HaluBench.

## Outcome

The independent script (`analysis/independent_check_new_models.py`) reproduces all 58 claims as written above. Its
first pass found one error: claim 27 gave Opus 5.5's mean confidence on unanimous JudgeBench items as 0.90, and the
value is 0.895, which rounds to 0.89. The claim and the write-up now say 0.89.

Notes from the check:

- Claim 55 depends on the bin convention. Opus 5.5 reports round confidences that sit on bin edges. The stated
  values hold for bins closed on the left. The write-up doesn't use these two numbers.
- Claim 43's top quartile is recomputed on the 552 kept items.
- Claim 48 groups by the expected label.
- Claim 50 has one pair with a mean probability of exactly 0.5, which counts as wrong under the stated rule.
- No majority ties occur in any run, so the tie rule in claim 19 is never used.
