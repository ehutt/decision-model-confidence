# Claims to verify independently: the extra HaluBench sample

Recompute each number from the raw files only. Do not read or import anything in `src/`.

## Data layout

- `data/halubench.jsonl` is the first sample (600 items). `data/halubench-extra.jsonl` is the new sample. Each
  line has `id`, `expected` (PASS or FAIL), and `metadata.source`.
- `results/halubench/<run>.jsonl` and `results/halubench-extra/<run>.jsonl`: one line per item,
  `{"id": ..., "result": {"label", "confidence", ...}}`. Runs: `jev`, `luna`, `gemini`, `opus-5.5`, `sol-6.1`. A
  result with an `error` key is a failed call: exclude it from that run's statistics.

## Definitions

- An answer is correct when `label == expected`. Confident means `confidence >= 0.95`.
- A trusted item is one where Opus 5.5 and Sol 6.1 both answered and are both correct.
- Fisher tests are two-sided exact tests on (wrong, confident) counts. McNemar tests are two-sided exact binomial
  tests on the discordant items. Holm adjustment is across the three tests named in the claim.
- ECE: 10 equal-width confidence bins, the size-weighted mean of |accuracy - mean confidence| per bin.

## Claims about the new sample

1. It has 1,980 items, and none is in the first sample. Each source and label has 170 items, except RAGTruth
   FAIL, which has 110.
2. Jev, Luna, Gemini, and Sol 6.1 have no failed calls. Opus 5.5 has 13.
3. Accuracy on all 1,980 items: Jev 78.2%, Luna 75.4%, Gemini 83.8%, Sol 6.1 86.5%. Opus 5.5 scores 90.1% on the
   1,967 items it answered.
4. 1,663 items are trusted. On 154 items, Opus 5.5 and Sol 6.1 both answered and are both wrong.
5. Accuracy on the trusted items: Jev 88.0%, Luna 84.2%, Gemini 89.5%.
6. Wrong of confident on the trusted items: Jev 7 of 986, Luna 54 of 1,136, Gemini 17 of 846.
7. Fisher tests on claim 6: Jev against Luna p < 1e-8, Luna against Gemini p = 0.0013, Jev against Gemini
   p = 0.022. Holm-adjusted: p < 1e-7, p = 0.0026, p = 0.022.
8. Wrong of confident on all 1,980 items: Jev 78 of 1,069, Luna 171 of 1,279, Gemini 31 of 865.
9. Trusted items, wrong of confident on DROP against the other five sources. Jev: 6 of 104 against 1 of 882,
   p < 1e-5. Luna: 20 of 130 against 34 of 1,006, p < 1e-6. Gemini: 4 of 104 against 13 of 742, p = 0.15.
10. Trusted items, wrong of confident by source:
    - Jev: DROP 6 of 104, FinanceBench 0 of 60, RAGTruth 0 of 132, covidQA 0 of 291, halueval 1 of 231,
      pubmedQA 0 of 168.
    - Luna: DROP 20 of 130, FinanceBench 19 of 119, RAGTruth 8 of 147, covidQA 4 of 288, halueval 0 of 262,
      pubmedQA 3 of 190.
    - Gemini: DROP 4 of 104, FinanceBench 13 of 98, RAGTruth 0 of 39, covidQA 0 of 250, halueval 0 of 220,
      pubmedQA 0 of 135.
11. McNemar tests of accuracy on all 1,980 items. Jev against Luna: 154 items only Jev gets right, 99 only Luna,
    p < 0.001. Jev against Gemini: 79 and 190, p < 1e-10. Luna against Gemini: 101 and 267, p < 1e-17.
12. ECE on the trusted items: Jev 0.03, Luna 0.07, Gemini 0.02.

## Claims about the two samples combined (2,580 items)

13. 2,167 items are trusted.
14. Wrong of confident on the trusted items: Jev 12 of 1,292 (0.9%), Luna 66 of 1,478 (4.5%), Gemini 21 of 1,091
    (1.9%).
15. Fisher tests on claim 14: Jev against Luna p < 1e-8, Luna against Gemini p < 0.001, Jev against Gemini
    p = 0.05.
16. Accuracy on all 2,580 items: Jev 78.2%, Luna 75.8%, Gemini 83.8%.
17. Trusted items, wrong of confident on DROP against the other sources: Jev 11 of 141 against 1 of 1,151, Luna
    27 of 172 against 39 of 1,306, Gemini 7 of 139 against 14 of 952. On FinanceBench: Jev 0 of 82, Luna 22 of
    156, Gemini 14 of 122.

## Outcome

The independent script (`analysis/independent_check_halubench_extra.py`) reproduces all 17 claims. Notes from the
check:

- Claim 12 holds for bins over the range 0 to 1. With bins over 0.5 to 1, Jev's and Gemini's values round
  differently. The write-up doesn't use these three numbers.
- In claim 15, the p-value for Jev against Gemini on the combined samples is 0.0515, so it is not significant at
  0.05. The write-up reports the combined rates without a test. The planned tests are on the new sample only.
