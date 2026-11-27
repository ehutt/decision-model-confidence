# Error-pattern claims to verify independently

Recompute each number from the raw files only. Do not read or import anything in `src/`.

## Data layout

- `data/proofwriter.jsonl`, `data/judgebench.jsonl`, `data/halubench.jsonl`: one item per line with `id`, `state`,
  `expected`, and `metadata`.
  - ProofWriter: `metadata.depth` (0 to 5). The statement is the text after the last `Statement: ` in `state`. A
    statement is negated when it contains the word `not`.
  - JudgeBench: `metadata.category` in {mmlu, livebench-math, livebench-reasoning, livecodebench} and
    `metadata.source` (for example `mmlu-pro-history`). Label `A` means the response shown first.
  - HaluBench: `metadata.source` in {DROP, FinanceBench, RAGTruth, covidQA, halueval, pubmedQA}.
- `results/<dataset>/<run>.jsonl`: one line per item, `{"id": ..., "result": {"label", "confidence", ...}}`. Runs used
  here: `jev`, `luna`, `opus-5.5`, `sol-6.1`. A result with an `error` key is a failed call: exclude it from that
  model's statistics.
- An answer is correct when `label == expected`. A confident answer has `confidence >= 0.95`. A confident error is a
  confident answer that is wrong.

## Claims

1. ProofWriter, Luna: 17 confident errors. 16 are items labeled True that Luna answers Unknown. 1 is an item
   labeled False that Luna answers Unknown.
2. ProofWriter, Luna, items at depth 2 to 5 by label, wrong of confident answers: True 16 of 19, False 1 of 2,
   Unknown 0 of 22. Over all depths, Unknown is 0 of 34.
3. ProofWriter, Jev: 1 confident error, an item labeled Unknown that Jev answers True. By label, confident answers:
   True 131, False 124, Unknown 58.
4. ProofWriter, items labeled Unknown (180): 94 statements are positive and 86 are negated. Jev's accuracy is 93.6%
   on the positive ones and 54.7% on the negated ones. Luna's is 88.3% and 82.6%.
5. ProofWriter, Jev, the 86 negated statements labeled Unknown: Jev answers True on 32, False on 7, and Unknown
   on 47. Luna answers True on 2, False on 13, and Unknown on 71.
6. ProofWriter, label by negation: 175 of the 180 items labeled False are negated statements, and 171 of the 180
   labeled True are positive.
7. JudgeBench, Luna, confident errors of confident answers, by position of the correct response: second 41 of 126,
   first 12 of 191. Jev: second 1 of 119, first 5 of 83.
8. JudgeBench, by category, confident errors of confident answers. Luna: livebench-math 14 of 71, mmlu 28 of 145,
   livebench-reasoning 7 of 45, livecodebench 4 of 56. Jev: mmlu 6 of 133, and 0 of 69 across the other three
   categories together.
9. JudgeBench, Jev's 6 confident errors by source: mmlu-pro-history 3, and 1 each in biology, economics, and
   psychology. Luna's largest MMLU subject is mmlu-pro-philosophy with 7 of 9.
10. HaluBench, all 600 items, confident errors by source. Jev (21): DROP 7, RAGTruth 5, pubmedQA 5, halueval 2,
    FinanceBench 1, covidQA 1. Luna (49): RAGTruth 14, pubmedQA 13, DROP 11, FinanceBench 5, covidQA 3, halueval 3.
11. HaluBench, all 600 items, confident errors by label. Jev: 14 on items labeled PASS, 7 on FAIL. Luna: 35 and 14.
12. HaluBench, the 504 items where Opus 5.5 and Sol 6.1 both answer and are both correct. Jev: 5 confident errors,
    all 5 from DROP (of 37 confident DROP answers). Luna: 12 confident errors: DROP 7 (of 42), FinanceBench 3,
    RAGTruth 1, covidQA 1, pubmedQA 0, halueval 0.
13. HaluBench, the same 504 items, counts by source: DROP 89, FinanceBench 94, RAGTruth 72, covidQA 95,
    halueval 85, pubmedQA 69.
14. ProofWriter, Jev, items at depth 2 to 5 by label, wrong of confident answers: True 0 of 73, False 0 of 65,
    Unknown 1 of 34.
15. ProofWriter: Jev is wrong on 45 items labeled Unknown. Opus 5.5 answers Unknown on 43 of those 45 and Sol 6.1
    on all 45. Jev's one confident error is the item whose statement is "Anne is not kind."
16. JudgeBench, Jev, confident answers by category, none of them wrong: livebench-math 36, livebench-reasoning 19,
    livecodebench 14.
17. HaluBench, the 504 items from claim 12, confident answers by source. Luna: DROP 42, FinanceBench 37,
    RAGTruth 52, covidQA 89, pubmedQA 56, halueval 66. Jev: DROP 37, FinanceBench 22, RAGTruth 53, covidQA 85,
    pubmedQA 50, halueval 59.

## Outcome

The independent script (`analysis/independent_check_patterns.py`) reproduces all 17 claims. Two notes from the
check:

- Jev's one confident error on ProofWriter has a confidence of exactly 0.95, so it counts only because the cutoff
  is `>= 0.95`.
- The counts in claim 3 are by expected label. By Jev's own answer they are True 132, False 124, Unknown 57.
