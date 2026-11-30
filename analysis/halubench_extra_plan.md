# Plan for the extra HaluBench sample

Written on November 29, 2026, before any model answered the new items.

## Why

On the first 600 HaluBench items, the three decision models can't be ranked. On the 504 items with trusted labels,
Jev is wrong on 5 of 306 answers at 0.95 or higher, Luna on 12 of 342, and Gemini on 4 of 245. No pairwise
difference is significant. Detecting the Jev and Luna gap with 80% power needs about 1,100 confident answers per
model.

## Sample

`data/halubench-extra.jsonl`: 1,980 items that are not in the first sample. Up to 170 per source dataset and
label, drawn with a fixed seed. RAGTruth has only 110 unused FAIL items.

## Models

Jev, Luna, and Gemini Decision 1, plus Opus 5.5 and Sol 6.1 with self-reported confidence. The frontier models
define the trusted labels. No repeats and no Luna text-model runs on these items.

## Definitions

Same as the rest of the study. An answer is confident at 0.95 or higher. A label is trusted when Opus 5.5 and
Sol 6.1 both answer and both agree with it.

## Tests

The first 600 items produced the hypotheses, so the new 1,980 items are the confirmatory sample.

1. **Primary.** For each pair of decision models, a two-sided Fisher exact test on wrong answers out of confident
   answers, on the trusted labels of the new items. Three tests, Holm-corrected.
2. **DROP.** For each decision model, a two-sided Fisher exact test of confident errors on DROP against the other
   five sources, on the trusted labels of the new items. Three tests, Holm-corrected.
3. **Accuracy.** An exact McNemar test for each pair of decision models on all new items.

I also report every number on the combined 2,580 items and on all labels, as description.
