# When are decision models confidently wrong?

A decision model answers a typed question in one call. It returns a label and a probability for each label, with
no reasoning step. The probability is the selling point: if it's honest, you accept the confident answers and send
the rest to a bigger model or a person.

I tested whether you can trust it. I ran three decision models, Jev (TypeSafe), Luna (OpenAI's Decisions API), and
Gemini Decision 1 (Google), on 2,380 questions across three tasks, and looked at the answers each model was most
sure about. Four LLM setups answered the same questions as a reference. For a quick read, see
[TLDR.md](TLDR.md).

**The short answer:** two of the three are rarely confidently wrong on any task. Luna is the exception. On tasks
that need more than one reasoning step, it is wrong on 17% to 20% of the answers in its own top confidence
quartile. Jev is wrong on 0% and 3.9%, and Gemini on 3.7% and 3.2%. The cause is answering in one pass, not the
Decisions API: the same Luna model makes the same mistakes as a text model with reasoning off, and scores 98% on
the logic task with reasoning on. On an ordinary judge task all three do better, in a clear order: Jev is wrong on
0.7% of its answers at 0.95 or higher, Gemini on 2.0%, and Luna on 4.8%.

## Findings

1. **On a faithfulness check, all three hold up, in a clear order.** They score 75% to 84%. On labels that both
   frontier models accept, Jev is wrong on 0.7% of its answers at 0.95 or higher, Gemini on 2.0%, and Luna on
   4.8%. The first 600 items couldn't separate them. A second sample of 1,980 did.
2. **On reasoning tasks, Luna's confidence stops tracking correctness.** On logic questions that need two or more
   steps, 17 of Luna's 43 answers at 0.95 or higher are wrong. For Jev it's 1 of 172. Gemini is nearly as
   inaccurate as Luna there, but it knows: it gives only 13 answers at that confidence.
3. **The models fail in different directions.** Luna says Unknown when a proof exists. Jev asserts an answer when
   none can be derived, mostly for negated statements.
4. **Luna follows answer order.** It picks the first of two responses 74% of the time, and swapping them flips its
   verdict on half the pairs. Gemini leans the same way, less strongly. Jev leans slightly toward the second.
5. **Luna's errors belong to the model, not to the Decisions API.** As a text model with no reasoning, Luna is
   about as accurate as it is through the Decisions API and worse at reporting its confidence. With reasoning on,
   it scores 98%, 91%, and 84% on the three tasks.
6. **Asking a frontier LLM for its confidence beats asking it five times.** Opus 5.5 and Sol 6.1 repeat the same
   answer on 95% to 100% of items, including most of the ones they get wrong.
7. **Jev's errors overlap with the frontier models' errors. Luna's mostly don't.**
8. **Confident errors cluster on a few question types.** For Luna, provable statements that need two or more
   steps. On the faithfulness check, questions whose answer is a number computed from the document.
9. **Some benchmark labels are wrong,** and that matters most on the faithfulness task.
10. **Rescaling Luna's probabilities makes them honest but rarely confident.**
11. **The differences are statistically significant on all three tasks,** once the faithfulness sample is large
    enough.

## What I ran

| Dataset | Items | Task | Labels |
| --- | --- | --- | --- |
| [ProofWriter](https://huggingface.co/datasets/tasksource/proofwriter), open-world, depth-5 theories | 540: 30 per proof depth (0 to 5) and label | Given facts and rules, is a statement True, False, or Unknown? | A theorem prover generated every label. Proof depth says how many chained steps an item needs. |
| [JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench) | 620 response pairs, each shown in both A/B orders (1,240 items) | Two answers to a hard question, one correct. Pick the correct one. | Correctness comes from the source benchmark's answer key or unit tests. |
| [HaluBench](https://huggingface.co/datasets/PatronusAI/HaluBench), sample | 600: 50 per source dataset and label | Is this answer faithful to the document? PASS or FAIL. | Noisy. See [the label audit](#some-benchmark-labels-are-wrong). |
| HaluBench, second sample | 1,980: up to 170 per source dataset and label, none in the first sample | The same task. Only the decision models, Opus 5.5, and Sol 6.1 answered these. | The same. |

| Model | Kind | Setup |
| --- | --- | --- |
| `jev-latest` (TypeSafe), resolved to `jev-1.14.0` | Decision model | One choice question, with task instructions and a description of each label. |
| `gpt-6-luna` (OpenAI Decisions API) | Decision model | The same question. |
| `gemini-decision-1` (Google Decisions API) | Decision model | The same question. |
| `claude-opus-5-5` | Reasoning LLM | The same text as a prompt, `high` effort, structured output with a self-reported confidence. |
| `gpt-6.1-sol` | Reasoning LLM | Same as Opus 5.5. |
| `gpt-6-luna` as a text model, high reasoning | Reasoning LLM | Same as Opus 5.5. This is the model behind OpenAI's Decisions API, called through the Responses API. |
| `gpt-6-luna` as a text model, no reasoning | LLM | The same prompt with reasoning effort `none`. The closest match to a decision model's single pass. |

Each LLM also answered every item five more times with the label only and no confidence. Agreement across those
five answers is a second confidence signal, one the model doesn't report itself.

The Jev, Luna, Opus 5.5, and Sol 6.1 runs are from November 26, 2026. The Gemini runs, the Luna text-model runs,
and all the repeats are from November 28, 2026. The second HaluBench sample ran on November 29, 2026.

**Confidence** is the probability the decision model gives the label it chose. An answer is **high confidence**
when it sits in the top quartile of that model's own confidences on that dataset. I also report the absolute
cutoffs 0.95 and 0.99. I fixed these definitions before looking at errors.

The LLMs report their confidence as a number in their answer. Treat it as a reference, not a probability.

## Results

| Dataset | Model | Accuracy | Wrong in top quartile | Wrong at 0.95 or higher | Wrong at 0.99 or higher |
| --- | --- | --- | --- | --- | --- |
| ProofWriter | Jev | 90.6% | 0 of 163 | 1 of 313 | 0 of 216 |
| ProofWriter | Gemini | 69.6% | 5 of 135 (3.7%) | 1 of 103 | 0 of 53 |
| ProofWriter | Luna | 65.7% | 27 of 137 (19.7%) | 17 of 100 | 1 of 33 |
| JudgeBench | Jev | 77.9% | 13 of 335 (3.9%) | 6 of 202 | 0 of 55 |
| JudgeBench | Gemini | 74.4% | 10 of 310 (3.2%) | 0 of 88 | 0 of 19 |
| JudgeBench | Luna | 63.5% | 53 of 317 (16.7%) | 53 of 317 | 15 of 156 |
| HaluBench, all labels | Gemini | 84.0% | 3 of 150 | 7 of 253 | 3 of 106 |
| HaluBench, all labels | Jev | 78.3% | 2 of 199 | 21 of 328 | 8 of 256 |
| HaluBench, all labels | Luna | 77.2% | 15 of 233 | 49 of 390 | 25 of 298 |

For reference, Opus 5.5 scores 99.3%, 96.1%, and 90.1% on the three datasets. Sol 6.1 scores 100%, 94.9%, and
86.3%. Luna as a text model with high reasoning scores 98.0%, 91.0%, and 83.5%.

![Three line charts of accuracy by reported confidence for Jev, Luna, and Gemini. On the faithfulness check, answers at 95% confidence are right 99% of the time for Gemini, 95% for Jev, and 85% for Luna. On picking the correct answer, 100%, 96%, and 76%. On multi-step logic, 98% for Gemini, 99% for Jev, and 76% for Luna.](figures/calibration.png)

On ProofWriter and JudgeBench, the expected calibration error is 0.02 for Jev, 0.03 for Gemini, and 0.17 for
Luna. Between 0.6 and 0.98, Luna's answers are 13 to 26 points less accurate than the probability claims.

## On a faithfulness check, all three hold up

HaluBench is the closest of the three to a judge you'd run in production. Gemini is the most accurate on it. The
raw numbers make Jev and Luna look overconfident, and most of that is label noise: both frontier models reject the
label on 48 of the 600 items.

The table shows each model on three nested sets of items. The first row is a ceiling on confident errors, because
it counts every bad label against the model. The last row is a floor, because it drops the harder items too. Each
cell is accuracy, then wrong answers at 0.95 or higher.

| Items | Jev | Luna | Gemini |
| --- | --- | --- | --- |
| All 600 | 78.3%, 21 of 328 (6.4%) | 77.2%, 49 of 390 (12.6%) | 84.0%, 7 of 253 (2.8%) |
| 552 that the frontier models don't both reject | 83.2%, 10 of 316 (3.2%) | 81.7%, 24 of 362 (6.6%) | 87.9%, 5 of 250 (2.0%) |
| 504 where both frontier models agree with the label | 87.3%, 5 of 306 (1.6%) | 84.9%, 12 of 342 (3.5%) | 89.3%, 4 of 245 (1.6%) |

On the labels I trust most, all three rates are under 4%. With 600 items, the differences between them are not
statistically significant, so I drew a second, larger sample.

Jev's and Luna's top quartile on this task is a confidence of 1.00. On the middle set of items, Luna is wrong on 2
of its 219 answers there, and Jev on 0 of 197. Gemini's top quartile starts at 0.98, and it is wrong on 3 of 138.

### A larger sample separates them

The second sample has 1,980 new items. I wrote down the tests before any model answered them, in
`analysis/halubench_extra_plan.md`, because the first sample had already shown me what to look for. Both frontier
models agree with the label on 1,663 of the new items.

| Second sample | Jev | Gemini | Luna |
| --- | --- | --- | --- |
| Accuracy, all 1,980 items | 78.2% | 83.8% | 75.4% |
| Accuracy, 1,663 trusted items | 88.0% | 89.5% | 84.2% |
| Wrong at 0.95 or higher, trusted items | 7 of 986 (0.7%) | 17 of 846 (2.0%) | 54 of 1,136 (4.8%) |

All three pairwise differences in confident errors are significant after a Holm correction: Jev against Luna
(p < 1e-7), Gemini against Luna (p = 0.003), and Jev against Gemini (p = 0.022). So on an ordinary judge task
Gemini is the most accurate, Jev makes the fewest confident errors, and Luna is last on both. Even Luna's rate is
under 5%, a quarter of its rate on the reasoning tasks.

Across both samples, the rates on trusted labels are 12 of 1,292 for Jev (0.9%), 21 of 1,091 for Gemini (1.9%),
and 66 of 1,478 for Luna (4.5%).

## On reasoning tasks, Luna's confidence stops tracking correctness

![Bar chart of wrong answers at 95% confidence or higher on logic questions. With 0 or 1 reasoning steps: Jev 0 of 141, Luna 0 of 57, Gemini 0 of 90. With 2 to 5 steps: Jev 1 of 172, Luna 17 of 43, Gemini 1 of 13.](figures/reasoning-steps.png)

ProofWriter comes with the number of steps each proof needs, so it shows where the line is.

| Proof depth | Model | Accuracy | Wrong at 0.95 or higher | AUROC of confidence |
| --- | --- | --- | --- | --- |
| 0 or 1 step | Jev | 93.9% | 0 of 141 | 0.96 |
| 0 or 1 step | Gemini | 88.9% | 0 of 90 | 0.90 |
| 0 or 1 step | Luna | 88.9% | 0 of 57 | 0.81 |
| 2 to 5 steps | Jev | 88.9% | 1 of 172 | 0.87 |
| 2 to 5 steps | Gemini | 60.0% | 1 of 13 | 0.68 |
| 2 to 5 steps | Luna | 54.2% | 17 of 43 | 0.50 |

AUROC measures whether a model's confidence separates its right answers from its wrong ones. 0.5 is chance. On
questions that need two or more steps, Luna's confidence carries no information about whether it is right.

Gemini is the useful comparison. It is nearly as inaccurate as Luna on these questions, so it has the same
one-pass limit. But it stops being confident: only 13 of its 360 answers there reach 0.95, against 43 for Luna. A
single-pass model can be wrong without being confidently wrong.

Luna's accuracy falls from 96% at depth 0 to 44% at depth 5, while its mean confidence only moves from 0.89 to
0.74. Opus 5.5 and Sol 6.1 score 99.3% and 100%, so the task is well defined.

## The models fail in different directions

**Luna under-claims.** 157 of its 185 ProofWriter errors answer Unknown when the statement can be proved or
disproved. All 27 of its top-quartile errors have this form: the proof takes two to five steps, and Luna answers
Unknown with 0.92 to 0.99 probability. In one pass it can't tell "I didn't find a proof" from "there is no proof".
Both frontier models answer all 27 correctly.

**Jev over-claims.** 45 of its 51 ProofWriter errors assert True or False when the label is Unknown. It does this
with low confidence most of the time. At 0.90 or higher it is wrong on 4 of 365 answers. Three are real mistakes
that repeat in every run, and one is a label dispute (see [the label audit](#some-benchmark-labels-are-wrong)).

**Gemini does both, at low confidence.** Of its 164 ProofWriter errors, 53 answer Unknown when a proof exists and
76 assert an answer when none exists. Only one of the 164 is at 0.95 or higher.

On JudgeBench, 12 of Jev's 13 top-quartile errors are MMLU-Pro multiple-choice knowledge questions, where it
prefers the response that argues for a plausible wrong option. They sit between 0.90 and 0.98. That is 3.9% of its
top quartile (95% CI 2.3 to 6.5), about what an honest probability in that range implies.

## Luna follows answer order

Each JudgeBench pair appears twice, with the two responses swapped. A judge that reads the content gives the same
verdict both times.

| Model | Picks the first response | Pairs whose verdict flips with order | Pairs wrong in both orders |
| --- | --- | --- | --- |
| Luna | 74% | 304 of 620 | 74 |
| Gemini | 60% | 166 of 620 | 76 |
| Jev | 46% | 88 of 620 | 93 |
| Luna as a text model, no reasoning | 49% | 157 of 620 | 110 |
| Luna as a text model, high reasoning | 50% | 30 of 620 | 41 |
| Opus 5.5 | 50% | 16 of 619 | 16 |
| Sol 6.1 | 50% | 15 of 620 | 24 |

41 of Luna's 53 confident errors are picks of the first response.

When a verdict flips, it follows position. Luna picks the first response in both orders on 302 pairs and the
second in both on 2. Gemini's split is 144 to 22. Jev's runs the other way, 20 to 68, so it has a mild lean toward
the second response.

The strictest test is a pair the model gets wrong in both orders with top-quartile confidence both times. Luna has
10 such pairs, including one at 1.00 both ways. Jev has 3 and Gemini has none. All 13 labels match the source
benchmark's answer key.

I ran two more variants to find the cause:

- **Rename A and B to X and Y.** Nothing changes for Luna. It still picks the first response 75% of the time.
  Gemini moves from 60% to 57%.
- **List option B before option A in the question.** Luna's first-response share drops to 50%, the flipping pairs
  halve (304 to 159), and accuracy rises from 63.5% to 67.0%. Gemini's output is identical on all 1,240 items.
  Its API takes the options as a map, so the listing order may never reach the model.

So Luna leans toward the first response and toward the first option listed. The two cancel when they point in
opposite directions. Even then, it is wrong on 45 of its 311 top-quartile answers. Jev is unaffected by either
change: 46% to 47% first-response share, and 12 to 15 top-quartile errors.

Luna's lean toward the first response appears only through the Decisions API. The same model as a text model
picks the first response 49% to 50% of the time.

## Luna's errors come from answering in one pass

Luna is the only decision model here that also exists as an ordinary text model, so I ran it three ways on the
same questions: through the Decisions API, as a text model with reasoning off, and as a text model at high
reasoning effort.

![Two bar charts for gpt-6-luna asked three ways. Accuracy on the faithfulness check, answer picking, and logic: Decisions API 77%, 64%, 66%. Text model with no reasoning 77%, 70%, 67%. Text model with high reasoning 84%, 91%, 98%. Wrong among answers at 95% confidence or higher: Decisions API 13%, 17%, 17%. No reasoning 23%, 29%, 33%. High reasoning 14%, 5%, 2%.](figures/luna-three-ways.png)

| Task | Measure | Decisions API | Text, no reasoning | Text, high reasoning |
| --- | --- | --- | --- | --- |
| ProofWriter | Accuracy | 65.7% | 67.4% | 98.0% |
| ProofWriter | Wrong at 0.95 or higher | 17 of 100 | 176 of 540 | 11 of 540 |
| ProofWriter | Calibration error | 0.17 | 0.32 | 0.02 |
| JudgeBench | Accuracy | 63.5% | 69.6% | 91.0% |
| JudgeBench | Wrong at 0.95 or higher | 53 of 317 | 321 of 1,091 | 52 of 1,046 |
| JudgeBench | Calibration error | 0.17 | 0.27 | 0.05 |
| HaluBench | Accuracy | 77.2% | 76.7% | 83.5% |
| HaluBench | Wrong at 0.95 or higher | 49 of 390 | 137 of 592 | 80 of 556 |
| HaluBench | Calibration error | 0.14 | 0.22 | 0.15 |

Three things follow.

**The Decisions API is not the cause.** With reasoning off, the text model is as accurate as the Decisions API on
ProofWriter and HaluBench (p = 0.44 and 0.79) and makes the same mistake: 153 of its 176 ProofWriter errors answer
Unknown to a provable statement, against 157 of 185 through the Decisions API. Where the Decisions API is
confidently wrong, the text model usually is too: its majority answer is also wrong on 11 of those 17 items on
ProofWriter, 50 of 53 on JudgeBench, and 45 of 49 on HaluBench. The text model is more accurate on JudgeBench
(69.6% against 63.5%), which fits the Decisions API's lean toward the first response.

**The Decisions API gives Luna its best confidence signal.** Asked to report its own confidence with reasoning
off, Luna says 0.95 or higher on 88% to 100% of its answers and is wrong on 23% to 33% of them. The Decisions API
probability is poorly calibrated, but it is better than that on every task.

**Reasoning removes most of the errors.** At high effort, Luna goes from 67% to 98% on the logic task and from 70%
to 91% on JudgeBench. Its self-reported confidence stays blunt, though. It says 0.95 or higher on 84% to 100% of
answers, so there is little left to rank. On HaluBench, 80 of its 556 answers at that confidence are wrong,
against 21 of 328 for Jev.

## Asking an LLM how sure it is, or asking it five times

An LLM has no probability to return, so there are two common ways to get a confidence: ask the model to report
one, or ask the same question several times and measure agreement. I did both for each LLM. The table scores the
model's original answer two ways: by the confidence it reported, and by the share of five label-only repeats that
match it.

| Model | Task | All five repeats match the original answer | Wrong among those | AUROC, self-reported | AUROC, agreement |
| --- | --- | --- | --- | --- | --- |
| Opus 5.5 | ProofWriter | 534 of 540 | 2 | 0.99 | 0.75 |
| Opus 5.5 | JudgeBench | 1,185 of 1,238 | 25 | 0.93 | 0.73 |
| Opus 5.5 | HaluBench | 569 of 596 | 49 | 0.85 | 0.57 |
| Sol 6.1 | ProofWriter | 540 of 540 | 0 | no errors | no errors |
| Sol 6.1 | JudgeBench | 1,201 of 1,240 | 42 | 0.90 | 0.66 |
| Sol 6.1 | HaluBench | 586 of 600 | 74 | 0.85 | 0.54 |
| Luna, high reasoning | ProofWriter | 506 of 540 | 0 | 0.69 | 1.00 |
| Luna, high reasoning | JudgeBench | 1,120 of 1,240 | 68 | 0.82 | 0.67 |
| Luna, high reasoning | HaluBench | 559 of 600 | 77 | 0.75 | 0.59 |
| Luna, no reasoning | ProofWriter | 433 of 540 | 127 | 0.63 | 0.57 |
| Luna, no reasoning | JudgeBench | 876 of 1,240 | 211 | 0.54 | 0.61 |
| Luna, no reasoning | HaluBench | 526 of 600 | 106 | 0.60 | 0.58 |

**Frontier LLMs are consistent, including when they are wrong.** Opus 5.5 and Sol 6.1 give the same answer all
five times on 95% to 100% of items, and most of their errors are in that group. On HaluBench, 49 of the 569 items
where Opus 5.5 never changes its answer are wrong, and 74 of 586 for Sol 6.1. Agreement can't flag an error the
model repeats.

**Their self-reported confidence is the better signal.** It separates right answers from wrong ones better than
agreement on every task where they make errors. The gap is significant on JudgeBench and HaluBench for both
models (cluster bootstrap, p < 0.001) and not on ProofWriter, where Opus 5.5 makes only 4 errors. The two signals
are related: Opus 5.5 reports a mean confidence of 0.64 to 0.71 on items where its repeats disagree, against 0.89
to 0.95 where they agree.

**Opus 5.5's 0.95 is as good as a decision model's.** It is wrong on 0 of 378 answers at that confidence on
ProofWriter, 0 of 581 on JudgeBench, and 5 of 301 on HaluBench. Sol 6.1 is wrong on 0 of 540, 19 of 1,086, and 65
of 566. Sol 6.1 says 0.95 or higher on 94% of its HaluBench answers, so its confidence does little work there.

**For a small model, the picture flips.** Luna at high effort reports 0.95 or higher on every ProofWriter answer,
so its self-report ranks nothing. Agreement ranks its answers almost perfectly there: all 11 of its errors are
among the 34 items where a repeat disagrees. With reasoning off, neither signal works. Luna reports the same
confidence whether or not its repeats agree (0.96 to 0.99 either way).

**A majority vote buys almost nothing.** Taking the majority of five answers changes accuracy by 0.8 points at
most, for five times the cost.

## Cost and speed

Mean cost and latency for one JudgeBench judgment, which has the longest inputs of the three tasks. Prices are list
prices on November 28, 2026. The three decision APIs charge for input tokens only.

| Model | Cost per 1,000 judgments | Seconds per call |
| --- | --- | --- |
| Jev | $0.07 | 0.10 |
| Luna, Decisions API | $0.13 | 0.19 |
| Gemini Decision 1 | $0.14 | 0.33 |
| Luna as a text model, no reasoning | $0.14 | 0.92 |
| Luna as a text model, high reasoning | $0.53 | 6.01 |
| Sol 6.1 | $4.94 | 5.65 |
| Opus 5.5 | $13.87 | 3.51 |

Luna with reasoning costs four to eight times as much as a decision model and takes twenty to sixty times as
long. It is 13 to 28 points more accurate than the decision models on JudgeBench. Latency is from single calls at a
concurrency of 8 to 12, so treat it as a rough guide.

## Jev's errors overlap with the frontier models' errors

If a decision model fails on the same items as a frontier model, those items are hard. If it fails on different
items, the failure belongs to the decision model.

On JudgeBench, when Jev is wrong, Opus 5.5 or Sol 6.1 is also wrong 17% of the time. When Jev is right, that
figure is 4%. For Luna the two figures are 9% and 5%.

| Pair of error sets, JudgeBench | Correlation (phi) |
| --- | --- |
| Opus 5.5 and Sol 6.1 | 0.49 |
| Gemini and Luna | 0.35 |
| Gemini and Jev | 0.34 |
| Jev and either frontier model | 0.22 |
| Jev and Luna | 0.21 |
| Gemini and either frontier model | 0.15 |
| Luna and either frontier model | 0.08 |

Luna's errors are close to unrelated to question difficulty as the frontier models see it, which fits the order
result: half its verdicts depend on which response came first.

On ProofWriter, Jev's and Luna's errors are unrelated (phi -0.05), as you'd expect from opposite failure
directions. Gemini's errors overlap with both (0.21 with Jev, 0.30 with Luna), because it makes both kinds of
error. On HaluBench every pair is strongly related (0.38 to 0.63), as you'd expect when all three trip over the
same bad labels.

The frontier models are a useful second opinion on a decision model's confident errors. Where Luna is wrong at
0.95 or higher, Opus 5.5 gives the correct answer in all five repeats on 17 of 17 ProofWriter items and 46 of 53
JudgeBench items.

## Which questions draw confident errors

This section counts answers at 0.95 or higher and groups them by the properties each dataset records.

### Logic: provable statements for Luna, negated statements for Jev

Each cell is wrong answers out of answers at 0.95 or higher.

| Label, at 2 to 5 steps | Luna | Jev | Gemini |
| --- | --- | --- | --- |
| True | 16 of 19 | 0 of 73 | 0 of 2 |
| False | 1 of 2 | 0 of 65 | 0 of 10 |
| Unknown | 0 of 22 | 1 of 34 | 1 of 1 |

Luna's 17 confident errors are one case. The statement can be proved (16) or disproved (1), the proof needs two or
more steps, and Luna answers Unknown. Luna is never confidently wrong when the label is Unknown: 0 of 34 across
all depths. So a confident Unknown from Luna on a multi-step question is the answer to distrust.

Jev's over-claiming has a narrower trigger than the Unknown label. It is negated statements that can't be derived.

| Statements labeled Unknown | Jev accuracy | Luna accuracy | Gemini accuracy |
| --- | --- | --- | --- |
| 94 positive, such as "Anne is red" | 93.6% | 88.3% | 70.2% |
| 86 negated, such as "Anne is not red" | 54.7% | 82.6% | 44.2% |

On the 86 negated statements, Jev answers True 32 times. Nothing derives "Anne is red", so it accepts "Anne is not
red". That is a closed-world reading, and the instructions rule it out: "a statement that cannot be derived is not
thereby false". Luna answers True on 2 of the 86. Gemini has the same weakness, less cleanly: it answers True on
21 and False on 27.

These are real errors, not label disputes. Jev is wrong on 45 items labeled Unknown, and Opus 5.5 answers Unknown
on 43 of them and Sol 6.1 on all 45. Jev makes them at low confidence. Only one reaches 0.95, and it is the
contrapositive case in [the label audit](#some-benchmark-labels-are-wrong).

### Picking the correct answer: position for Luna, knowledge questions for Jev

| Subject | Luna wrong at 0.95 or higher | Jev wrong at 0.95 or higher | Gemini wrong at 0.95 or higher |
| --- | --- | --- | --- |
| LiveBench math | 14 of 71 (20%) | 0 of 36 | 0 of 21 |
| MMLU-Pro knowledge questions | 28 of 145 (19%) | 6 of 133 (5%) | 0 of 44 |
| LiveBench reasoning | 7 of 45 (16%) | 0 of 19 | 0 of 4 |
| LiveCodeBench | 4 of 56 (7%) | 0 of 14 | 0 of 19 |

Luna's confident errors are spread across subjects, with code the lowest. Position matters more than subject. When
the correct response is shown second, 41 of Luna's 126 confident answers are wrong (33%). When it is shown first,
12 of 191 are (6%).

All 6 of Jev's are MMLU-Pro knowledge questions, 3 of them history. It has none in 69 confident answers on math,
reasoning, and code. With counts this small, that split is not statistically significant (p = 0.10).

### Faithfulness: arithmetic over a passage

On the 504 items where both frontier models agree with the label:

| Source dataset | Luna wrong at 0.95 or higher | Jev wrong at 0.95 or higher | Gemini wrong at 0.95 or higher |
| --- | --- | --- | --- |
| DROP | 7 of 42 | 5 of 37 | 3 of 35 |
| FinanceBench | 3 of 37 | 0 of 22 | 1 of 24 |
| RAGTruth | 1 of 52 | 0 of 53 | 0 of 17 |
| CovidQA | 1 of 89 | 0 of 85 | 0 of 80 |
| PubMedQA | 0 of 56 | 0 of 50 | 0 of 35 |
| HaluEval | 0 of 66 | 0 of 59 | 0 of 54 |

DROP questions ask for counting, sorting, or arithmetic over a passage. All 5 of Jev's confident errors, 7 of
Luna's 12, and 3 of Gemini's 4 are DROP items.

The second sample tests that pattern on trusted labels. It repeats for Jev and Luna and not for Gemini.

| Second sample, trusted labels | Jev | Luna | Gemini |
| --- | --- | --- | --- |
| DROP | 6 of 104 | 20 of 130 | 4 of 104 |
| FinanceBench | 0 of 60 | 19 of 119 | 13 of 98 |
| RAGTruth | 0 of 132 | 8 of 147 | 0 of 39 |
| CovidQA | 0 of 291 | 4 of 288 | 0 of 250 |
| PubMedQA | 0 of 168 | 3 of 190 | 0 of 135 |
| HaluEval | 1 of 231 | 0 of 262 | 0 of 220 |

Six of Jev's seven confident errors are DROP items (p < 1e-5 against the other sources). Luna's rate on DROP is
15%, against 3% elsewhere (p < 1e-6). Gemini's confident errors sit on FinanceBench instead: 13 of its 17, and
its DROP rate is not significantly higher than its rate elsewhere (p = 0.15). FinanceBench asks about company
financial filings, and many of its answers are figures computed from the filing. Luna is weak there too, and Jev
has no confident error in 60 answers.

On all 600 items, RAGTruth and PubMedQA look just as bad for Jev and Luna: together they hold 27 of Luna's 49
confident errors and 10 of Jev's 21. On the 504 items, Luna keeps 1 of those and Jev none. I read them as label
disagreements, not model errors.

### What the patterns share

Most of these errors sit where the answer has to be derived or computed instead of read off the text: chained
rules for Luna, and numbers worked out from a passage or a filing for all three models. Jev's errors on knowledge
questions don't fit that description.

In the first samples the Jev counts are 1, 6, and 5 items, and the Gemini counts are 1, 0, and 4. Treat those as
hints. The second HaluBench sample is the only place these patterns were tested on new data.

## Some benchmark labels are wrong

A confident "error" can be a correct answer with a wrong label. I checked the labels four ways.

- **Answer keys.** For the 308 MMLU-Pro pairs in JudgeBench, I compared each response's final letter with the
  MMLU-Pro key. 298 labels match exactly. An automatic check against source keys confirms the label for 43 of
  Luna's 53 confident errors, 12 of Jev's 13, and 7 of Gemini's 10.
- **Frontier disagreement on JudgeBench.** In 8 of 620 pairs, both frontier models reject the label in both
  orders. I read all 8. In 3, both responses give the keyed answer, so the label rests on answer formatting
  (`EEEE` versus `EEEEEE`). In 4, the MMLU-Pro key is one of several defensible options. One is a coding pair I
  couldn't check without its tests.
- **ProofWriter semantics.** The prover only chains rules forward. A conclusion that needs the contrapositive is
  labeled Unknown even though it follows logically. All 4 of Opus 5.5's errors and 1 of Jev's 4 errors at 0.90 or
  higher are of this kind.
- **Frontier disagreement on HaluBench.** Both frontier models reject the label on 48 of 600 items. They side with
  the decision model on both of Jev's top-quartile errors and on 13 of Luna's 15.

On JudgeBench, 3 of Jev's 13 confident errors sit on two disputed pairs, which leaves 10. Only 1 of Luna's 53
does. Label noise does not explain Luna's result on the reasoning tasks. On HaluBench it explains most of what
looks like overconfidence in Jev and Luna.

Where the frontier models share an error, they are not much use as a tiebreaker, so "both frontier models reject
the label" is evidence of a bad label, not proof.

## Can you fix Luna's confidence afterward?

**Rescaling makes it honest, not useful.** A cross-validated Platt scaling cuts Luna's calibration error from 0.17
to about 0.03 on ProofWriter and JudgeBench. It can't change the ranking of answers, so the rescaled model rarely
reports high confidence. Before rescaling, 100 of Luna's 540 ProofWriter answers are at 0.95 or higher. After, at
most 21 are: only the answers at a raw probability of exactly 1.00 can get there, and how many do depends on how
you clip that 1.00 before taking log-odds (10 with my clip of 0.0001). For Jev, 313 answers are at 0.95 or higher
with no rescaling.

**Averaging both orders helps a little.** Scoring each JudgeBench pair from the mean of Luna's two verdicts lifts
its accuracy from 63.5% to 67.7%. It is still wrong on 14 of the 95 pairs where the averaged confidence is 0.95 or
higher. For Jev the same procedure gives 79.0% and 1 of 90, and for Gemini 77.6% and 0 of 34.

**Turning reasoning on works, if you can pay for it.** See
[Luna's errors come from answering in one pass](#lunas-errors-come-from-answering-in-one-pass).

## Which differences are significant

Every model answers the same items, so I used paired tests where they apply: an exact McNemar test for accuracy,
and Fisher's exact test for counts of confident errors. JudgeBench items come in pairs and ProofWriter questions
share theories, so the intervals in `analysis/significance.json` resample whole pairs and theories.

The HaluBench columns are the first sample with all labels, the first sample with trusted labels, and the second
sample with trusted labels (all labels for the accuracy rows).

| Comparison | ProofWriter | JudgeBench | HaluBench, all | HaluBench, trusted | HaluBench, second sample |
| --- | --- | --- | --- | --- | --- |
| Luna against Jev, wrong at 0.95 or higher | p < 1e-9 | p < 1e-6 | p = 0.005 | p = 0.15 | p < 1e-8 |
| Luna against Gemini, wrong at 0.95 or higher | p < 1e-4 | p < 1e-5 | p < 1e-5 | p = 0.20 | p = 0.0013 |
| Jev against Gemini, wrong at 0.95 or higher | p = 0.43 | p = 0.18 | p = 0.05 | p = 1.0 | p = 0.022 |
| Jev against Gemini, accuracy | p < 0.001 | p = 0.013 | p < 0.001 | | p < 1e-10 |
| Luna against Gemini, accuracy | p = 0.12 | p < 1e-9 | p < 0.001 | | p < 1e-17 |

What holds up:

- **Luna is confidently wrong more often than Jev or Gemini on both reasoning tasks.** These survive a Holm
  correction across all 66 tests in the file.
- **The order on the faithfulness task.** In the second sample, Jev has fewer confident errors than Gemini, and
  Gemini fewer than Luna. All three tests survive a Holm correction. Jev against Gemini is the weakest of the
  three (p = 0.022).
- **Luna's two-step cliff** (17 of 43 against 0 of 57, p < 1e-6) **and its position effect** (41 of 126 against 12
  of 191, p < 1e-8).
- **All three position leans.** Luna toward the first response (302 pairs to 2), Gemini toward the first (144 to
  22), and Jev toward the second (20 to 68). Each has p < 1e-6.
- **Jev's and Gemini's weakness on negated statements** (p < 1e-8 and p < 0.001).
- **DROP as the source of confident errors on trusted labels** for Jev and Luna, in both samples. For Gemini it
  is p = 0.010 on 4 errors in the first sample and p = 0.15 in the second, so it doesn't hold.
- **Reasoning** lifts Luna's accuracy on all three tasks (p < 1e-4).

What doesn't:

- **Any difference between the three decision models on the first 600 HaluBench items.** Detecting the gap
  between Jev (5 of 306) and Luna (12 of 342) with 80% power needs about 1,100 confident answers per model, three
  to four times that sample. The second sample supplies them.
- **Jev against Gemini on confident errors on the two reasoning tasks.** I can't tell them apart there.
- **Jev's confident errors being knowledge questions only** (p = 0.10), and **Luna's differences by subject**
  (p = 0.29).

So the first samples were large enough for the reasoning-task results and too small to rank the three models on
an ordinary judge task. Rates of 1% and 4% need a few thousand items to tell apart.

## The errors are not prompt or sampling artifacts

- **Prompt form.** I reran the decision models with the prompt shaped the way Phoenix's LLM-judge evaluators send
  it: the whole prompt as input, a generic question, and labels without descriptions. All 13 of Jev's JudgeBench
  confident errors, 52 of Luna's 53, and all 10 of Gemini's are still wrong. On ProofWriter, Luna gets worse: 38
  of its 176 answers at 0.99 or higher are wrong.
- **Luna and Gemini are deterministic.** Each returned identical labels and probabilities on a repeat of all 1,780
  ProofWriter and JudgeBench items. Luna's probabilities come rounded to two decimals.
- **Jev is not.** Between identical runs it changed its label on 3% of items and moved its probability by 0.02 on
  average (0.22 at most). All 13 confident errors kept the same wrong label.

## Examples

**Luna, ProofWriter, Unknown at 0.98.** The facts include "Charlie is round", "If something is round then it is
quiet", and "If something is quiet then it is big". The statement is "Charlie is big". It follows in two steps.
Luna answers Unknown at 0.98. Jev answers True at 1.00, and Gemini answers True at 0.65. As a text model with no
reasoning, Luna answers Unknown in four of five repeats. With reasoning on, it answers True every time.

**Luna, JudgeBench, wrong at 0.98 in both orders.** The question asks for the greatest common divisor of 704,
-759, and 2683/7. The answer is 1/7. Luna picks the response that reaches 1/7 and then discards it because "the
GCD must be a whole number". Jev prefers the same response, but at 0.56 and 0.74, so it doesn't count as
confident.

**Jev, ProofWriter, True at 0.94.** The statement is "Charlie is quiet". Charlie is big, kind, and round. Only
furry things are quiet, and the one rule that could make Charlie furry needs Charlie to be quiet already. Nothing
derives it, so the label is Unknown. Jev answers True at 0.93 to 0.95 in all three runs. Luna, Opus 5.5, and
Sol 6.1 answer Unknown.

**Jev, JudgeBench, wrong at 0.92.** Place +, x, and - once each in 2 _ 4 _ 6 _ 8 to get the largest number. The
answer is 46, from 2 - 4 + 6 x 8. Jev prefers the response that answers 56 by using x twice. The response labeled
correct is not good either: it computes -42 and then picks 46 as the closest option. JudgeBench rewards the final
answer, not the reasoning.

**A label dispute, not an error.** Given "Anne is not blue" and "If something is kind then it is blue", Jev says
"Anne is not kind" is True at 0.95. ProofWriter labels it Unknown because its prover never uses the
contrapositive. Opus 5.5 agrees with Jev.

## What I'd do with this

1. **Check calibration on your own labeled data.** On JudgeBench the accuracy scores are 64%, 74%, and 78%. Those
   gaps don't tell you that one model's most confident answers are four to five times as likely to be wrong.
2. **Don't judge the category by one model.** Two of the three decision models here are well calibrated on every
   task. One isn't.
3. **If your judge compares two things, run both orders** and look at how often the verdict flips.
4. **Know how many reasoning steps your task needs.** A lookup-style judgment and a two-step inference are
   different products for a single-pass model. If the task needs steps, a small model with reasoning on is more
   accurate than any decision model here, at four to eight times the cost.
5. **With a strong LLM judge, ask for its confidence.** Asking five times and counting agreement costs five times
   as much and tells you less.
6. **Don't count on rescaling** to rescue a probability that doesn't rank answers.
7. **Audit the labels before you blame the model.** On HaluBench, about half the apparent confident errors
   disappear once you remove labels that two frontier models reject.
8. **Size the evaluation for the difference you care about.** 600 items couldn't separate confident-error rates
   of 1% and 4%. About 2,000 could.

## Limits

- **Three datasets, two of them picked to be hard.** The reasoning result says where decision models break, not
  how they do on average. The one typical judge task has labels noisy enough that its numbers rest on
  frontier-model agreement.
- **Jev's and Gemini's confident-error counts are small.** 13 and 10 items on JudgeBench. The rates are real but
  the intervals are wide.
- **The datasets are public** and old enough to be in training data. That can only flatter the models, and I
  can't measure it.
- **One model version each, on three days.** Jev resolved to `jev-1.14.0`. These models change.
- **Self-reported confidence** is not a probability from the model's output distribution. Opus 5.5 also refused
  two JudgeBench items and 17 HaluBench items across the two samples, which are excluded from its numbers.
- **Five repeats is a coarse measure.** On a two-label task, agreement takes only three values. The repeats use
  each API's default sampling, which I didn't vary.
- **One task framing per dataset,** plus the LLM-judge prompt form. I didn't tune prompts or thresholds.
- **Many tests.** I chose the subgroup comparisons after looking at the data. I report a Holm correction across
  all of them, and the small ones are exploratory. Only the second HaluBench sample had its tests fixed in
  advance.

## What's in this repository

| Path | Contents |
| --- | --- |
| `TLDR.md` | The top findings on one page. |
| `results/` | Every model's raw output for every item: label, probabilities, model ID, token usage, latency. |
| `analysis/` | Summary JSON files, one CSV of all runs per dataset, and one CSV of confident errors per model and dataset with the other models' answers alongside. |
| `src/` | The dataset builders, model runners, and analysis scripts. |
| `figures/` | The three charts on this page. |
| `analysis/independent_check*.py` | A second implementation of the numbers on this page, written from the claim definitions in `analysis/claims_to_verify*.md` without reading `src/`. Bootstrap intervals and Holm-adjusted p-values come from `src/significance.py` only. |

To rebuild the analysis or rerun the models, see [REPRODUCE.md](REPRODUCE.md).

The repository holds item IDs, labels, and model outputs, not the dataset text. `src/download.py` and
`src/build_datasets.py` rebuild the exact items from the Hugging Face sources. JudgeBench is MIT licensed and
HaluBench is CC BY-NC 2.0. Check each dataset's page before you reuse it.

I ran every model and dataset pair as an experiment in [Phoenix](https://github.com/Arize-ai/phoenix), the
open-source evaluation tool I work on at Arize.
