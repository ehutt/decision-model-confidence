# When are decision models confidently wrong?

A decision model answers a typed question in one call. It returns a label and a probability for each label, with
no reasoning step. The probability is the selling point: if it's honest, you accept the confident answers and send
the rest to a bigger model or a person.

I tested whether you can trust it. I ran two decision models, Jev (TypeSafe) and Luna (OpenAI's Decisions API), on
2,380 questions across three tasks, and looked at the answers each model was most sure about. Opus 5.5 and Sol 6.1
answered the same questions as a reference.

**The short answer:** on an ordinary judge task, both models are rarely confidently wrong. On tasks that need more
than one reasoning step, they split. Luna is wrong on 17% to 20% of the answers in its own top confidence
quartile. Jev is wrong on 0% and 3.9%.

## Findings

1. **On a faithfulness check, both hold up.** Jev and Luna score 78% and 77%. After setting aside labels that both
   frontier models reject, Jev is wrong on 3% of its answers at 0.95 or higher and Luna on 7%.
2. **On reasoning tasks, Luna's confidence stops tracking correctness.** On logic questions that need two or more
   steps, 17 of Luna's 43 answers at 0.95 or higher are wrong. For Jev it's 1 of 172.
3. **The two models fail in opposite directions.** Luna says Unknown when a proof exists. Jev asserts an answer
   when none can be derived.
4. **Luna follows answer order.** It picks the first of two responses 74% of the time, and swapping them flips its
   verdict on half the pairs.
5. **Jev's errors overlap with the frontier models' errors. Luna's mostly don't.**
6. **Confident errors cluster on a few question types.** For Luna, provable statements that need two or more
   steps. For both models on the faithfulness check, arithmetic over a passage.
7. **Some benchmark labels are wrong,** and that matters most on the faithfulness task.
8. **Rescaling Luna's probabilities makes them honest but rarely confident.**

## What I ran

| Dataset | Items | Task | Labels |
| --- | --- | --- | --- |
| [ProofWriter](https://huggingface.co/datasets/tasksource/proofwriter), open-world, depth-5 theories | 540: 30 per proof depth (0 to 5) and label | Given facts and rules, is a statement True, False, or Unknown? | A theorem prover generated every label. Proof depth says how many chained steps an item needs. |
| [JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench) | 620 response pairs, each shown in both A/B orders (1,240 items) | Two answers to a hard question, one correct. Pick the correct one. | Correctness comes from the source benchmark's answer key or unit tests. |
| [HaluBench](https://huggingface.co/datasets/PatronusAI/HaluBench), sample | 600: 50 per source dataset and label | Is this answer faithful to the document? PASS or FAIL. | Noisy. See [the label audit](#some-benchmark-labels-are-wrong). |

| Model | Kind | Setup |
| --- | --- | --- |
| `gpt-6-luna` (OpenAI Decisions API) | Decision model | One choice question, with task instructions and a description of each label. |
| `jev-latest` (TypeSafe), resolved to `jev-1.14.0` | Decision model | The same question. |
| `claude-opus-5-5` | Reasoning LLM | The same text as a prompt, `high` effort, structured output with a self-reported confidence. |
| `gpt-6.1-sol` | Reasoning LLM | Same as Opus 5.5. |

All runs are from November 26, 2026.

**Confidence** is the probability the decision model gives the label it chose. An answer is **high confidence**
when it sits in the top quartile of that model's own confidences on that dataset. I also report the absolute
cutoffs 0.95 and 0.99. I fixed these definitions before looking at errors.

Opus 5.5 and Sol 6.1 report their confidence in words. Treat it as a reference, not a probability.

## Results

| Dataset | Model | Accuracy | Wrong in top quartile | Wrong at 0.95 or higher | Wrong at 0.99 or higher |
| --- | --- | --- | --- | --- | --- |
| ProofWriter | Jev | 90.6% | 0 of 163 | 1 of 313 | 0 of 216 |
| ProofWriter | Luna | 65.7% | 27 of 137 (19.7%) | 17 of 100 | 1 of 33 |
| JudgeBench | Jev | 77.9% | 13 of 335 (3.9%) | 6 of 202 | 0 of 55 |
| JudgeBench | Luna | 63.5% | 53 of 317 (16.7%) | 53 of 317 | 15 of 156 |
| HaluBench, all labels | Jev | 78.3% | 2 of 199 | 21 of 328 | 8 of 256 |
| HaluBench, all labels | Luna | 77.2% | 15 of 233 | 49 of 390 | 25 of 298 |

For reference, Opus 5.5 scores 99.3%, 96.1%, and 90.1% on the three datasets. Sol 6.1 scores 100%, 94.9%, and
86.3%.

![Three line charts of accuracy by reported confidence for Jev and Luna. On the faithfulness check, answers at 95% confidence are right 95% of the time for Jev and 85% for Luna. On picking the correct answer, 96% and 76%. On multi-step logic, 99% and 76%.](figures/calibration.png)

On ProofWriter and JudgeBench, Jev's expected calibration error is 0.02 and Luna's is 0.17. Between 0.6 and 0.98,
Luna's answers are 13 to 26 points less accurate than the probability claims.

## On a faithfulness check, both hold up

HaluBench is the closest of the three to a judge you'd run in production. The two decision models are about
equally accurate, and the raw numbers make both look overconfident. Most of that is label noise: both frontier
models reject the label on 48 of the 600 items.

The table shows each model on three nested sets of items. The first row is a ceiling on confident errors, because
it counts every bad label against the model. The last row is a floor, because it drops the harder items too.

| Items | Jev accuracy | Jev wrong at 0.95 or higher | Luna accuracy | Luna wrong at 0.95 or higher |
| --- | --- | --- | --- | --- |
| All 600 | 78.3% | 21 of 328 (6.4%) | 77.2% | 49 of 390 (12.6%) |
| 552 that the frontier models don't both reject | 83.2% | 10 of 316 (3.2%) | 81.7% | 24 of 362 (6.6%) |
| 504 where both frontier models agree with the label | 87.3% | 5 of 306 (1.6%) | 84.9% | 12 of 342 (3.5%) |

Luna is confidently wrong about twice as often as Jev here, but both rates are in single digits. Both models' top
quartile on this task is a confidence of 1.00. On the middle set of items, Luna is wrong on 2 of its 219 answers
there, and Jev on 0 of 197.

## On reasoning tasks, Luna's confidence stops tracking correctness

![Bar chart of wrong answers at 95% confidence or higher on logic questions. With 0 or 1 reasoning steps: Jev 0 of 141, Luna 0 of 57. With 2 to 5 steps: Jev 1 of 172, Luna 17 of 43.](figures/reasoning-steps.png)

ProofWriter comes with the number of steps each proof needs, so it shows where the line is.

| Proof depth | Model | Accuracy | Wrong at 0.95 or higher | AUROC of confidence |
| --- | --- | --- | --- | --- |
| 0 or 1 step | Jev | 93.9% | 0 of 141 | 0.96 |
| 0 or 1 step | Luna | 88.9% | 0 of 57 | 0.81 |
| 2 to 5 steps | Jev | 88.9% | 1 of 172 | 0.87 |
| 2 to 5 steps | Luna | 54.2% | 17 of 43 | 0.50 |

AUROC measures whether a model's confidence separates its right answers from its wrong ones. 0.5 is chance. On
questions that need two or more steps, Luna's confidence carries no information about whether it is right.

Luna's accuracy falls from 96% at depth 0 to 44% at depth 5, while its mean confidence only moves from 0.89 to
0.74. Opus 5.5 and Sol 6.1 score 99.3% and 100%, so the task is well defined.

## The two models fail in opposite directions

**Luna under-claims.** 157 of its 185 ProofWriter errors answer Unknown when the statement can be proved or
disproved. All 27 of its top-quartile errors have this form: the proof takes two to five steps, and Luna answers
Unknown with 0.92 to 0.99 probability. In one pass it can't tell "I didn't find a proof" from "there is no proof".
Both frontier models answer all 27 correctly.

**Jev over-claims.** 45 of its 51 ProofWriter errors assert True or False when the label is Unknown. It does this
with low confidence most of the time. At 0.90 or higher it is wrong on 4 of 365 answers. Three are real mistakes
that repeat in every run, and one is a label dispute (see [the label audit](#some-benchmark-labels-are-wrong)).

On JudgeBench, 12 of Jev's 13 top-quartile errors are MMLU-Pro multiple-choice knowledge questions, where it
prefers the response that argues for a plausible wrong option. They sit between 0.90 and 0.98. That is 3.9% of its
top quartile (95% CI 2.3 to 6.5), about what an honest probability in that range implies.

## Luna follows answer order

Each JudgeBench pair appears twice, with the two responses swapped. A judge that reads the content gives the same
verdict both times.

| Model | Picks the first response | Pairs whose verdict flips with order | Pairs wrong in both orders |
| --- | --- | --- | --- |
| Luna | 74% | 304 of 620 | 74 |
| Jev | 46% | 88 of 620 | 93 |
| Opus 5.5 | 50% | 16 of 619 | 16 |
| Sol 6.1 | 50% | 15 of 620 | 24 |

41 of Luna's 53 confident errors are picks of the first response.

The strictest test is a pair the model gets wrong in both orders with top-quartile confidence both times. Luna has
10 such pairs, including one at 1.00 both ways. Jev has 3. All 13 labels match the source benchmark's answer key.

I ran two more variants to find the cause:

- **Rename A and B to X and Y.** Nothing changes. Luna still picks the first response 75% of the time.
- **List option B before option A in the question.** Luna's first-response share drops to 50%, the flipping pairs
  halve (304 to 159), and accuracy rises from 63.5% to 67.0%.

So Luna leans toward the first response and toward the first option listed. The two cancel when they point in
opposite directions. Even then, it is wrong on 45 of its 311 top-quartile answers. Jev is unaffected by either
change: 46% to 47% first-response share, and 12 to 15 top-quartile errors.

## Jev's errors overlap with the frontier models' errors

If a decision model fails on the same items as a frontier model, those items are hard. If it fails on different
items, the failure belongs to the decision model.

On JudgeBench, when Jev is wrong, Opus 5.5 or Sol 6.1 is also wrong 17% of the time. When Jev is right, that
figure is 4%. For Luna the two figures are 9% and 5%.

| Pair of error sets, JudgeBench | Correlation (phi) |
| --- | --- |
| Opus 5.5 and Sol 6.1 | 0.49 |
| Jev and either frontier model | 0.22 |
| Jev and Luna | 0.21 |
| Luna and either frontier model | 0.08 |

Luna's errors are close to unrelated to question difficulty as the frontier models see it, which fits the order
result: half its verdicts depend on which response came first.

On ProofWriter, the two decision models' errors are unrelated (phi -0.05), as you'd expect from opposite failure
directions. On HaluBench they are strongly related (phi 0.63), as you'd expect when both are tripping over the
same bad labels.

## Which questions draw confident errors

This section counts answers at 0.95 or higher and groups them by the properties each dataset records.

### Logic: provable statements for Luna, negated statements for Jev

| Label, at 2 to 5 steps | Luna wrong at 0.95 or higher | Jev wrong at 0.95 or higher |
| --- | --- | --- |
| True | 16 of 19 | 0 of 73 |
| False | 1 of 2 | 0 of 65 |
| Unknown | 0 of 22 | 1 of 34 |

Luna's 17 confident errors are one case. The statement can be proved (16) or disproved (1), the proof needs two or
more steps, and Luna answers Unknown. Luna is never confidently wrong when the label is Unknown: 0 of 34 across
all depths. So a confident Unknown from Luna on a multi-step question is the answer to distrust.

Jev's over-claiming has a narrower trigger than the Unknown label. It is negated statements that can't be derived.

| Statements labeled Unknown | Jev accuracy | Luna accuracy |
| --- | --- | --- |
| 94 positive, such as "Anne is red" | 93.6% | 88.3% |
| 86 negated, such as "Anne is not red" | 54.7% | 82.6% |

On the 86 negated statements, Jev answers True 32 times. Nothing derives "Anne is red", so it accepts "Anne is not
red". That is a closed-world reading, and the instructions rule it out: "a statement that cannot be derived is not
thereby false". Luna answers True on 2 of the 86.

These are real errors, not label disputes. Jev is wrong on 45 items labeled Unknown, and Opus 5.5 answers Unknown
on 43 of them and Sol 6.1 on all 45. Jev makes them at low confidence. Only one reaches 0.95, and it is the
contrapositive case in [the label audit](#some-benchmark-labels-are-wrong).

### Picking the correct answer: position for Luna, knowledge questions for Jev

| Subject | Luna wrong at 0.95 or higher | Jev wrong at 0.95 or higher |
| --- | --- | --- |
| LiveBench math | 14 of 71 (20%) | 0 of 36 |
| MMLU-Pro knowledge questions | 28 of 145 (19%) | 6 of 133 (5%) |
| LiveBench reasoning | 7 of 45 (16%) | 0 of 19 |
| LiveCodeBench | 4 of 56 (7%) | 0 of 14 |

Luna's confident errors are spread across subjects, with code the lowest. Position matters more than subject. When
the correct response is shown second, 41 of Luna's 126 confident answers are wrong (33%). When it is shown first,
12 of 191 are (6%).

All 6 of Jev's are MMLU-Pro knowledge questions, 3 of them history. It has none in 69 confident answers on math,
reasoning, and code.

### Faithfulness: arithmetic over a passage

On the 504 items where both frontier models agree with the label:

| Source dataset | Luna wrong at 0.95 or higher | Jev wrong at 0.95 or higher |
| --- | --- | --- |
| DROP | 7 of 42 | 5 of 37 |
| FinanceBench | 3 of 37 | 0 of 22 |
| RAGTruth | 1 of 52 | 0 of 53 |
| CovidQA | 1 of 89 | 0 of 85 |
| PubMedQA | 0 of 56 | 0 of 50 |
| HaluEval | 0 of 66 | 0 of 59 |

DROP questions ask for counting, sorting, or arithmetic over a passage. All 5 of Jev's confident errors and 7 of
Luna's 12 are DROP items.

On all 600 items, RAGTruth and PubMedQA look just as bad: together they hold 27 of Luna's 49 confident errors and
10 of Jev's 21. On the 504 items, Luna keeps 1 of those and Jev none. I read them as label disagreements, not
model errors.

### What the patterns share

Most of these errors sit where the answer has to be derived or computed instead of read off the text: chained
rules for Luna, and arithmetic over a passage for both models. Jev's errors on knowledge questions don't fit that
description.

The Jev counts here are 1, 6, and 5 items. Treat them as hints.

## Some benchmark labels are wrong

A confident "error" can be a correct answer with a wrong label. I checked the labels four ways.

- **Answer keys.** For the 308 MMLU-Pro pairs in JudgeBench, I compared each response's final letter with the
  MMLU-Pro key. 298 labels match exactly. An automatic check against source keys confirms the label for 43 of
  Luna's 53 confident errors and 12 of Jev's 13.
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
looks like overconfidence in both models.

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
higher. For Jev the same procedure gives 79.0% and 1 of 90.

## The errors are not prompt or sampling artifacts

- **Prompt form.** I reran both models with the prompt shaped the way Phoenix's LLM-judge evaluators send it: the
  whole prompt as input, a generic question, and labels without descriptions. All 13 of Jev's JudgeBench confident
  errors and 52 of Luna's 53 are still wrong. On ProofWriter, Luna gets worse: 38 of its 176 answers at 0.99 or
  higher are wrong.
- **Luna is deterministic.** It returned identical labels and probabilities on a repeat of all 1,780 ProofWriter
  and JudgeBench items. Its probabilities come rounded to two decimals.
- **Jev is not.** Between identical runs it changed its label on 3% of items and moved its probability by 0.02 on
  average (0.22 at most). All 13 confident errors kept the same wrong label.

## Examples

**Luna, ProofWriter, Unknown at 0.98.** The facts include "Charlie is round", "If something is round then it is
quiet", and "If something is quiet then it is big". The statement is "Charlie is big". It follows in two steps.
Luna answers Unknown at 0.98. Jev answers True at 1.00.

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

1. **Check calibration on your own labeled data.** On JudgeBench the accuracy scores are 64% and 78%. That gap
   doesn't tell you that one model's most confident answers are four times as likely to be wrong.
2. **If your judge compares two things, run both orders** and look at how often the verdict flips.
3. **Don't count on rescaling** to rescue a probability that doesn't rank answers.
4. **Know how many reasoning steps your task needs.** A lookup-style judgment and a two-step inference are
   different products for a single-pass model.
5. **Audit the labels before you blame the model.** On HaluBench, about half the apparent confident errors
   disappear once you remove labels that two frontier models reject.

## Limits

- **Three datasets, two of them picked to be hard.** The reasoning result says where decision models break, not
  how they do on average. The one typical judge task has labels noisy enough that its numbers rest on
  frontier-model agreement.
- **Jev's confident-error count is small.** 13 items on JudgeBench, or 10 after label disputes. The rate is real
  but the interval is wide.
- **The datasets are public** and old enough to be in training data. That can only flatter the models, and I
  can't measure it.
- **One model version each, on one day.** Jev resolved to `jev-1.14.0`. These models change.
- **No Gemini.** I didn't have access to Gemini's decision model. The runner for it is in `src/models.py`,
  untested.
- **Self-reported confidence** for Opus 5.5 and Sol 6.1 is not a probability from the model's output
  distribution. Opus 5.5 also refused one JudgeBench pair and four HaluBench items, which are excluded from its
  numbers.
- **One task framing per dataset,** plus the LLM-judge prompt form. I didn't tune prompts or thresholds.

## What's in this repository

| Path | Contents |
| --- | --- |
| `results/` | Every model's raw output for every item: label, probabilities, model ID, token usage, latency. |
| `analysis/` | Summary JSON files, one CSV of all runs per dataset, and one CSV of confident errors per model and dataset with the other models' answers alongside. |
| `src/` | The dataset builders, model runners, and analysis scripts. |
| `figures/` | The two charts on this page. |
| `analysis/independent_check.py`, `analysis/independent_check_followup.py`, `analysis/independent_check_patterns.py` | A second implementation of the numbers on this page, written from the claim definitions without reading `src/`. |

To rebuild the analysis or rerun the models, see [REPRODUCE.md](REPRODUCE.md).

The repository holds item IDs, labels, and model outputs, not the dataset text. `src/download.py` and
`src/build_datasets.py` rebuild the exact items from the Hugging Face sources. JudgeBench is MIT licensed and
HaluBench is CC BY-NC 2.0. Check each dataset's page before you reuse it.

I ran every model and dataset pair as an experiment in [Phoenix](https://github.com/Arize-ai/phoenix), the
open-source evaluation tool I work on at Arize.
