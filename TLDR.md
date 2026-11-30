# TL;DR: when are decision models confidently wrong?

A decision model returns a label and a probability in one call, with no reasoning step. I tested whether you can
trust that probability on three decision models: Jev (TypeSafe), Luna (OpenAI's Decisions API), and Gemini
Decision 1 (Google). The full write-up is [README.md](README.md).

**The answer:** Jev and Gemini are rarely confidently wrong on any task. Luna is, on tasks that need more than one
reasoning step. The cause is answering in one pass, not the Decisions API.

## The numbers

Wrong answers among those the model gave at 95% confidence or higher. Accuracy is in parentheses.

| Task | Jev | Gemini | Luna |
| --- | --- | --- | --- |
| Multi-step logic (ProofWriter, 540 items) | 1 of 313 (90.6%) | 1 of 103 (69.6%) | 17 of 100 (65.7%) |
| Pick the correct answer (JudgeBench, 1,240 items) | 6 of 202 (77.9%) | 0 of 88 (74.4%) | 53 of 317 (63.5%) |
| Faithfulness check (HaluBench, second sample, trusted labels) | 7 of 986 (88.0%) | 17 of 846 (89.5%) | 54 of 1,136 (84.2%) |

## Top findings

1. **Two of the three are well calibrated.** Calibration error on the reasoning tasks is 0.02 for Jev, 0.03 for
   Gemini, and 0.17 for Luna. When Luna says 95%, it is right 76% of the time.
2. **Gemini shows that one pass doesn't force overconfidence.** On logic questions that need two or more steps it
   is nearly as inaccurate as Luna (60% against 54%), but it stops being confident. It gives 13 answers at 95% or
   higher there, and Luna gives 43, of which 17 are wrong.
3. **Luna's errors belong to the model, not to the API.** The same model as a text model with reasoning off
   scores 67% on logic, against 66% through the Decisions API, and makes the same mistake: it answers Unknown to
   statements that can be proved. With reasoning on it scores 98%, 91%, and 84% on the three tasks.
4. **On an ordinary judge task all three hold up, in a clear order.** On 1,663 trusted labels, Jev is wrong on
   0.7% of its confident answers, Gemini on 2.0%, and Luna on 4.8%. Gemini is the most accurate. The first 600
   items couldn't separate the models. A second sample of 1,980, with tests fixed in advance, did.
5. **Luna follows answer order.** It picks the first of two responses 74% of the time, and swapping them flips
   its verdict on 304 of 620 pairs. Gemini picks the first 60% of the time and Jev 46%. Luna's lean appears only
   through the Decisions API, not as a text model.
6. **With a frontier LLM judge, ask for its confidence instead of asking five times.** Opus 5.5 and Sol 6.1 give
   the same answer five times on 95% to 100% of items, including most of their errors. Opus 5.5 is wrong on 0 of
   378, 0 of 581, and 5 of 301 answers it rates at 95% or higher.
7. **Each model has a signature mistake.** Luna answers Unknown on multi-step proofs. Jev accepts "X is not Y"
   when nothing proves "X is Y". On the faithfulness check, Jev and Luna slip on arithmetic over a passage (DROP),
   and Gemini and Luna on figures computed from financial filings (FinanceBench).

## Cost and speed

For one JudgeBench judgment, at list prices on November 28, 2026.

| Model | Cost per 1,000 judgments | Seconds per call |
| --- | --- | --- |
| Jev | $0.07 | 0.10 |
| Luna, Decisions API | $0.13 | 0.19 |
| Gemini Decision 1 | $0.14 | 0.33 |
| Luna as a text model, high reasoning | $0.53 | 6.01 |
| Sol 6.1 | $4.94 | 5.65 |
| Opus 5.5 | $13.87 | 3.51 |

## What I'd do with this

- Check calibration on your own labeled data. Accuracy doesn't tell you how often the confident answers are wrong.
- Don't judge decision models by one of them.
- If your judge compares two things, run both orders.
- If the task needs reasoning steps, pay for a model that reasons. Rescaling probabilities afterward doesn't help.
- Size the evaluation for the difference you care about. Telling a 1% error rate from a 4% one took about 2,000
  items.

## How solid this is

- **Significant:** Luna against Jev and Luna against Gemini on confident errors, on all three tasks. The order on
  the faithfulness task, where Jev against Gemini is the weakest result (p = 0.022).
- **Not significant:** Jev against Gemini on the two reasoning tasks, and the small subgroup patterns for Jev
  and Gemini in the first samples.
- **Rechecked:** a second set of scripts, written without reading the analysis code, reproduces the numbers in
  the write-up.
- **Limits:** three datasets, two of them picked to be hard. One prompt design for each. One version of each
  model, run over three days in November 2026. The faithfulness benchmark has noisy labels, so its numbers rest
  on the labels that Opus 5.5 and Sol 6.1 both accept.
