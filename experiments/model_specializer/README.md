# Can a very small language model choose the right robotic skill?

**Exploratory experiment, 2026-12-21.** Rumi Robotics / Nightbench. CPU only, simulated physics, no physical arm, no cloud inference. The tested system chooses among four fixed skills to push a red or blue block left or right. It is not an SO-101 arm, a vision-based policy, an autonomous research system, or a demonstration of Google’s implementation.

## Why a builder should care

A robot can successfully carry out the wrong instruction. If we ask it to move a blue block left but the software calls "red right," a perfect motor controller cannot rescue the mistake. A small model, a conventional text classifier, and ordinary rules can all serve as the instruction interpreter. Measure the requested outcome rather than whether the selected skill succeeded.

This study borrows a methodological idea from [Google Model Specializer](https://research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/): choose an approach on development data, include inexpensive baselines, keep a separate test, and compare the proposed improvement with its untuned version. We did not use Google's research preview or reproduce its language benchmark. Related robotics work already includes [SayCan](https://say-can.github.io/), [Berkeley Agentic Robotics Toolkit](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit), [Robo-COP](https://arxiv.org/abs/2610.09228), and [RoboGen](https://proceedings.mlr.press/v235/wang24cc.html). The local question is narrower than those projects: can a tiny CPU model interpret a tiny fixed skill vocabulary better than inexpensive alternatives, and can scoring distinguish request success from skill success?

## Result

A 134,515,008-parameter released SmolLM2-135M-Instruct model ran locally. We wrote 128 distinct instructions from disjoint template families: 48 training, 16 development, and 64 test (balanced across four goals). Test families are direct, paraphrase, contrast, and indirect. Tests use human-authored synthetic prompts, not an external benchmark or human study. This setup is small and highly structured.

All methods share the same deterministic feedback controller and the exact same MuJoCo scenes. Every distinct scene/skill pair was run once (4 choices × 64 ordinary scenes + 4 choices × 16 barriers = 320 actual physics trials). The methods' selections are looked up in these paired trials; we did not run 320 fresh trials per method. A kinematic pusher contacts a simulated cube; no articulated arm or image perception. The oracle labels the **requested** cube and side, requires target position within 45 mm, lane tolerance 35 mm, height tolerance 35 mm, and other cube displacement ≤25 mm. Controller uses exact cube coordinates. Correct-choice controller completed 64/64 ordinary and 13/16 barrier scenes. Wrong choices never completed the requested goal.

| Method | Ordinary successes / 64 | Attempted / 64 | Barrier successes / 16 |
|---|---:|---:|---:|
| Original LLM, plain option-letter prompt | 16 | 64 | 3 |
| Dev-selected prompt | 11 | 64 | 3 |
| Frozen base + fitted 2,308-parameter classification head | 22 | 64 | 3 |
| Partial weight fine-tune | 15 | 64 | 6 |
| Traditional character TF-IDF + logistic regression | 43 | 64 | 7 |
| Conservative literal keyword rule | 32 | 32 | 5 |
| Rule where applicable, fitted LLM head otherwise | 42 | 64 | 6 |
| Rule/head agreement only | 12 | 12 | 2 |

The conventional text classifier won by one over the hybrid, but **failed all 16 indirect instructions**. No tasks beyond the four fixed skills were examined. The literal rule avoided wrong selections by abstaining on half the ordinary prompts (all contrast and indirect cases). It still missed three barrier tasks on eight attempts. No method establishes safety or trustworthy general language understanding.

The plain four-choice prompt got 3/16 correct on development, and the chosen more explicit prompt got 4/16 (a third few-shot prompt tied; tie order favored simpler). Test scores fell from 16 to 11. Frozen-head regularization was selected on development (9/16 best), then scored 22/64 on test. Partial fine-tuning updated the last decoder block and final normalization (3,540,672 trainable parameters); its development scores were 4, 2, 7, 3, 2 out of 16 over epochs 0–4. Epoch 2 was retained; its 15/64 test score was worse than the plain model. No full-model or VLA fine-tuning. Character TF-IDF settings selected on development reached 14/16 there.

The partial-weight and TF-IDF comparison was added after seeing phase-one aggregate results; this is exploratory, not an untouched confirmatory comparison. A preliminary few-shot prompt shared a test template's wording; we corrected that candidate before viewing its test results and reran phase one with disjoint prompt examples. The chosen explicit prompt was unchanged. Exact prompt and instruction code is provided. The four-choice probabilities are constrained token logits, not free-form generation, and option order is seeded per instruction. Training and evaluation use the same four target labels but distinct request templates. No claimed statistical significance.

**Outcome versus command:** in ordinary scenes all 64 selected skills succeeded for every always-act method. For the best text classifier, 21 of 64 were the wrong requested outcome despite selected-skill success. The independent reference knows the intended goal from the synthetic labels. It is not an implementable verifier of arbitrary natural-language intent without a trustworthy goal specification. For barrier scenes an obstacle is staged in the requested path, not a guarantee of physical blockage (13/16 correct-choice trials still succeeded). All controls are artificial stress cases, not field rates.

## Decision and next steps

Keep this as an exploratory negative/mixed result. Do not build a new general-purpose training platform. Before scaling, test independent externally authored requests or a public benchmark with compatible fixed skills, test a stronger local instruction model and a compositional parser, include explicit ambiguity and goal clarification, measure end-to-end performance with a visual controller, and select candidates on development evidence only. Compare against existing agentic robotics packages. Our near-term priority remains data and observation verification: the same discipline applies to an AI-generated experiment.

## Reproduce

Run with Python 3.12, CPU PyTorch 2.8.0, transformers 4.48.3, numpy 2.3.5, scikit-learn 1.8.0 (language scripts); MuJoCo 3.3.0, numpy 1.26.4 (simulator). The two environments were separate. See sources.json for model revision, source links, and hashes. We did not include third-party model weights. Download pinned public files first.

```sh
# Install torch CPU following the official PyTorch CPU wheel instructions.
python -m pip install -r requirements-language.txt
python fetch_model.py ./model
python protocol.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python language.py --model ./model
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python adapt.py --model ./model
# In a separate Python environment:
python -m pip install -r requirements-simulation.txt
OMP_NUM_THREADS=1 python simulate.py
python -m unittest -v test_protocol.py
python recount.py
```

A fresh rerun may differ across numerical libraries or CPUs. The saved simulation evidence is gzip-compressed; `recount.py` reads it directly. The recount independently recomputes scores from saved positions, checks trial coverage, and reports selective-method abstentions and selected-skill false confirmations. The model logs record observed batch times, not controlled single-command latency; no performance-per-dollar or physical reliability claim. Fixed synthetic instruction labels are part of the test, not real user data.
