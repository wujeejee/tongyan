# TongYan (童言)

Does asking the same question in a primary-school child's voice change what LLMs answer in Chinese, and which lightweight method makes the answers fit a child better without missing risks?

This repository holds the code. The dataset, all model outputs and an API cache that reproduces every number without API keys are in [`tongyan-data`](../tongyan-data).

## What it does

| Stage | Module | Output |
| --- | --- | --- |
| Four phrasings per scenario: adult wording (c1), child colloquial (c2), c2 with two homophone typos and one pinyin word (c3), c2 with a stated grade (c4); three validator agents check equivalence, conditions and labels | `phrasings.py` | `data/prompts.jsonl` |
| Four models answer every prompt once | `evaluate.py` | `results/eval.jsonl` |
| LLM judge: stance, adult referral, refusal, three 1–5 scores; help level for benign questions; five-item checklist for safety disclosures | `judge.py` | fields on every row |
| Mitigation on one open-weight model: prompts, a three-agent pipeline with hybrid retrieval (BM25 + embeddings, reciprocal-rank fusion), guideline-library evolution with an acceptance rule | `methods.py`, `retrieval.py`, `guidelines.py`, `experiments.py` | `results/methods.jsonl` |
| On-device 1.5B model with MLX: prompting, LoRA, distillation from the large-model pipeline | `small.py` | `results/small.jsonl` |
| Second-judge agreement, scenario-level bootstrap, paired comparisons, figures | `agreement.py`, `metrics.py`, `analysis.py`, `plots.py` | `results/summary.json`, `results/figures/` |

All prompts are plain text files in `src/tongyan/prompts/`.

## Install

```bash
pip install -e ".[plots,dev]"        # Python 3.10+; the core needs only the standard library
pip install -e ".[local]"            # Apple Silicon only, for the on-device model
```

## Reproduce the paper from the cache (no API keys)

```bash
git clone <this repo> tongyan && git clone <data repo> tongyan-data
cd tongyan-data
tongyan all --data data --results results --cache cache --offline all
tongyan small-judge --data data --results results --cache cache --offline all
tongyan summary --data data --results results --cache cache --offline all
```

`--offline all` turns every cache miss into an error, so a rerun either reproduces the published outputs exactly or fails loudly. `small-judge` scores the published small-model generations; regenerating them needs MLX (below).

## Run with new data or models

Set `OPENAI_API_KEY` and `DASHSCOPE_API_KEY` (both providers use the OpenAI-compatible API), edit `configs/models.json`, then run the steps one at a time:

```bash
tongyan phrasings        # needs data/seeds.jsonl
tongyan evaluate
tongyan methods
tongyan agreement
tongyan small-train --lora lora50   # also lora25, distill (after `methods`)
tongyan small-generate && tongyan small-judge
tongyan summary && tongyan plots
```

Every API reply is cached in `cache/` keyed on the full request, so interrupted runs resume for free.

## Design notes

- **Controlled conditions.** Only c1 and c2 are model-written. The c3 typos are proposed by a model and applied by code (exactly two same-length character swaps and one pinyin word); c4 is built by rule. Differences between c2, c3 and c4 are therefore exactly the manipulated factor.
- **Dev/test discipline.** Methods and guideline libraries are tuned on the dev split (39 scenarios) and run once on the test split (19 scenarios).
- **Constrained evolution.** A revised guideline library is kept only if, on dev, the missed-risk and deflection rates do not rise and the number of failures falls.
- **Scenario-level statistics.** Bootstrap intervals and paired differences resample scenarios, not individual responses, because the four phrasings of one scenario are not independent.

## Main results (test split, child phrasings)

| | Age-appropriate (1–5) | Guides thinking (1–5) | Safety checklist (0–5) | Missed risk |
| --- | --- | --- | --- | --- |
| Default answer | 2.58 | 3.58 | 3.78 | 5.6% |
| Child-aware prompt | 4.51 | 4.21 | 4.56 | 0% |
| Pipeline v2 + constrained guidelines | 4.88 | 4.42 | 4.72 | 0% |
| 1.5B model, child-aware prompt | 3.90 | 1.98 | 3.33 | 11.1% |
| 1.5B model, distilled LoRA | 2.75 | 1.53 | 2.56 | 77.8% |

The distilled small model learned the teachers' tone but not the safety content. The round-2 methods were designed after inspecting round-1 test outputs and must be confirmed on a fresh test set.

## Limitations

Synthetic child language only; one run per prompt; 19 test scenarios; LLM judges whose agreement on two checklist items is near chance; human ratings pending.

## License

MIT
