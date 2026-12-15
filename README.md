# Ranking Evaluation Lab

A small, runnable PyTorch next-item recommendation benchmark, with a code-review case study showing how evaluation bugs can change what a result means.

## Start here

- [Benchmark results](reports/RESULTS.md): model comparisons, uncertainty and limitations.
- [Code review](review/CODE_REVIEW.md): two findings, exact reproduction, fixes and regression tests.
- [Executable benchmark](src/ranking_lab/benchmark.py) and [ranking metrics](src/ranking_lab/metrics.py).
- [Recorded results](reports/recommendation.json) and [before/after reproduction](review/reproduction.json).
- [Interview walkthrough](INTERVIEW_WALKTHROUGH.md).

## What it does

The task is to rank the next grocery item from a 30-item catalogue. A deterministic generator creates 600 fictional households with sequential choices. An embedding/GRU model competes against popularity and first-order transition baselines.

Households are separated into 360 training, 120 validation and 120 test examples. Training uses eight prefix/target events per training household. All three comparators use the same 2,880 target events. The checkpoint is selected only on validation NDCG@3. Test evaluation uses one next-item target per household and the complete catalogue, rather than sampled negatives.

| Model | Test Recall@3 | Test NDCG@3 |
| --- | ---: | ---: |
| Popularity | 0.0750 | 0.0563 |
| Transition | 0.8333 | 0.8303 |
| PyTorch GRU | 0.8417 | 0.8313 |

The GRU's recall advantage over transitions is **0.83 percentage points**. A paired household bootstrap gives a 95% interval of approximately **−1.67 to +3.77 percentage points**. This does not establish a clear improvement. The simple transition structure in the generator makes that baseline especially strong.

## Run it

Use Python 3.12 in a virtual environment:

```bash
python -m pip install -e '.[test]'
python -m ranking_lab.benchmark --out reports/replay
python review/reproduce.py
python -m pytest -q
```

The recorded local environment and dependency versions are in the results JSON. The benchmark saves a model checkpoint locally; the checkpoint is not committed to this repository. GitHub Actions reruns training and regression tests and uploads its fresh results.

To reproduce the review's **red phase**, run:

```bash
python -m pytest review/test_original_regressions.py -q
```

That command intentionally fails twice against the archived original code. Those tests are not part of the passing `tests/` suite. Do not treat their expected failure as an installation problem.

## Scope

This is a portfolio experiment using synthetic grocery choices, not a production recommender, real customer data or clinical work. It is not a Beamery project and is not affiliated with Beamery. Results come from one seeded generated dataset and one fitted model; the bootstrap does not capture training-seed or real-population uncertainty. CPU timings measure local batched scoring only, not an end-to-end service or a financial cost model.

The review examines an earlier version of this portfolio benchmark. It is a self-contained review case study, not evidence of reviewing another developer's pull request or receiving an independent approval. The original implementation and its recorded results are retained unchanged for comparison.
