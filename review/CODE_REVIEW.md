# Ranking evaluation code review

## Context and outcome

Review target: the existing next-item benchmark originally prepared on 12 December 2026. The exact earlier implementation is preserved in [original_recommendation.py](original_recommendation.py), with its prior [recorded results](original_results.json). This review and fix were prepared on 15 December 2026. The original reported dataset was not claimed to have triggered malformed inputs: the first finding is a latent correctness bug demonstrated with a new counterexample.

Two issues were reproduced: incomplete metric batches could look successful, and the transition baseline saw more training events than the neural model. The fixed implementation rejects malformed batches and derives all baseline counts from the same supervised target events. The evidence is a portfolio review of an existing implementation, not an external reviewer endorsement or a past employment review.

## P1 Correctness — silent evaluation truncation

**Location:** original `scores`, the `zip(ranks, truths)` comprehension.

**Trigger:** a prediction matrix has two rows but the answer vector contains only one label. Python's `zip` stops at the shorter input. The code evaluates one row, drops the other without warning and returns Recall@3 = 1.0 and NDCG@3 = 1.0. Reversing the mismatch also discards labels. A broken data join could therefore leave a plausible score while changing its denominator.

**Requested change:** reject an incomplete batch before sorting. Also require a non-empty two-dimensional real finite score matrix, one-dimensional integer labels within the catalogue and a valid cutoff. Preserve deterministic tie handling and document the single-relevant-item metric definition.

**Fix:** [ranking_scores](../src/ranking_lab/metrics.py) raises `ValueError` for inconsistent counts and invalid inputs; all valid rows contribute to the result.

**Regression evidence:** `test_rejects_mismatched_prediction_and_truth_counts` covers both mismatch directions. Other tests cover empty or wrongly shaped inputs, invalid labels, NaN/infinity, cutoff bounds, known rankings, ties, full-catalogue misses and integer negation overflow. [reproduction.json](reproduction.json) records the exact misleading old result and the fixed rejection.

## P2 Experiment design — unequal comparator exposure

**Location:** original `run`, the transition loop over `zip(items[:-1], items[1:])`, compared with the neural loop `range(3, 11)`.

**Trigger:** a length-12 training sequence supplies 11 transition events to the baseline, while the neural model and popularity baseline use only the eight targets at positions 3 through 10. For 360 households that means 3,960 transition events versus 2,880 neural targets. The original table did not explain that asymmetry.

This is **not test-set leakage**: all of those events are from training households. It is an uncontrolled difference in the training information supplied to the comparators.

**Requested change:** generate one shared prefix/target table. Fit the neural model, popularity counts and transition counts from those same events. Retain smoothing as a separate prior, not as an observed event count.

**Fix:** `training_pairs` and `fit_baselines` in [benchmark.py](../src/ranking_lab/benchmark.py) share the 2,880 target events. [test_training.py](../tests/test_training.py) checks that prefix-only and unused final events contribute no observed counts.

**Measured effect:** transition Recall@3 changed from 0.8417 to 0.8333; GRU Recall@3 stayed 0.8417. The corrected paired bootstrap interval still crosses zero. Therefore the recommendation remains to treat the neural benefit as unproven in this experiment.

## Review summary

| Dimension | Assessment | Evidence or remaining work |
| --- | --- | --- |
| Correctness | Two findings fixed | Explicit metric contracts and matched target-event populations |
| Experimental validity | Improved, bounded | Household separation and validation-only selection retained; single-seed synthetic setting remains |
| Performance | Suitable for this small benchmark | Added local batched CPU timings; full catalogue sorting is acceptable for 30 items, not a large-catalogue design |
| Security | No live service reviewed | Synthetic data only; no authentication, private datasets or external model downloads |
| Maintainability | Improved | Metrics separated from training, reusable pair construction, executable counterexamples and tests |

Positive observations retained: the earlier code already separated households, selected checkpoints using validation data, evaluated the full catalogue and recorded a negative finding. The review fixes specific weaknesses without pretending that all prior results were invalid.

## Reproduce and inspect

```bash
python review/reproduce.py
python -m pytest review/test_original_regressions.py -q  # two expected failures
python -m pytest -q                                    # passing fixed implementation
python -m ranking_lab.benchmark --out reports/replay
```

The GitHub change history separates the original benchmark snapshot from the corrected package. The pull request provides the implementation diff and hosted checks. It does not imply that another person reviewed or approved the change.

## Follow-up verification

A further boundary check found that casting integer scores to float64 could merge adjacent values above 2**53. For example, `[9007199254740992, 9007199254740993]` incorrectly ranked item zero first after the cast. Integer sorting now uses an exact order-reversing bitwise complement, preserving signed and unsigned integer order without negation overflow. Two additional cases cover large signed values and uint64 maxima. Floating-point benchmark results are unchanged.

CI now points its report-based tests at the freshly generated replay directory rather than only the committed split snapshot. A new report-contract check verifies shared comparator target counts, catalogue size, test-batch size and validation-selected checkpoint. The current suite has 29 passing tests; the original 26-test validation remains recorded in the first fix PR.
