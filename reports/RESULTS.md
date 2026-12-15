# Benchmark results

Recorded 15 December 2026. See `recommendation.json` for all measurements and environment details.

## Corrected evaluation

All comparators use the same 2,880 supervised target events. Test households are disjoint from training and validation. One target is ranked against the full 30-item catalogue for each of 120 test households.

| Model | Recall@3 | NDCG@3 | Local batch median ms |
| --- | ---: | ---: | ---: |
| popularity | 0.075000 | 0.056349 | 0.001708 |
| transition | 0.833333 | 0.830258 | 0.001334 |
| gru | 0.841667 | 0.831349 | 0.157521 |

GRU minus transition Recall@3: 0.008333; paired 500-resample household bootstrap 95% interval [-0.016667, 0.037708].

The interval includes zero. This experiment does not establish a clear neural advantage. Inference timings are 30 repeat measurements after five warmups, for a local CPU batch of 120. They exclude ranking, HTTP, IO and network. They are not a production latency guarantee or monetary cost estimate.

## Effect of the review fix

Original transition Recall@3 was 0.841667; the corrected value is 0.833333. GRU scores were unchanged. The original transition baseline counted 3,960 training-household adjacent events while GRU/popularity used 2,880 targets. Aligning events makes the comparison easier to interpret.

The original saved experiment had complete labels. The separate incomplete-batch counterexample demonstrates a latent scorer defect; it is not evidence that missing labels caused the original scores.

## Checks and limits

29 fixed-implementation tests passed locally. Two explicit red-phase tests fail against the preserved original, reproducing the two findings. Hosted CI replays training and runs the passing suite.

Synthetic data, one seed, one trained model. The generator largely follows item-to-item transitions, which favours that baseline. No real shoppers, live experiment, production recommendation service or causal conclusion. The bootstrap captures household resampling conditional on this fitted model and generated dataset.
