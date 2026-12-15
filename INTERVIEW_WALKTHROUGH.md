# Interview walkthrough

Use this as a study guide. Explain and rerun the work yourself before presenting it.

## Explain the ranking experiment

The system predicts one next grocery item from a 30-item catalogue, using fictional household sequences. The neural model has an embedding, a GRU and an output layer. Popularity ignores the prefix; the transition baseline uses the last observed item. Split households, not individual events, so related sequences from one household cannot cross into validation or test.

Checkpoint selection uses validation NDCG only. Every test household contributes one target. Recall@3 is the share whose target appears in the top three; with one relevant item this is also hit rate. NDCG@3 rewards putting that target nearer the top. Stable ties are broken by catalogue item index; that arbitrary convention is documented rather than concealed.

The GRU's corrected test recall is 0.8417, compared with 0.8333 for transitions. The interval for the paired difference crosses zero, so the extra complexity has not shown a clear benefit. The synthetic generator mostly advances within a five-item theme, so it strongly favours a transition baseline. This is a controlled learning experiment, not a claim about real shopping preferences.

## Walk through the first review finding

Open `review/original_recommendation.py` and find `zip(ranks, truths)`. What if there are two prediction rows but one label? The original implementation silently scores one row and returns 1.0. Run `review/reproduce.py` to see it. Open `src/ranking_lab/metrics.py` and explain the checks that reject the batch. Show the parametrised test for both mismatch directions.

Discuss the consequence: missing labels could originate upstream, and the evaluator should make the problem visible rather than produce a smaller, misleading denominator. This does not mean the original saved result had missing labels; the reproduction demonstrates a latent defect.

## Walk through the second finding

The old neural loop generates eight targets per household; the transition loop counts all eleven adjacent pairs. Show that all are training-household events: it is unequal exposure, not held-out leakage. The fix builds a shared supervised prefix/target table and derives all baseline counts from it. The test explicitly checks that the unused final event is absent.

## Be ready for these follow-ups

- Why not use random event splits? They could mix a household across partitions and produce an easier evaluation than the intended new-household task.
- Why use a paired bootstrap? The two models are evaluated on the same households, so resample the per-household difference. The interval conditions on one fitted model and generated dataset; it does not establish real-population performance.
- Why only one seed? This is a small demonstration. Repeating training and generation seeds is a next step, and should precede stronger performance claims.
- Does a higher recall mean deploy the GRU? No. The uncertainty, small absolute difference, simple generator and operational cost matter. This benchmark does not justify a production deployment.
- What do the timings prove? Only local CPU scoring for a batch of 120 prefixes, after warmup. They exclude ranking, HTTP, storage, concurrency and financial cost.
- Is this a review of someone else's work? No. It is a documented review case study of the earlier portfolio implementation, with real reproductions and regression tests. Do not describe it as an external team review or independently approved PR.
