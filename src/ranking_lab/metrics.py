"""Full-catalogue metrics with one relevant next item per evaluation row."""
import numpy as np


def ranking_scores(predictions, truths, k=3):
    """Return Recall@k, NDCG@k and per-row hits; reject incomplete batches.

    Higher scores rank first. Ties retain ascending catalogue item index.
    With one relevant item, Recall@k equals HitRate@k. The ideal DCG is 1.
    """
    predictions = np.asarray(predictions)
    truths = np.asarray(truths)
    if predictions.ndim != 2 or 0 in predictions.shape:
        raise ValueError("predictions must be a non-empty rows-by-items matrix")
    if truths.ndim != 1 or len(truths) != len(predictions):
        raise ValueError("one truth is required for every prediction row")
    if not np.issubdtype(predictions.dtype, np.number) or np.iscomplexobj(predictions):
        raise ValueError("prediction scores must be real numbers")
    if not np.isfinite(predictions).all():
        raise ValueError("prediction scores must be finite")
    if not np.issubdtype(truths.dtype, np.integer):
        raise ValueError("truths must be integer catalogue indices")
    if np.any(truths < 0) or np.any(truths >= predictions.shape[1]):
        raise ValueError("truths must lie inside the scored catalogue")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= predictions.shape[1]:
        raise ValueError("k must be an integer from 1 through the catalogue size")
    # Complement reverses integer order exactly, including signed minima and
    # uint64 maxima. A float cast would merge distinct integers above 2**53.
    descending = np.bitwise_not(predictions) if np.issubdtype(predictions.dtype, np.integer) else -predictions
    ranks = np.argsort(descending, axis=1, kind="stable")
    positions = np.argmax(ranks == truths[:, None], axis=1)
    hits = (positions < k).astype(float)
    ndcg = np.where(positions < k, 1 / np.log2(positions + 2), 0)
    return {f"recall_at_{k}": float(hits.mean()), f"ndcg_at_{k}": float(ndcg.mean())}, hits
