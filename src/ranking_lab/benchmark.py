"""Train on synthetic households and evaluate one held-out next item each."""
import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from .metrics import ranking_scores

CATALOGUE = 30


def sequences(n=600, seed=12):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(n):
        theme = int(rng.integers(0, 6))
        seq = [theme * 5 + int(rng.integers(0, 5))]
        for _ in range(11):
            following = (seq[-1] // 5) * 5 + (seq[-1] % 5 + 1) % 5
            seq.append(int(following if rng.random() < .8 else rng.integers(0, 30)))
        result.append(dict(household=f"h{i:04}", items=seq))
    return result


def training_pairs(households):
    """Every comparator sees these same eight target events per household."""
    xs, ys = [], []
    for household in households:
        for end in range(3, 11):
            xs.append(household["items"][end - 3:end])
            ys.append(household["items"][end])
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


def fit_baselines(prefixes, targets):
    popularity = np.bincount(targets, minlength=CATALOGUE)
    transitions = np.ones((CATALOGUE, CATALOGUE))
    np.add.at(transitions, (prefixes[:, -1], targets), 1)
    return popularity, transitions


class NextItem(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CATALOGUE, 16)
        self.gru = nn.GRU(16, 32, batch_first=True)
        self.output = nn.Linear(32, CATALOGUE)

    def forward(self, x):
        hidden, _ = self.gru(self.embedding(x))
        return self.output(hidden[:, -1])


def measure_batch(call, warmups=5, repeats=30):
    for _ in range(warmups):
        call()
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return dict(batch_median_ms=float(np.median(values)), batch_p95_ms=float(np.quantile(values, .95)), repeats=repeats)


def run(out, seed=12):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = sequences(seed=seed)
    train, val, test = data[:360], data[360:480], data[480:]
    splits = {name: [d["household"] for d in part] for name, part in [("train", train), ("validation", val), ("test", test)]}
    assert not set(splits["train"]) & set(splits["validation"])
    assert not set(splits["train"]) & set(splits["test"])
    assert not set(splits["validation"]) & set(splits["test"])
    px, py = training_pairs(train)
    x, y = torch.tensor(px), torch.tensor(py)
    vx = torch.tensor([d["items"][7:10] for d in val]); vy = np.array([d["items"][10] for d in val])
    tx = torch.tensor([d["items"][7:10] for d in test]); ty = np.array([d["items"][10] for d in test])
    model = NextItem(); optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    best, best_epoch, state = -1, 0, None
    history = []
    for epoch in range(1, 21):
        model.train()
        for batch in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            score, _ = ranking_scores(model(vx).numpy(), vy)
        history.append(dict(epoch=epoch, **score))
        if score["ndcg_at_3"] > best:
            best, best_epoch, state = score["ndcg_at_3"], epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state); model.eval()
    counts, transitions = fit_baselines(px, py)
    last_items = tx[:, -1].numpy()
    with torch.inference_mode():
        predict = lambda: model(tx).numpy()
        neural, nr = ranking_scores(predict(), ty)
        pop, _ = ranking_scores(np.tile(counts, (len(test), 1)), ty)
        markov, mr = ranking_scores(transitions[last_items], ty)
        timing = {"gru": measure_batch(predict), "popularity": measure_batch(lambda: np.tile(counts, (len(test), 1))), "transition": measure_batch(lambda: transitions[last_items])}
    rng = np.random.default_rng(seed)
    deltas = [float((nr - mr)[rng.integers(0, len(test), len(test))].mean()) for _ in range(500)]
    result = dict(setting="Synthetic grocery sequences; not real shopper behaviour", seed=seed, households=600,
        splits=[360, 120, 120], catalogue=CATALOGUE, training_examples=len(px),
        training_events_per_comparator={"gru":len(px), "popularity":len(py), "transition":int((transitions-1).sum())},
        selected_epoch=best_epoch, evaluation="One next item per held-out household; full catalogue; disjoint households; validation-only checkpoint selection",
        test=dict(gru=neural, popularity=pop, transition=markov), recall_delta_gru_minus_transition=float((nr-mr).mean()),
        paired_household_bootstrap_95_interval=np.quantile(deltas,[.025,.975]).tolist(),
        inference_batch_size=len(test), local_cpu_timing=timing,
        environment=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, platform=platform.platform(), torch_threads=2),
        validation_history=history,
        limitations="One generated dataset/seed; bootstrap conditions on this fitted model. No live A/B test, GNN, RL or production recommender. Local timings exclude ranking, IO and network; no financial serving-cost claim. Synthetic generator favours a transition baseline.")
    (out/"recommendation.json").write_text(json.dumps(result,indent=2)+"\n")
    (out/"grocery_split.json").write_text(json.dumps(splits,indent=2)+"\n")
    (out/"data_manifest.json").write_text(json.dumps(dict(generator="sequences", seed=seed, sha256=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()),indent=2)+"\n")
    torch.save(state,out/"grocery_gru.pt")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,default=Path("reports"));parser.add_argument("--seed",type=int,default=12)
    args=parser.parse_args(); r=run(args.out,args.seed)
    print(json.dumps({k:r[k] for k in ["test","training_events_per_comparator","recall_delta_gru_minus_transition","paired_household_bootstrap_95_interval"]},indent=2))
