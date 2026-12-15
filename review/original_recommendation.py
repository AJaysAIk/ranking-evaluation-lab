import copy
import json
import numpy as np
import torch
from torch import nn


def sequences(n=600, seed=12):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(n):
        theme = int(rng.integers(0, 6))
        seq = [theme*5 + int(rng.integers(0, 5))]
        for _ in range(11):
            item = (seq[-1] // 5)*5 + (seq[-1] % 5 + 1) % 5
            seq.append(int(item if rng.random() < .8 else rng.integers(0, 30)))
        result.append(dict(household=f'h{i:04}', items=seq))
    return result


class NextItem(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(30, 16)
        self.gru = nn.GRU(16, 32, batch_first=True)
        self.output = nn.Linear(32, 30)

    def forward(self, x):
        h, _ = self.gru(self.embedding(x))
        return self.output(h[:, -1])


def scores(predictions, truths):
    ranks = np.argsort(-predictions, axis=1, kind='stable')
    pos = np.array([int(np.where(row == truth)[0][0]) for row, truth in zip(ranks, truths)])
    recall = (pos < 3).astype(float)
    ndcg = np.where(pos < 3, 1/np.log2(pos+2), 0)
    return dict(recall_at_3=float(recall.mean()), ndcg_at_3=float(ndcg.mean())), recall


def run(out):
    torch.manual_seed(12)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = sequences()
    train, val, test = data[:360], data[360:480], data[480:]
    xs, ys = [], []
    for d in train:
        for end in range(3, 11):
            xs.append(d['items'][end-3:end]); ys.append(d['items'][end])
    x, y = torch.tensor(xs), torch.tensor(ys)
    vx = torch.tensor([d['items'][7:10] for d in val]); vy = np.array([d['items'][10] for d in val])
    tx = torch.tensor([d['items'][7:10] for d in test]); ty = np.array([d['items'][10] for d in test])
    model = NextItem(); optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    best, best_epoch, state = -1, 0, None
    history = []
    for epoch in range(1, 21):
        model.train()
        for batch in torch.randperm(len(x)).split(256):
            optimizer.zero_grad(); loss = nn.functional.cross_entropy(model(x[batch]), y[batch]); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            score, _ = scores(model(vx).numpy(), vy)
        history.append(dict(epoch=epoch, **score))
        if score['ndcg_at_3'] > best:
            best, best_epoch, state = score['ndcg_at_3'], epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state);model.eval()
    counts = np.bincount(y.numpy(), minlength=30)
    transitions = np.ones((30, 30))
    for d in train:
        for a,b in zip(d['items'][:-1], d['items'][1:]): transitions[a,b] += 1
    with torch.no_grad(): pred = model(tx).numpy()
    neural, nr = scores(pred, ty)
    pop, pr = scores(np.tile(counts, (len(test), 1)), ty)
    markov, mr = scores(transitions[tx[:, -1].numpy()], ty)
    rng = np.random.default_rng(12)
    delta = [float((nr-mr)[rng.integers(0, len(test), len(test))].mean()) for _ in range(500)]
    torch.save(state, out/'grocery_gru.pt')
    (out/'grocery_split.json').write_text(json.dumps({label:[d['household'] for d in part] for label,part in [('train',train),('validation',val),('test',test)]},indent=2))
    result = dict(setting='Synthetic sequential grocery choices, known generator; not real shopper behaviour', households=600,
                  splits=[360,120,120], catalogue=30, training_examples=len(xs), selected_epoch=best_epoch,
                  evaluation='One next-item prediction per held-out household; full 30-item catalogue; disjoint households; epoch selected on validation NDCG only',
                  test=dict(gru=neural,popularity=pop,transition=markov),
                  recall_delta_gru_minus_transition=float((nr-mr).mean()),
                  paired_household_bootstrap_95_interval=np.quantile(delta,[.025,.975]).tolist(), validation_history=history,
                  limitations='Synthetic pattern learning only; no live A/B test, causal result, GNN, RL or production recommender. Simple transition baseline may match or outperform the GRU.')
    (out/'recommendation.json').write_text(json.dumps(result,indent=2))
    return result
