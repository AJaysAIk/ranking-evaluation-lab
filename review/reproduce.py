"""Replay real findings from the archived benchmark revision and its fix."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from ranking_lab.metrics import ranking_scores
from ranking_lab.benchmark import training_pairs,fit_baselines

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location("original",HERE/"original_recommendation.py")
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
predictions=np.array([[.9,.6,.3,.1],[.9,.6,.3,.1]])
truths=np.array([0])
legacy,_=original.scores(predictions,truths)
try:
    ranking_scores(predictions,truths)
except ValueError as error:
    rejected=str(error)
else:
    raise AssertionError("fixed scorer silently accepted an incomplete batch")
households=[dict(household="example",items=list(range(12)))]
prefixes,targets=training_pairs(households)
old_transitions=np.ones((30,30))
for h in households:
    for a,b in zip(h['items'][:-1],h['items'][1:]):old_transitions[a,b]+=1
popularity,transitions=fit_baselines(prefixes,targets)
result=dict(
 metric_truncation=dict(prediction_rows=2,truth_rows=1,original_returned=legacy,fixed_rejection=rejected),
 comparator_exposure=dict(neural_target_events=len(targets),original_transition_events=int((old_transitions-1).sum()),fixed_transition_events=int((transitions-1).sum()),fixed_popularity_events=int(popularity.sum())),
 scope="Review of an existing portfolio benchmark; not a review of somebody else's pull request or an external reviewer endorsement.")
assert legacy['recall_at_3']==1 and result['comparator_exposure']['original_transition_events']==11
assert result['comparator_exposure']['fixed_transition_events']==8
(HERE/'reproduction.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
