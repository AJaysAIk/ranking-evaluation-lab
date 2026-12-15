import json
import os
from pathlib import Path
import numpy as np
from ranking_lab.benchmark import training_pairs,fit_baselines,sequences

REPORTS=Path(os.environ.get("RANKING_REPORT_DIR",Path(__file__).parents[1]/"reports"))


def test_all_comparators_use_identical_training_events():
    households=[{"household":"example","items":list(range(12))}]
    prefixes,targets=training_pairs(households)
    popularity,transitions=fit_baselines(prefixes,targets)
    assert len(targets)==int(popularity.sum())==int((transitions-1).sum())==8
    assert transitions[0,1]==1 # prefix-only edge was never a supervised target
    assert transitions[10,11]==1 # final unused event remains outside every model
    assert transitions[2,3]==2
    np.testing.assert_array_equal(targets,np.arange(3,11))


def test_generator_is_reproducible():assert sequences(5)==sequences(5)


def test_household_splits_are_disjoint():
    report=json.loads((REPORTS/"grocery_split.json").read_text())
    sets=[set(report[x]) for x in ["train","validation","test"]]
    assert list(map(len,sets))==[360,120,120]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))


def test_generated_report_preserves_evaluation_contract():
    report=json.loads((REPORTS/"recommendation.json").read_text())
    assert report['splits']==[360,120,120]
    assert report['catalogue']==30 and report['inference_batch_size']==120
    assert set(report['training_events_per_comparator'].values())=={2880}
    assert report['selected_epoch']==max(report['validation_history'],key=lambda h:h['ndcg_at_3'])['epoch']
    for metrics in report['test'].values():
        assert 0<=metrics['ndcg_at_3']<=metrics['recall_at_3']<=1
