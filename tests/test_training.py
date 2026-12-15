import json
from pathlib import Path
import numpy as np
from ranking_lab.benchmark import training_pairs,fit_baselines,sequences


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
    report=json.loads((Path(__file__).parents[1]/"reports/grocery_split.json").read_text())
    sets=[set(report[x]) for x in ["train","validation","test"]]
    assert list(map(len,sets))==[360,120,120]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
