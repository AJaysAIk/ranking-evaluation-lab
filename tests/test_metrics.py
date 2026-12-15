import numpy as np
import pytest
from ranking_lab.metrics import ranking_scores


def test_known_ranks_have_expected_metrics():
    scores,hits=ranking_scores([[.9,.6,.3,.1],[.9,.6,.3,.1]],[0,3])
    assert scores=={"recall_at_3":.5,"ndcg_at_3":.5}
    np.testing.assert_array_equal(hits,[1,0])


@pytest.mark.parametrize("truths",[[0],[0,1,2]])
def test_rejects_mismatched_prediction_and_truth_counts(truths):
    with pytest.raises(ValueError,match="every prediction row"):
        ranking_scores([[.9,.6,.3,.1],[.9,.6,.3,.1]],truths)


@pytest.mark.parametrize("predictions,truths",[([],[]),([.1,.2],[1]),(np.empty((2,0)),[0,0]),([[.1,.2]],[[1]])])
def test_rejects_invalid_dimensions_or_empty_batches(predictions,truths):
    with pytest.raises(ValueError):ranking_scores(predictions,truths,k=1)


@pytest.mark.parametrize("bad",[np.nan,np.inf,-np.inf])
def test_rejects_non_finite_scores(bad):
    with pytest.raises(ValueError,match="finite"):ranking_scores([[bad,.2]],[1],k=1)


@pytest.mark.parametrize("truths",[[-1],[3],[1.5],[True]])
def test_rejects_invalid_catalogue_labels(truths):
    with pytest.raises(ValueError):ranking_scores([[.1,.2,.3]],truths)


@pytest.mark.parametrize("k",[0,4,-1,1.5,True])
def test_rejects_invalid_cutoffs(k):
    with pytest.raises(ValueError):ranking_scores([[.1,.2,.3]],[2],k=k)


def test_ties_follow_documented_catalogue_order():
    result,_=ranking_scores([[1,1,1,1]],[3]);assert result["recall_at_3"]==0


def test_ranks_entire_catalogue():
    result,_=ranking_scores([[.9,.8,.7,.6,.5]],[4]);assert result["ndcg_at_3"]==0


def test_integer_minimum_does_not_overflow_sorting():
    result,_=ranking_scores(np.array([[np.iinfo(np.int64).min,0,1]]),[2],k=1)
    assert result["recall_at_1"]==1


@pytest.mark.parametrize("scores",[
    np.array([[2**53,2**53+1]],dtype=np.int64),
    np.array([[2**64-2,2**64-1]],dtype=np.uint64),
])
def test_large_integer_rankings_keep_exact_order(scores):
    result,_=ranking_scores(scores,[1],k=1)
    assert result["recall_at_1"]==1


def test_rejects_non_numeric_and_complex_scores():
    for value in [[['a','b']],[[1+2j,2+1j]]]:
        with pytest.raises(ValueError,match="real numbers"):ranking_scores(value,[1],k=1)
