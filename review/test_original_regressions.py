"""These TWO tests intentionally fail against the archived original revision.

Run explicitly for the red phase. The normal tests/ suite verifies the fix.
"""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location("original",Path(__file__).parent/"original_recommendation.py")
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


def test_original_must_reject_missing_truth_rows():
    with pytest.raises(ValueError):
        original.scores(np.array([[.9,.6,.3,.1],[.9,.6,.3,.1]]),np.array([0]))


def test_original_transition_must_share_neural_target_events():
    items=list(range(12));neural_targets=[items[i] for i in range(3,11)]
    original_transition_pairs=list(zip(items[:-1],items[1:]))
    assert len(original_transition_pairs)==len(neural_targets)
