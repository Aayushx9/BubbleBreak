import pandas as pd
import pytest
import torch
from src.core.simulate import compare, run
from src.core.world import Config, World
from src.evaluation.metrics import gini, topic_entropy
from src.models.recommender import diverse_policy

SMALL = Config(users=50, days=8, items=100)

def test_reproducible():
    pd.testing.assert_frame_equal(run(SMALL, "diverse"), run(SMALL, "diverse"))

def test_metrics_bounds():
    assert gini(torch.ones(10)) == pytest.approx(0)
    assert gini(torch.tensor([0., 0., 0., 9.])) == pytest.approx(.75)
    assert topic_entropy(torch.tensor([[5., 0.], [1., 1.]])).tolist() == pytest.approx([0, 1], abs=1e-6)

def test_no_duplicate_items_in_slate():
    s = diverse_policy(torch.rand(20, 30), 10, torch.arange(30) % 5, 5, torch.zeros(30), .2, .1)
    assert all(len(set(row)) == 10 for row in s.tolist())

def test_click_probability_range():
    w = World(SMALL)
    p = w.click_prob(torch.arange(100).repeat(50, 1))
    assert 0.03 <= p.min() and p.max() <= 0.40

@pytest.mark.parametrize("bad", [dict(users=1), dict(days=0), dict(k=0), dict(drift=2), dict(items=5)])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        compare(Config(**bad))

def test_unknown_policy():
    with pytest.raises(ValueError):
        run(SMALL, "other")
