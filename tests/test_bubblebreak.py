import numpy as np
import pandas as pd

from src.bubblebreak import entropy_diversity, make_environment, recommend, simulate


def test_recommendations_are_unique_seeded_and_k_bounded():
    users, topics = make_environment(n_users=12, n_items=24, seed=3)
    scores = topics @ users[0]
    first = recommend(scores, topics, k=7, diversity_weight=.3)
    second = recommend(scores, topics, k=7, diversity_weight=.3)
    assert first == second and len(first) == len(set(first)) == 7


def test_entropy_and_simulation_are_reproducible():
    assert entropy_diversity(np.array([4, 4, 0])) == 1.0
    first = simulate(rounds=8, n_users=36, n_items=36, seed=42)
    second = simulate(rounds=8, n_users=36, n_items=36, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.policy) == {"engagement", "diversity-aware"}


def test_diversity_reranker_trades_some_clicks_for_broader_exposure():
    result = simulate(rounds=24, n_users=120, n_items=90, seed=42)
    final = result[result["round"] == 24].set_index("policy")
    assert final.loc["diversity-aware", "mean_user_topic_entropy_bits"] > final.loc["engagement", "mean_user_topic_entropy_bits"]
    assert final.loc["diversity-aware", "exposure_gini"] < final.loc["engagement", "exposure_gini"]
    assert final.loc["diversity-aware", "engagement_rate"] < final.loc["engagement", "engagement_rate"]
