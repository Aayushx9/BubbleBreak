"""Reproducible synthetic recommender simulation with a diversity-aware reranker."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_environment(n_users: int = 120, n_items: int = 90, n_topics: int = 6,
                     seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return user-topic interests and item-topic vectors for a synthetic world."""
    if min(n_users, n_items, n_topics) < 2:
        raise ValueError("users, items, and topics must each be at least 2")
    rng = np.random.default_rng(seed)
    user_interest = rng.dirichlet(np.full(n_topics, 0.35), size=n_users)
    item_topic = rng.dirichlet(np.full(n_topics, 0.12), size=n_items)
    return user_interest, item_topic


def recommend(scores: np.ndarray, item_topics: np.ndarray, k: int = 8,
              diversity_weight: float = 0.0, seen: set[int] | None = None,
              item_exposures: np.ndarray | None = None) -> list[int]:
    """Greedy engagement or maximal-marginal-relevance list with topic novelty."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or item_topics.ndim != 2 or len(scores) != len(item_topics):
        raise ValueError("scores and item_topics must describe the same item set")
    if k < 1 or not 0 <= diversity_weight <= 1:
        raise ValueError("k must be positive and diversity_weight must be in [0, 1]")
    excluded = seen or set()
    norms = np.linalg.norm(item_topics, axis=1, keepdims=True)
    similarity_matrix = (item_topics @ item_topics.T) / (norms @ norms.T + 1e-12)
    selected: list[int] = []
    available = np.ones(len(scores), dtype=bool)
    if excluded:
        available[list(excluded)] = False
    while available.any() and len(selected) < k:
        redundancy = similarity_matrix[:, selected].max(axis=1) if selected else np.zeros(len(scores))
        novelty = 1 - redundancy
        if item_exposures is not None:
            counts = np.asarray(item_exposures, dtype=float)
            if counts.shape != scores.shape:
                raise ValueError("item_exposures must have one count per item")
            rarity = 1 / np.sqrt(1 + counts)
            rarity = rarity / max(float(rarity.max()), 1e-12)
            novelty = 0.65 * novelty + 0.35 * rarity
        values = (1 - diversity_weight) * scores + diversity_weight * novelty
        values[~available] = -np.inf
        best = int(np.argmax(values))
        selected.append(best); available[best] = False
    return selected


def entropy_diversity(topic_counts: np.ndarray) -> float:
    """Shannon entropy in bits; zero when there are no exposures."""
    counts = np.asarray(topic_counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def concentration(exposures: np.ndarray) -> float:
    """Herfindahl concentration index over item exposures, from 1/N to 1."""
    values = np.asarray(exposures, dtype=float)
    if values.sum() <= 0:
        return 0.0
    p = values / values.sum()
    return float(np.square(p).sum())


def simulate(rounds: int = 24, n_users: int = 120, n_items: int = 90,
             k: int = 8, seed: int = 42, diversity_weight: float = 0.32) -> pd.DataFrame:
    """Run both policies from the same synthetic users/items and seed."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    users, topics = make_environment(n_users, n_items, seed=seed)
    records = []
    for policy, weight in [("engagement", 0.0), ("diversity-aware", diversity_weight)]:
        # Identical random stream per policy gives a paired, reproducible comparison.
        rng = np.random.default_rng(seed + 1)
        interests = users.copy()
        item_exposures = np.zeros(n_items, dtype=float)
        user_topic_exposures = np.zeros((n_users, topics.shape[1]), dtype=float)
        for round_id in range(rounds):
            clicked = 0
            for user_id, interest in enumerate(interests):
                scores = topics @ interest
                seen = set()
                picks = recommend(scores, topics, k=k, diversity_weight=weight, seen=seen,
                                  item_exposures=item_exposures if weight else None)
                item_exposures[picks] += 1
                user_topic_exposures[user_id] += topics[picks].sum(axis=0)
                relevance = np.clip(scores[picks], 0, 1)
                position_weight = np.exp(-0.42 * np.arange(len(picks)))
                click_probability = relevance * position_weight
                click_probability = click_probability / click_probability.sum()
                clicked_position = int(rng.choice(len(picks), p=click_probability))
                did_click = rng.random() < relevance[clicked_position]
                clicked += int(did_click)
                # The click is drawn from the displayed ranking and feeds the next round.
                if picks and did_click:
                    interest = (0.94 * interest + 0.06 * topics[picks[clicked_position]])
                    interests[user_id] = interest / interest.sum()
            topic_exposure = item_exposures @ topics
            records.append({"round": round_id + 1, "policy": policy,
                "engagement_rate": clicked / n_users,
                "topic_entropy_bits": entropy_diversity(topic_exposure),
                "mean_user_topic_entropy_bits": float(np.mean([entropy_diversity(row) for row in user_topic_exposures])),
                "item_concentration": concentration(item_exposures),
                "exposure_gini": _gini(item_exposures),
                "distinct_items_exposed": int(np.count_nonzero(item_exposures))})
    return pd.DataFrame(records)


def _gini(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=float))
    if not len(arr) or arr.sum() == 0:
        return 0.0
    n = len(arr)
    return float((2 * np.sum((np.arange(n) + 1) * arr) / (n * arr.sum())) - (n + 1) / n)
