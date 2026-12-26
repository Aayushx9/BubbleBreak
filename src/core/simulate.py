from collections import deque
import pandas as pd
import torch
from .world import Config, World
from ..models.recommender import MF, engagement_policy, diverse_policy
from ..evaluation.metrics import topic_entropy, gini

POLICIES = ("baseline", "diverse")

def run(cfg: Config, policy: str, progress=None) -> pd.DataFrame:
    cfg.validate()
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    world, model = World(cfg), MF(cfg.users, cfg.items, seed=cfg.seed)
    explore = torch.Generator().manual_seed(cfg.seed + 2)
    exposure, window, rows = torch.zeros(cfg.items), deque(maxlen=7), []
    for day in range(1, cfg.days + 1):
        with torch.no_grad():
            # Same small exploration noise for both policies.
            scores = model.scores() + 0.05 * torch.rand(cfg.users, cfg.items, generator=explore)
        if policy == "baseline":
            slate = engagement_policy(scores, cfg.k)
        else:
            slate = diverse_policy(scores, cfg.k, world.topic, cfg.topics, exposure,
                                   cfg.diversity, cfg.exposure)
        clicks, p = world.step(slate)
        loss = model.learn(slate, clicks)
        shown = torch.bincount(slate.flatten(), minlength=cfg.items).float()
        exposure += shown
        window.append(torch.zeros(cfg.users, cfg.topics).scatter_add_(1, world.topic[slate], torch.ones_like(p)))
        entropy = topic_entropy(sum(window))
        rows.append(dict(day=day, policy=policy, engagement=float(p.mean()),
                         ctr=float(clicks.mean()), entropy=float(entropy.mean()),
                         bubble_rate=float((entropy < cfg.bubble_entropy).float().mean()),
                         exposure_gini=gini(shown), taste_entropy=float(topic_entropy(world.taste).mean()),
                         loss=loss))
        if progress:
            progress(day / cfg.days)
    return pd.DataFrame(rows)

def summarise(history: pd.DataFrame, last: int = 7) -> dict:
    """Mean of each metric over the final `last` days, per policy, plus relative changes."""
    tail = history[history.day > history.day.max() - last]
    m = tail.groupby("policy")[["engagement", "ctr", "entropy", "bubble_rate", "exposure_gini", "taste_entropy"]].mean()
    b, d = m.loc["baseline"], m.loc["diverse"]
    change = lambda col: None if b[col] == 0 else float((d[col] - b[col]) / b[col] * 100)
    return {"baseline": b.to_dict(), "diverse": d.to_dict(),
            "bubble_change_pct": change("bubble_rate"), "engagement_change_pct": change("engagement")}

def compare(cfg: Config, progress=None):
    parts = []
    for i, policy in enumerate(POLICIES):
        report = (lambda f, i=i: progress((i + f) / 2)) if progress else None
        parts.append(run(cfg, policy, report))
    history = pd.concat(parts, ignore_index=True)
    return history, summarise(history)
