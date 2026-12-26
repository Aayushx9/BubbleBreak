"""Synthetic world: items belong to topics, users have hidden topic tastes that drift."""
from dataclasses import dataclass, asdict
import torch

@dataclass
class Config:
    users: int = 1000
    days: int = 90
    items: int = 400
    topics: int = 10
    k: int = 10                  # recommendations per user per day
    drift: float = 0.03          # how fast clicks reshape tastes (the feedback loop)
    diversity: float = 0.15      # penalty for repeating a topic within one slate
    exposure: float = 0.05       # penalty for already over-exposed items
    bubble_entropy: float = 0.5  # weekly normalised topic entropy below this = bubble
    seed: int = 0

    def validate(self):
        if not (10 <= self.users <= 5000 and 7 <= self.days <= 365):
            raise ValueError("users must be 10-5000 and days 7-365")
        if not (2 <= self.topics <= 50 and self.topics * 5 <= self.items <= 5000):
            raise ValueError("need 2-50 topics and at least 5 items per topic")
        if not 1 <= self.k <= min(50, self.items):
            raise ValueError("k must be between 1 and 50")
        if not (0 <= self.drift <= 0.5 and 0 <= self.diversity <= 5 and 0 <= self.exposure <= 5):
            raise ValueError("drift, diversity or exposure out of range")
        return self

class World:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        self.topic = torch.arange(cfg.items) % cfg.topics
        self.quality = torch.rand(cfg.items, generator=g)
        # Skewed tastes: each user starts with a few favourite topics.
        raw = torch.rand(cfg.users, cfg.topics, generator=g).clamp_min(1e-6) ** 3
        self.taste = raw / raw.sum(1, keepdim=True)
        self.rng = torch.Generator().manual_seed(cfg.seed + 1)

    def click_prob(self, items):
        # Affinity is relative to the user's favourite topic, so click rates stay between 0.03 and 0.40.
        affinity = self.taste.gather(1, self.topic[items]) / self.taste.max(1, keepdim=True).values
        return 0.03 + 0.25 * affinity + 0.12 * self.quality[items]

    def step(self, slate):
        p = self.click_prob(slate)
        clicks = (torch.rand(p.shape, generator=self.rng) < p).float()
        seen = torch.zeros_like(self.taste).scatter_add_(1, self.topic[slate], clicks)
        n = seen.sum(1, keepdim=True)
        target = torch.where(n > 0, seen / n.clamp_min(1), self.taste)
        self.taste = (1 - self.cfg.drift) * self.taste + self.cfg.drift * target
        return clicks, p
