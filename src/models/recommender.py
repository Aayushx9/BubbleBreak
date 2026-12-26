"""PyTorch matrix factorisation, trained online from clicks, plus two ranking policies."""
import torch
from torch import nn

class MF(nn.Module):
    def __init__(self, users, items, dim=16, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.u = nn.Parameter(torch.randn(users, dim, generator=g) * 0.1)
        self.v = nn.Parameter(torch.randn(items, dim, generator=g) * 0.1)
        self.b = nn.Parameter(torch.zeros(items))
        self.opt = torch.optim.Adam(self.parameters(), lr=0.05, weight_decay=1e-5)

    def scores(self):
        return torch.sigmoid(self.u @ self.v.T + self.b)

    def learn(self, slate, clicks):
        users = torch.arange(slate.shape[0]).unsqueeze(1).expand_as(slate)
        logits = (self.u[users] * self.v[slate]).sum(-1) + self.b[slate]
        # Sum over a user's slate, mean over users, so step size does not shrink with population.
        loss = nn.functional.binary_cross_entropy_with_logits(logits, clicks, reduction="none").sum(1).mean()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return loss.item() / slate.shape[1]

def engagement_policy(scores, k, **_):
    return scores.topk(k, dim=1).indices

def diverse_policy(scores, k, topic, topics, exposure, diversity, exposure_weight):
    """Greedy re-ranking: penalise repeated topics and over-exposed items."""
    adjusted = scores - exposure_weight * exposure / exposure.max().clamp_min(1)
    used = torch.zeros(scores.shape[0], topics)
    taken = torch.zeros_like(scores, dtype=torch.bool)
    rows, picks = torch.arange(scores.shape[0]), []
    for _ in range(k):
        s = (adjusted - diversity * used[:, topic]).masked_fill(taken, -1e9)
        best = s.argmax(1)
        picks.append(best)
        taken[rows, best] = True
        used[rows, topic[best]] += 1
    return torch.stack(picks, 1)
