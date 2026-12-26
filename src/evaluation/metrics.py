import math
import torch

def topic_entropy(counts):
    """Entropy per user, scaled to 0 (one topic) .. 1 (all topics equally)."""
    p = counts / counts.sum(1, keepdim=True).clamp_min(1)
    return -(p * p.clamp_min(1e-12).log()).sum(1) / math.log(counts.shape[1])

def gini(x):
    """Exposure concentration: 0 = every item shown equally, 1 = one item gets everything."""
    x = x.sort().values
    n = x.numel()
    if x.sum() == 0:
        return 0.0
    i = torch.arange(1, n + 1, dtype=x.dtype)
    return float(((2 * i - n - 1) * x).sum() / (n * x.sum()))
