# BubbleBreak · Recommender diversity simulator

BubbleBreak is a seeded synthetic recommendation environment. It compares a ranking that optimizes a user's current affinity with a maximal-marginal-relevance reranker that also rewards topic novelty and lowers cumulative exposure of already-promoted items. Clicks feed back into user interests over repeated rounds.

**Project site:** `docs/index.html` (not published) · **Repository:** not created · **Colab:** notebook is ready after a repository URL is added once one exists.

![Simulation timeline from the deterministic 24-round run](assets/plots/bubblebreak-policy-comparison.png)

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m pytest -q
```

The fixed-seed run uses 120 synthetic users, 90 synthetic items, six interpretable topics, and 24 rounds. In the final round, mean per-user topic entropy was **0.843 bits** for engagement ranking and **1.149 bits** for diversity-aware ranking; exposure Gini was **0.502 vs 0.315**; the engagement proxy was **0.692 vs 0.633**. These are measurements of this synthetic simulator only, not real-world causal evidence. `results/simulation-timeline.csv` is the full time series.

## Method and limitations

The diversity-aware policy is a deterministic reranker, not a trained recommender and not a fairness guarantee. Topic vectors, preference drift, and click behavior are synthetic assumptions. Entropy captures topic spread, not viewpoint quality, representation justice, or user welfare. Increasing catalog exposure diversity can lower the chosen engagement proxy. PyTorch is not required because the implemented policies are explicit ranking rules.

This is a new implementation requested for this output. An earlier portfolio card asserted a 1,000-agent/90-day effect without local source material; that unverified number is not reused. No license is selected pending confirmation. See [`DEPLOYMENT.md`](DEPLOYMENT.md).
