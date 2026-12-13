![BubbleBreak — recommendation systems and information diversity](assets/readme/bubblebreak-banner.svg)

# BubbleBreak · Recommendation Diversity Simulator

> **Current public site** (the redesign shown below is local and not deployed): [aayushx9.github.io/BubbleBreak](https://aayushx9.github.io/BubbleBreak/) · **Repository:** [Aayushx9/BubbleBreak](https://github.com/Aayushx9/BubbleBreak)

BubbleBreak studies how ranking policy and synthetic feedback can change which topics and items receive exposure. The rebuilt site lets visitors replay actual results from a seeded Python run and compare both ranking strategies round by round.

![BubbleBreak simulation viewer comparing both policies at a selected round](assets/readme/bubblebreak-interactive-demo.png)

[View the full-page website capture](assets/readme/bubblebreak-site-final-capture.png)

## What the simulation does

![BubbleBreak feedback loop: interests, ranking, clicks, preference updates, and measurements](assets/readme/bubblebreak-workflow.svg)

The Python simulator creates Dirichlet-distributed user interests and item-topic vectors, compares affinity ranking with a diversity-aware MMR/exposure reranker, samples position-weighted clicks, and applies a small interest update. It records system/user topic entropy, item concentration, exposure Gini, and an engagement proxy.

## Technology stack

Python, NumPy, pandas, Matplotlib, and Gradio for the simulator/app; the Pages replay viewer uses HTML, CSS, SVG, and vanilla JavaScript.

## Example outcome

In the fixed-seed run (120 synthetic users, 90 items, six topics, 24 rounds), final mean user-topic entropy was **0.843 → 1.149 bits**, exposure Gini **0.502 → 0.315**, and engagement proxy **0.692 → 0.633** (engagement ranking → diversity-aware). These results are specific to this synthetic mechanism.

![Python-generated BubbleBreak policy comparison](assets/plots/bubblebreak-policy-comparison.png)

## Run and preview locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # regenerate the 24-round data and plots
python -m src.app                  # configurable Python/Gradio simulator
python -m pytest -q
python -m http.server 8000 --directory docs   # static website at localhost:8000
```

The Pages viewer replays `docs/data/simulation-timeline.csv`; changing the round, metric, or policy emphasis filters the saved run. It does not run a new Python simulation or claim a live recommendation system.

## Notebook, method, and limits

- [Full executable notebook](notebooks/FULL_NOTEBOOK_BubbleBreak.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aayushx9/BubbleBreak/blob/main/notebooks/FULL_NOTEBOOK_BubbleBreak.ipynb)
- [Compact walkthrough](notebooks/demo.ipynb)

All users, topics, clicks, and preference drift are generated. Entropy and Gini do not measure viewpoint quality, representation justice, or user welfare; the reranker is not a learned production recommender or fairness guarantee. No external dataset is used. **Author:** Aayush Bharadwaj. No project license is selected. The website uses saved data only.
