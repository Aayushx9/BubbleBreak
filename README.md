# BubbleBreak — Recommendation Diversity Simulator

> **Project website: [BubbleBreak on GitHub Pages](https://aayushx9.github.io/BubbleBreak/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/BubbleBreak](https://github.com/Aayushx9/BubbleBreak)

BubbleBreak compares engagement-ranked recommendations with a diversity-aware reranker in a seeded synthetic world. It explores how repeated clicks and preference updates can change exposure and topic diversity over multiple recommendation rounds.

![BubbleBreak app comparing user-configured recommendation policies](assets/screenshots/interactive-demo.png)

## Features and workflow

- Configure synthetic user/item counts, rounds, list length, diversity weight, and random seed.
- Generate Dirichlet-distributed user interests and item-topic vectors.
- Compare engagement ranking with maximal-marginal-relevance topic novelty and an exposure bonus.
- Simulate feedback and interest drift; inspect per-round diversity, exposure Gini, item concentration, and engagement proxy.
- View timelines for the two policies in the Gradio interface.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # reproduce the 24-round experiment and plots
python -m src.app                  # launch at http://127.0.0.1:7860
python -m pytest -q
```

## Notebook

- Full executable notebook: [`notebooks/FULL_NOTEBOOK_BubbleBreak.ipynb`](notebooks/FULL_NOTEBOOK_BubbleBreak.ipynb)
- [Google Colab link — pending upload of this notebook to the repository](https://colab.research.google.com/github/Aayushx9/BubbleBreak/blob/main/notebooks/FULL_NOTEBOOK_BubbleBreak.ipynb)

The notebook reruns the simulator and launches the same application. Colab's share link is temporary to that active session.

## Example results and limitations

In the fixed-seed 120-user, 90-item, six-topic, 24-round run, final-round mean per-user topic entropy was **0.843 bits** for engagement ranking and **1.149 bits** for diversity-aware ranking. Exposure Gini was **0.502 vs 0.315**, and the engagement proxy was **0.692 vs 0.633**. These are outcomes of this specific synthetic simulator only, not evidence of real-world causal effects or a fairness guarantee.

## Method, credits, and license

The current implementation is a transparent deterministic reranker, not a trained production recommender. Users, topics, click behavior, and preference drift are synthetic assumptions. Entropy is topic spread, not viewpoint quality, representation justice, or user welfare. The project has no external dataset and no selected project license. GitHub Pages shows saved results only.
