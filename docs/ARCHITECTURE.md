# Architecture and method

`app.py`, the notebook and the experiment script all call `src/core/simulate.py`.

| Module | Role |
|---|---|
| `src/core/world.py` | Configuration, synthetic users and items, clicks, taste drift |
| `src/models/recommender.py` | PyTorch matrix factorisation and both ranking policies |
| `src/evaluation/metrics.py` | Topic entropy and Gini |
| `src/evaluation/experiment.py` | Seeds, sweep and exported results |

## Data
No external dataset. 400 items in 10 topics, each with a random quality. Users start with skewed topic tastes.

## Click model
`p = 0.03 + 0.25 * topic taste / favourite taste + 0.12 * quality`. Tastes move 3% per day toward clicked topics.

An earlier version let click-through reach about 95%. It was replaced before the reported run because that range is implausible.

## Evaluation
A user is in a bubble when normalised topic entropy over the last 7 days of recommendations is below 0.5. Final-week means are averaged over seeds 0 to 4. Both policies share the seed, model and exploration noise. The sweep uses seed 0 only. The default penalty (0.15) was not retuned after seeing results.
