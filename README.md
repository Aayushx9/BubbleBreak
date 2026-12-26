# BubbleBreak

<p align="justify">A reproducible simulation of how an engagement-driven recommender narrows what people see, and what a diversity-aware re-ranker costs. Built with PyTorch and Gradio. All data is synthetic.</p>

![BubbleBreak application](showcase/assets/app-results.png)

## Run
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                      # Gradio app
python -m src.evaluation.experiment  # five seeds and penalty sweep
python -m pytest -q
```
Notebook: [notebooks/project_experiment.ipynb](notebooks/project_experiment.ipynb), or [open in Colab](https://colab.research.google.com/github/Aayushx9/BubbleBreak/blob/main/notebooks/project_experiment.ipynb).

## Results
| Final week, mean of 5 seeds | Baseline | Diversity-aware |
|---|---|---|
| Users in a bubble | 0.784 ± 0.426 | 0.000 ± 0.000 |
| Weekly topic entropy | 0.374 ± 0.126 | 0.985 ± 0.005 |
| Expected click-through | 0.330 ± 0.012 | 0.269 ± 0.001 |
| Exposure Gini | 0.971 ± 0.003 | 0.961 ± 0.002 |

Engagement changed by -18.4% ± 2.6. The expected result (34% fewer bubbles for 2.1% engagement cost) was **not reproduced**.

- One of five baseline seeds barely formed bubbles (2.5%), so the baseline average is unstable.
- Diversity-aware entropy near 1 means topic personalisation was largely flattened.
- Item exposure stayed highly concentrated under both policies.

## Documentation
[Architecture, data and evaluation](docs/ARCHITECTURE.md) · [Changelog](CHANGELOG.md) · [Test report](TEST_REPORT.md)

## Showcase
Static site in `showcase/`. Screenshots are in `showcase/assets/`.

## Limitations and future work
The click model is invented, fairness covers item exposure only, and only greedy re-ranking is tested. Next: calibrate on a public interaction dataset, add offline evaluation and compare other re-rankers.

## License
MIT, see [LICENSE](LICENSE).
