"""Multi-seed benchmark and trade-off sweep. Run: python -m src.evaluation.experiment"""
import json
from dataclasses import replace, asdict
from pathlib import Path
import pandas as pd
from ..core.simulate import compare, run, summarise
from ..core.world import Config

def main(seeds=(0, 1, 2, 3, 4), lambdas=(0.0, 0.05, 0.1, 0.15, 0.25, 0.4), out="results"):
    base, histories, per_seed, sweep = Config(), [], [], []
    for s in seeds:
        h, r = compare(replace(base, seed=s))
        histories.append(h.assign(seed=s)); per_seed.append(r)
    h0 = histories[0]
    for lam in lambdas:
        d = run(replace(base, diversity=lam), "diverse")
        r = summarise(pd.concat([h0[h0.policy == "baseline"].drop(columns="seed"), d]))
        sweep.append(dict(diversity=lam, **{k: r["diverse"][k] for k in ("bubble_rate", "engagement", "entropy")},
                          bubble_change_pct=r["bubble_change_pct"], engagement_change_pct=r["engagement_change_pct"]))
        print(sweep[-1], flush=True)
    cols = ["engagement", "bubble_rate", "entropy", "exposure_gini"]
    stats = {p: {c: [float(pd.Series([r[p][c] for r in per_seed]).mean()),
                     float(pd.Series([r[p][c] for r in per_seed]).std())] for c in cols}
             for p in ("baseline", "diverse")}
    for k in ("bubble_change_pct", "engagement_change_pct"):
        v = pd.Series([r[k] for r in per_seed], dtype=float)
        stats[k] = [float(v.mean()), float(v.std())]
    Path(out).mkdir(exist_ok=True)
    pd.concat(histories).to_csv(f"{out}/history.csv", index=False)
    daily = pd.concat(histories).groupby(["policy", "day"])[cols].mean().round(4)
    data = dict(config=asdict(base), seeds=list(seeds), stats=stats, sweep=sweep,
                daily={p: daily.loc[p].to_dict("list") for p in ("baseline", "diverse")})
    Path(f"{out}/summary.json").write_text(json.dumps(data))
    Path("showcase/data.js").write_text("const R=" + json.dumps(data) + ";")
    print(json.dumps(stats, indent=1))

if __name__ == "__main__":
    main()
