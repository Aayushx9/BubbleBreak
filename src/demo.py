"""Run the paired-seed recommender simulation and plot actual synthetic results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bubblebreak import make_environment, recommend, simulate


def main():
    root = Path(__file__).resolve().parents[1]
    result = simulate(rounds=24, n_users=120, n_items=90, seed=42)
    (root / "results").mkdir(exist_ok=True); plots = root / "assets" / "plots"; plots.mkdir(parents=True, exist_ok=True)
    result.to_csv(root / "results" / "simulation-timeline.csv", index=False)
    last = result[result["round"] == result["round"].max()].set_index("policy")
    summary = {policy: {key: float(last.loc[policy, key]) for key in
        ["engagement_rate", "topic_entropy_bits", "mean_user_topic_entropy_bits",
         "item_concentration", "exposure_gini"]}
        for policy in last.index}
    summary["scope"] = "controlled synthetic simulation; not real-world causal evidence"
    (root / "results" / "simulation-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    for policy, color in [("engagement", "#4169b4"), ("diversity-aware", "#df765c")]:
        part = result[result.policy == policy]
        axes[0].plot(part["round"], part.topic_entropy_bits, color=color, label=policy)
        axes[1].plot(part["round"], part.mean_user_topic_entropy_bits, color=color, label=policy)
        axes[2].plot(part["round"], part.item_concentration, color=color, label=policy)
        axes[3].plot(part["round"], part.engagement_rate, color=color, label=policy)
    for ax, title, ylabel in zip(axes, ["System topic entropy", "Mean user topic entropy", "Item concentration", "Engagement proxy"],
                                  ["bits", "bits", "Herfindahl index", "fraction"]):
        ax.set(title=title, xlabel="Recommendation round", ylabel=ylabel); ax.grid(alpha=.2)
    axes[0].legend(frameon=False); fig.suptitle("BubbleBreak · deterministic synthetic environment", x=.05, ha="left")
    fig.tight_layout(); fig.savefig(plots / "bubblebreak-policy-comparison.png", dpi=170); plt.close(fig)
    counts = result.groupby("policy").tail(1).set_index("policy")[["mean_user_topic_entropy_bits", "item_concentration", "engagement_rate"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    counts.T.plot.bar(ax=ax, color=["#4169b4", "#df765c"])
    ax.set(title="Final-round measures · distinct scales", ylabel="Metric value", xlabel="")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(plots / "bubblebreak-final-round.png", dpi=170); plt.close(fig)
    users, items = make_environment(n_users=120, n_items=90, seed=42)
    user_y = [1 - (i + 1) / 13 for i in range(12)]
    topic_y = [1 - (i + 1) / 7 for i in range(6)]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    topic_colors = ["#4169b4", "#df765c", "#5e9f83", "#9b74b8", "#d0a346", "#558c9b"]
    exposure = np.zeros(len(items))
    for idx, user in enumerate(users[:12]):
        picks = recommend(items @ user, items, k=8, diversity_weight=.32, item_exposures=exposure)
        exposure[picks] += 1
        topic_weights = items[picks].sum(axis=0)
        topics = np.argsort(topic_weights)[-2:]
        for topic in topics:
            ax.plot([.23, .77], [user_y[idx], topic_y[topic]], color=topic_colors[topic], alpha=.24, lw=1.1)
    ax.scatter([.20] * 12, user_y, s=105, color="#283c67", edgecolor="white", linewidth=.8, zorder=3)
    ax.scatter([.80] * 6, topic_y, s=210, color=topic_colors, edgecolor="white", linewidth=1.2, zorder=3)
    for i, y in enumerate(user_y, 1): ax.text(.13, y, f"reader {i:02}", ha="right", va="center", fontsize=8)
    for i, y in enumerate(topic_y, 1): ax.text(.86, y, f"topic {i}", ha="left", va="center", fontsize=9)
    ax.set(xlim=(.03, 1.0), ylim=(0, 1), title="Sample recommendation network · synthetic round one")
    ax.text(.5, -.07, "Lines connect each simulated user to top topics among the diversity-aware list.",
            transform=ax.transAxes, ha="center", fontsize=8, color="#666")
    ax.axis("off"); fig.tight_layout()
    fig.savefig(plots / "bubblebreak-recommendation-network.png", dpi=170); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
