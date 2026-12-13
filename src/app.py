"""Interactive Gradio controls for the actual BubbleBreak simulator."""
from __future__ import annotations

import json

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bubblebreak import simulate


def run_configured_simulation(rounds: int, users: int, items: int, k: int,
                              diversity_weight: float, seed: int):
    timeline = simulate(rounds=int(rounds), n_users=int(users), n_items=int(items),
                        k=int(k), diversity_weight=float(diversity_weight), seed=int(seed))
    final = timeline[timeline["round"] == timeline["round"].max()].set_index("policy")
    summary = {policy: {field: float(final.loc[policy, field]) for field in
        ["engagement_rate", "mean_user_topic_entropy_bits", "item_concentration", "exposure_gini"]}
        for policy in final.index}
    summary["scope"] = "Synthetic simulation only; no real-world causal claim."
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    fields = [("mean_user_topic_entropy_bits", "Mean user topic entropy"),
              ("exposure_gini", "Exposure Gini"), ("engagement_rate", "Engagement proxy")]
    colors = {"engagement": "#4169b4", "diversity-aware": "#df765c"}
    for axis, (field, label) in zip(axes, fields):
        for policy in ["engagement", "diversity-aware"]:
            part = timeline[timeline.policy == policy]
            axis.plot(part["round"], part[field], label=policy, color=colors[policy])
        axis.set(title=label, xlabel="Round"); axis.grid(alpha=.18)
    axes[0].set_ylabel("bits"); axes[1].set_ylabel("index"); axes[2].set_ylabel("fraction")
    axes[0].legend(frameon=False); fig.tight_layout()
    return timeline, summary, fig


def build_demo():
    with gr.Blocks(title="BubbleBreak · Recommendation simulation") as demo:
        gr.Markdown("# BubbleBreak\nConfigure a synthetic user/content world and compare the engagement ranking with the diversity-aware reranker. This app runs the Python simulator on each submission.")
        with gr.Row():
            rounds = gr.Slider(4, 40, value=24, step=1, label="Recommendation rounds")
            users = gr.Slider(20, 240, value=120, step=10, label="Synthetic users")
            items = gr.Slider(20, 180, value=90, step=10, label="Content items")
        with gr.Row():
            k = gr.Slider(3, 15, value=8, step=1, label="Items per recommendation")
            weight = gr.Slider(0, 0.8, value=0.32, step=0.02, label="Diversity weight")
            seed = gr.Number(value=42, precision=0, label="Random seed")
        run = gr.Button("Run both policies", variant="primary")
        plots = gr.Plot(label="Round-by-round policy comparison")
        metrics = gr.JSON(label="Final-round metrics")
        data = gr.Dataframe(label="Full simulation timeline", interactive=False)
        run.click(run_configured_simulation, [rounds, users, items, k, weight, seed], [data, metrics, plots])
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False)
