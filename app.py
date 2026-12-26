"""Gradio app for BubbleBreak. Run: python app.py"""
import tempfile
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.core.simulate import compare
from src.core.world import Config

COLORS = {"baseline": "#c2410c", "diverse": "#0f766e"}
PANELS = [("bubble_rate", "Share of users in a bubble"), ("entropy", "Weekly topic entropy"),
          ("engagement", "Expected click-through"), ("exposure_gini", "Exposure concentration (Gini)")]

def figure(history):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, (col, title) in zip(axes.flat, PANELS):
        for policy, d in history.groupby("policy"):
            ax.plot(d.day, d[col], label=policy, color=COLORS[policy], linewidth=2)
        ax.set_title(title); ax.set_xlabel("day"); ax.grid(alpha=.25)
    axes[0, 0].legend()
    fig.tight_layout()
    return fig

def simulate(users, days, diversity, exposure, drift, seed, progress=gr.Progress()):
    try:
        cfg = Config(users=int(users), days=int(days), diversity=float(diversity),
                     exposure=float(exposure), drift=float(drift), seed=int(seed)).validate()
    except (ValueError, TypeError) as e:
        raise gr.Error(f"Check your settings: {e}")
    history, s = compare(cfg, progress)
    b, d = s["baseline"], s["diverse"]
    rows = "\n".join(f"| {name} | {b[c]:.3f} | {d[c]:.3f} |" for c, name in PANELS)
    change = s["bubble_change_pct"]
    text = (f"### Final-week averages\n| Metric | Baseline | Diversity-aware |\n|---|---|---|\n{rows}\n\n"
            f"Bubble rate change: **{'n/a (no baseline bubbles)' if change is None else f'{change:+.1f}%'}** | "
            f"Engagement change: **{s['engagement_change_pct']:+.1f}%**\n\nOne seed, synthetic users.")
    f = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
    history.to_csv(f.name, index=False)
    fig = figure(history); plt.close(fig)
    return text, fig, f.name

def build():
    with gr.Blocks(title="BubbleBreak") as demo:
        gr.Markdown("# BubbleBreak\nWhat does it cost to keep a recommender from narrowing what people see? "
                    "Run two policies on the same simulated population and compare.")
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                users = gr.Slider(100, 3000, 1000, step=100, label="Users")
                days = gr.Slider(14, 180, 90, step=1, label="Days")
                diversity = gr.Slider(0, 0.4, 0.15, step=0.01, label="Diversity penalty")
                exposure = gr.Slider(0, 0.5, 0.05, step=0.01, label="Over-exposure penalty")
                drift = gr.Slider(0, 0.15, 0.03, step=0.005, label="Taste drift per day")
                seed = gr.Number(0, precision=0, label="Random seed")
                button = gr.Button("Run simulation", variant="primary")
            with gr.Column(scale=3):
                summary = gr.Markdown("Choose settings and run the simulation. The default takes under a minute on a CPU.")
                plot = gr.Plot(label="Daily metrics")
                download = gr.File(label="Download daily history (CSV)")
        button.click(simulate, [users, days, diversity, exposure, drift, seed], [summary, plot, download])
    return demo

if __name__ == "__main__":
    build().queue().launch()
