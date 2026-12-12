"""Draw the README charts (light + dark SVG) from docs/results/*.json, i.e. from real runs only."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e6e6e6",
                  series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#0d1117", ink="#efefef", muted="#9c9c9c", grid="#30363d",
                 series=["#338ced", "#e76624", "#00a888"]),
}
LABELS = {
    "teacher": "Teacher (hand-written rule)",
    "base_62.18": "Network, trained in 2021",
    "retrained": "Network, retrained (2026)",
    "evolved": "Network, evolved (2026)",
}


def style(ax, fig, t):
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=10)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def benchmark(t, out):
    data = json.load(open("docs/results/benchmark.json"))
    names = [n for n in LABELS if n in data] + [n for n in data if n not in LABELS]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.2))
    style(ax, fig, t)
    rng = np.random.default_rng(0)
    for row, name in enumerate(reversed(names)):
        scores = np.array(data[name])
        color = t["muted"] if name == "teacher" else t["series"][0]
        ax.scatter(scores, row + rng.uniform(-0.18, 0.18, len(scores)), s=22, color=color, alpha=0.55, linewidths=0)
        ax.plot([scores.mean()] * 2, [row - 0.3, row + 0.3], color=t["ink"], linewidth=2, solid_capstyle="round")
        ax.text(scores.max() + 4, row, f"mean {scores.mean():.1f}", va="center", fontsize=10, color=t["ink"])
    ax.set_yticks(range(len(names)), [LABELS.get(n, n.replace("_", " ")) for n in reversed(names)], color=t["ink"])
    ax.set_xlabel(f"Score per game ({len(data[names[0]])} seeded games, same seeds for every player)",
                  color=t["muted"], fontsize=10)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(out, format="svg", facecolor=t["surface"])
    plt.close(fig)


def evolution(t, out):
    """Validation score of the best network (solid, dots) and population mean on training games (faint)."""
    runs = json.load(open("docs/results/evolution.json"))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    style(ax, fig, t)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    for i, run in enumerate(runs):
        color = t["series"][i]
        means = np.array([np.mean(g) for g in run["generations"]])
        smooth = np.convolve(means, np.ones(5) / 5, mode="valid")
        ax.plot(np.arange(4, len(means)) + 1, smooth, color=color, linewidth=1, alpha=0.35)
        gens, vals = zip(*([[0, run["start_validation"]]] + [[g + 1, v] for g, v in run["validation"]]))
        ax.plot(gens, vals, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=t["surface"], markeredgewidth=1.5)
        ax.text(gens[-1] + 1.5, vals[-1], f"mutation ×{run['magnitude']:g}", va="center", fontsize=10, color=t["ink"])
    ax.text(0.5, runs[0]["start_validation"] - 3, "trained network", fontsize=9, color=t["muted"], va="top")
    ax.set_xlabel("Generation   (solid: best network on 20 validation games · faint: population mean)",
                  color=t["muted"], fontsize=10)
    ax.set_ylabel("Mean score", color=t["muted"], fontsize=10)
    ax.set_xlim(0, len(means) + 14)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out, format="svg", facecolor=t["surface"])
    plt.close(fig)


for theme, t in THEMES.items():
    benchmark(t, f"docs/assets/benchmark-{theme}.svg")
    if os.path.exists("docs/results/evolution.json"):  # written by scripts/evolve.py runs
        evolution(t, f"docs/assets/evolution-{theme}.svg")
print("charts written to docs/assets/")
