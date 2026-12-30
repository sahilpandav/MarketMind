"""Plot the recorded MLP curves or the matched CNN comparison without retraining."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", action="store_true", help="Show history ANN versus temporal CNN")
    if parser.parse_args().cnn:
        folder = ARTIFACTS / "cnn"
        methods = [("ann", "History ANN"), ("cnn", "Temporal CNN")]
        subtitle = "Same six-second histories and parameter count"
    else:
        folder = ARTIFACTS / "ann"
        methods = [("snapshot", "Snapshot"), ("flat", "Six-second history")]
        subtitle = "Multilayer perceptrons evaluated after each epoch"
    report = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    fig = Figure(figsize=(11, 6.6), facecolor="white")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.15, wspace=0.11, hspace=0.27)
    fig.text(0.08, 0.92, "BTCUSDT  /  One-second direction", fontsize=18, weight="bold")
    fig.text(0.08, 0.87, subtitle, color="#475569")
    for col, (partition, title) in enumerate([("train", "Training"), ("validation", "Validation")]):
        axes[0, col].set_title(title, loc="left", weight="bold", pad=10)
        for row, metric in enumerate(["macro_f1", "cross_entropy"]):
            ax = axes[row, col]
            styles = [("#92400e", "o"), ("#007477", "s")]
            endpoints = []
            for (key, name), (color, marker) in zip(methods, styles, strict=True):
                curve = report["models"][key]["curve"]
                epochs = [point["epoch"] for point in curve]
                values = [point[partition][metric] for point in curve]
                ax.plot(epochs, values, color=color, label=name, marker=marker, lw=2, ms=5)
                endpoints.append((values[-1], color))
            for (value, color), offset in zip(sorted(endpoints), (-5, 5), strict=True):
                ax.annotate(f"{value:.3f}", (epochs[-1], value), xytext=(7, offset),
                            textcoords="offset points", va="center", color=color)
            ax.set_xticks(epochs)
            ax.set_xlim(0.8, epochs[-1] + 1.1)
            ax.grid(axis="y", color="#e2e8f0")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors="#475569")
        axes[1, col].set_xlabel("Epoch", labelpad=6)
    axes[0, 0].set_ylabel("Macro-F1  (higher is better)", labelpad=10)
    axes[1, 0].set_ylabel("Cross-entropy  (lower is better)", labelpad=10)
    axes[0, 1].legend(loc="lower right", bbox_to_anchor=(1, 1.28), frameon=False, ncols=2)
    fig.text(0.08, 0.035, "Both curves use unweighted scores. Training updates use balanced class weights.",
             color="#475569", fontsize=10)
    fig.savefig(folder / "curves.png", dpi=150)


if __name__ == "__main__":
    main()
