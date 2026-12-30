"""Trace one training window through the same untrained projections with one and two heads."""

import json
from datetime import UTC, datetime

import torch
from matplotlib.figure import Figure

from attention import SelfAttention
from build_examples import HISTORY
from check_quote_order import SECOND
from prepare_baselines import OUTPUT, TRAIN_DAYS, load_day, standardize
from training_batches import as_sequence


RESULTS = OUTPUT.parent / "attention"
SEED = 42


def first_window() -> tuple[str, torch.Tensor]:
    """Use the earliest eligible training example and the frozen flat scaling."""
    rows = load_day(TRAIN_DAYS[0], "train")
    prep = json.loads((OUTPUT / "preparation.json").read_text(encoding="utf-8"))
    if prep["training_days"] != [day.isoformat() for day in TRAIN_DAYS]:
        raise ValueError("Unexpected scaling dates")
    flat = standardize(rows["flat"][:1], prep["scaling"]["flat"])
    end = datetime.fromtimestamp(int(rows["time_us"][0]) / SECOND, UTC)
    return end.isoformat(), as_sequence(torch.tensor(flat, dtype=torch.float32))


def plot_weights(report: dict) -> None:
    """Show all query rows on a common color scale."""
    single, multi = report["single"]["weights"], report["multi"]["weights"]
    matrices = [torch.tensor(rows) for rows in single + multi]
    names = ["Single head", "Two heads  /  Head 1", "Two heads  /  Head 2"]
    labels = [f"t−{lag}" if lag else "t" for lag in reversed(range(HISTORY))]
    fig = Figure(figsize=(12, 5.4), facecolor="white")
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.21, top=0.77, wspace=0.18)
    fig.text(0.07, 0.90, "How each second weights the six observations", size=18, weight="bold")
    fig.text(0.07, 0.84, f"BTCUSDT   /   Window ends at {report['end_utc']}   /   Untrained projections",
             color="#475569")
    maximum = max(float(matrix.max()) for matrix in matrices)
    for ax, matrix, name in zip(axes, matrices, names, strict=True):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        ax.set_title(name, loc="left", weight="bold", fontsize=11)
        ax.set_xticks(range(HISTORY), labels)
        ax.set_yticks(range(HISTORY), labels)
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Key time")
        for i, row in enumerate(matrix):
            for j, weight in enumerate(row):
                color = "white" if weight > 0.57 * maximum else "#102a43"
                ax.text(j, i, f"{weight:.1%}", ha="center", va="center", color=color, size=9)
    axes[0].set_ylabel("Query time")
    fig.text(0.07, 0.05, "Each row sums to 100% before rounding. The bottom row uses the query at t.",
             color="#475569")
    fig.savefig(RESULTS / "weights.png", dpi=150)


@torch.inference_mode()
def main() -> None:
    end, inputs = first_window()
    torch.manual_seed(SEED)
    width = inputs.size(-1)
    single = SelfAttention(width)
    multi = SelfAttention(width, heads=2)
    multi.load_state_dict(single.state_dict())
    report = {
        "partition": "train", "end_utc": end, "seed": SEED, "trained": False,
        "features": ["spread", "displayed_quantity", "imbalance", "relative_midpoint"],
        "standardized_inputs": inputs[0].tolist(),
        "projection_matrices": {name: param.tolist() for name, param in single.named_parameters()},
    }
    for name, module in [("single", single), ("multi", multi)]:
        trace = {}
        module(inputs, trace=trace)
        # Drop the batch axis only. Projected tensors retain their head axis.
        report[name] = {key: tensor[0].tolist() for key, tensor in trace.items()}
        print(f"{name}: {module.heads} head(s), width {module.head_width}")
        print("Final query weights", trace["weights"][0, :, -1])
        print("Final output", trace["output"][0, -1])

    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (RESULTS / "trace.json").write_text(text + "\n", encoding="utf-8")
    plot_weights(report)


if __name__ == "__main__":
    main()
