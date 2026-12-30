"""Compare a temporal CNN with a parameter-matched MLP on six-step quote histories."""

import json

import torch
from torch import nn

from build_examples import HISTORY, LABELS
from prepare_baselines import OUTPUT
from train_ann import HIDDEN, DirectionMLP, train_pair


RESULTS = OUTPUT.parent / "cnn"
CHANNELS = (32, 8)
KERNELS = (4, 3)


class TemporalCNN(nn.Module):
    """Scan time within each window, retaining one final position per channel."""

    def __init__(self, features: int):
        super().__init__()
        # Unit stride, no padding. The two receptive fields span four and six steps.
        self.layers = nn.Sequential(
            nn.Conv1d(features, CHANNELS[0], KERNELS[0]),
            nn.ReLU(),
            nn.Conv1d(CHANNELS[0], CHANNELS[1], KERNELS[1]),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(CHANNELS[1], len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Conv1d expects [batch, channels, time]. The dataset stores time first.
        return self.layers(inputs.transpose(1, 2))


def main() -> None:
    report = train_pair({"ann": ("flat", DirectionMLP), "cnn": ("sequence", TemporalCNN)})
    if report["models"]["ann"]["parameters"] != report["models"]["cnn"]["parameters"]:
        raise ValueError("The two classifiers must have the same parameter count")
    report["settings"].update({
        "history_steps": HISTORY, "ann_hidden": HIDDEN, "cnn_channels": CHANNELS,
        "cnn_kernels": KERNELS, "stride": 1, "padding": 0,
    })
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (RESULTS / "validation.json").write_text(text + "\n", encoding="utf-8")
    for name, scores in {**report["daily"], "pooled": report["pooled"]}.items():
        print(f"{name}: CNN minus history ANN macro-F1 {scores['cnn_minus_ann_macro_f1']:+.6f}")


if __name__ == "__main__":
    main()
