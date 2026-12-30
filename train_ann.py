"""Compare snapshot and history MLPs on the two pilot validation dates."""

import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from build_examples import LABELS
from prepare_baselines import INPUTS, OUTPUT, load_day
from split_days import split_days
from train_linear import run_epoch
from training_batches import make_dataset, training_data
from validate_baselines import compare, metrics


RESULTS = OUTPUT.parent / "ann"
DEVICE = torch.device("cpu")
SEED = 42
EPOCHS = 8
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
HIDDEN = (32, 16)


class DirectionMLP(nn.Module):
    """Map one standardized snapshot or flat history to three class logits."""

    def __init__(self, features: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(features, HIDDEN[0]),
            nn.ReLU(),
            nn.Linear(HIDDEN[0], HIDDEN[1]),
            nn.ReLU(),
            nn.Linear(HIDDEN[1], len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


@torch.inference_mode()
def evaluate(model: nn.Module, dataset: TensorDataset) -> tuple[dict, np.ndarray]:
    """Measure unweighted loss and classification scores in original row order."""
    model.eval()
    inputs, targets = dataset.tensors
    logits = torch.cat([model(batch.to(DEVICE)).cpu() for batch in inputs.split(8192)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite classifier scores")
    calls = logits.argmax(dim=1).numpy()
    scores = metrics(targets.numpy(), calls)
    return {
        "cross_entropy": nn.functional.cross_entropy(logits, targets).item(),
        "macro_f1": scores["macro_f1"],
        "accuracy": scores["accuracy"],
    }, calls


def fit_view(name: str, classifier: type[nn.Module], train: TensorDataset,
             validation: TensorDataset, weights: torch.Tensor):
    torch.manual_seed(SEED)
    # A separate generator gives both models the same row order despite different widths.
    sampler = torch.Generator().manual_seed(SEED)
    model = classifier(train.tensors[0].size(-1)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    curve = []
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(train), generator=sampler)
        # Shuffle complete training examples only. Keep the six seconds inside each row intact.
        batches = (train[index] for index in order.split(BATCH_SIZE))
        run_epoch(model, batches, weights, DEVICE, optimizer)
        train_scores, _ = evaluate(model, train)
        val_scores, calls = evaluate(model, validation)
        curve.append({"epoch": epoch, "train": train_scores, "validation": val_scores})
        print(f"{name} epoch {epoch}: train F1 {train_scores['macro_f1']:.6f}, "
              f"validation F1 {val_scores['macro_f1']:.6f}", flush=True)

    # Always compare the final epoch, even if an earlier validation score was higher.
    return {"parameters": sum(p.numel() for p in model.parameters()), "curve": curve}, calls


def train_pair(methods: dict[str, tuple[str, type[nn.Module]]]) -> dict:
    """Train two classifiers using the same rows and compare the second to the first."""
    first, second = methods
    torch.set_num_threads(1)
    train, prep = training_data()
    expected = [prep["rows"] / (len(LABELS) * count) for count in prep["counts"]]
    if prep["class_weights"] != expected:
        raise ValueError("Class weights disagree with training counts")
    weights = torch.tensor(expected, dtype=torch.float32)

    # Both models use one shared set of timestamps, targets and daily boundaries.
    days = {day.isoformat(): load_day(day, "validation") for day in split_days()["validation"]}
    validation = {key: np.concatenate([rows[key] for rows in days.values()]) for key in train}
    models, predictions = {}, {}
    for name, (view, classifier) in methods.items():
        models[name], predictions[name] = fit_view(
            name, classifier, make_dataset(train, view, prep), make_dataset(validation, view, prep), weights
        )

    daily = {}
    start = 0
    for day, rows in days.items():
        end = start + len(rows["label"])
        calls = {k: v[start:end] for k, v in predictions.items()}
        daily[day] = compare(rows["label"], calls, (first, second))
        start = end
    pooled = compare(validation["label"], predictions, (first, second))
    return {
        "partition": "validation", "label_order": LABELS, "training_days": prep["training_days"],
        "training_rows": len(train["label"]), "class_weights": prep["class_weights"],
        "settings": {
            "torch": torch.__version__, "device": str(DEVICE), "seed": SEED,
            "activation": "ReLU", "optimizer": "Adam", "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE, "epochs": EPOCHS, "comparison_epoch": EPOCHS,
            "shuffle_training_rows": True, "curve_loss": "unweighted cross-entropy",
        },
        "models": models, "daily": daily, "pooled": pooled,
    }


def main() -> None:
    report = train_pair({view: (view, DirectionMLP) for view in INPUTS})
    report["settings"]["hidden"] = HIDDEN
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (RESULTS / "validation.json").write_text(text + "\n", encoding="utf-8")
    for name, scores in {**report["daily"], "pooled": report["pooled"]}.items():
        print(f"{name}: history minus snapshot F1 {scores['history_minus_snapshot_macro_f1']:+.6f}")


if __name__ == "__main__":
    main()
