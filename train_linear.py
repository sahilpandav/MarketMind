"""Demonstrate one PyTorch training epoch on each pilot input view."""

import json
import math
from collections.abc import Iterable

import torch
from torch import nn

from build_examples import LABELS
from prepare_baselines import INPUTS, OUTPUT
from training_batches import training_loader


def run_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    class_weights: torch.Tensor,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Return weighted cross-entropy per example. Omit the optimizer to hold weights fixed."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), reduction="sum")
    total_loss = 0.0
    rows = 0

    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            batch_loss = criterion(logits, targets)
            if not torch.isfinite(batch_loss):
                raise FloatingPointError(f"Nonfinite loss after {rows} examples")

            if training:
                # Training weights average one globally. Keep their scale across batches.
                (batch_loss / targets.size(0)).backward()
                optimizer.step()

            total_loss += batch_loss.item()
            rows += targets.size(0)

    return total_loss / rows


def main() -> None:
    device = torch.device("cpu")
    torch.set_num_threads(1)
    prep = json.loads((OUTPUT / "preparation.json").read_text(encoding="utf-8"))
    expected = [prep["rows"] / (len(LABELS) * count) for count in prep["counts"]]
    if prep["class_weights"] != expected:
        raise ValueError("Class weights disagree with training counts")
    class_weights = torch.tensor(expected, dtype=torch.float32)

    for view in INPUTS:
        loader = training_loader(view)
        features = loader.dataset.tensors[0].size(1)
        model = nn.Linear(features, len(LABELS)).to(device)
        # Zero logits give every class probability 1/3 before the first update.
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        online = run_epoch(model, loader, class_weights, device, optimizer)
        final = run_epoch(model, loader, class_weights, device)
        print(f"{view} on {device}: {len(loader.dataset):,} rows, {len(loader):,} updates")
        print(f"  Weighted training loss: initial {math.log(len(LABELS)):.6f}, "
              f"during updates {online:.6f}, after updates {final:.6f}", flush=True)


if __name__ == "__main__":
    main()
