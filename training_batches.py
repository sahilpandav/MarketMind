"""Build aligned PyTorch datasets using the pilot's training statistics."""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from build_examples import HISTORY, LABELS
from prepare_baselines import INPUTS, OUTPUT, TRAIN_DAYS, load_training, standardize


def as_sequence(flat: torch.Tensor) -> torch.Tensor:
    """Restore the time axis without changing the scaled history values."""
    triples = flat[:, :HISTORY * 3].reshape(-1, HISTORY, 3)
    # Earlier midpoints are relative to the current one, so the last offset is zero.
    offsets = torch.nn.functional.pad(flat[:, HISTORY * 3:], (0, 1))
    return torch.cat((triples, offsets.unsqueeze(-1)), dim=-1)


def training_data() -> tuple[dict, dict]:
    """Read the training dates once for all input views."""
    rows = load_training()
    prep = json.loads((OUTPUT / "preparation.json").read_text(encoding="utf-8"))
    labels = rows["label"]
    if (
        prep["training_days"] != [day.isoformat() for day in TRAIN_DAYS]
        or prep["label_order"] != list(LABELS)
        or prep["rows"] != labels.size
        or prep["counts"] != np.bincount(labels, minlength=len(LABELS)).tolist()
    ):
        raise ValueError("Training dates or labels differ from preparation.json")
    return rows, prep


def make_dataset(rows: dict, view: str, prep: dict) -> TensorDataset:
    """Apply the supplied training scaling without fitting on the supplied rows."""
    if view not in (*INPUTS, "sequence"):
        raise ValueError(f"Unknown input view: {view}")
    key = "flat" if view == "sequence" else view
    scaled = standardize(rows[key], prep["scaling"][key])
    inputs = torch.from_numpy(scaled.astype(np.float32))
    if not torch.isfinite(inputs).all():
        raise ValueError(f"Nonfinite scaled inputs for {view}")
    if view == "sequence":
        inputs = as_sequence(inputs)
    targets = torch.from_numpy(rows["label"].astype(np.int64))
    return TensorDataset(inputs, targets)


def training_loader(view: str, batch_size: int = 256) -> DataLoader:
    """Pair one input representation with the same class IDs on every pass."""
    rows, prep = training_data()
    dataset = make_dataset(rows, view, prep)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)


def main() -> None:
    for view in (*INPUTS, "sequence"):
        loader = training_loader(view)
        inputs, targets = next(iter(loader))
        print(f"{view}: {len(loader.dataset):,} examples, {len(loader):,} batches")
        print(f"  First batch on {inputs.device}: inputs {tuple(inputs.shape)} {inputs.dtype}, "
              f"targets {tuple(targets.shape)} {targets.dtype}")


if __name__ == "__main__":
    main()
