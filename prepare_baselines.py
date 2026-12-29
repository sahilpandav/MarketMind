"""Fit constant rules, class weights and input scaling on the pilot training dates."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from build_examples import HISTORY, LABELS, OUTPUT as EXAMPLES
from check_quote_order import DAY, SECOND
from split_days import split_days


OUTPUT = Path(__file__).resolve().parent / "artifacts" / "baselines"
INPUTS = ("snapshot", "flat")
TRAIN_DAYS = split_days()["train"]


def load_day(day: date, partition: str) -> dict[str, np.ndarray]:
    """Keep one chronological row order for both models and the two rules."""
    if day not in split_days()[partition]:
        raise ValueError(f"{day} is outside {partition}")
    with np.load(EXAMPLES / partition / f"{day}.npz", allow_pickle=False) as archive:
        rows = {key: archive[key] for key in ("time_us", "label", *INPUTS)}

    times, labels = rows["time_us"], rows["label"]
    snapshot, flat = rows["snapshot"], rows["flat"]
    n = times.size
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SECOND
    if not n or times.shape != (n,) or np.any(np.diff(times) <= 0) or np.any(times % SECOND):
        raise ValueError(f"Missing, unordered or off-grid times on {day}")
    if times[0] < start + (HISTORY - 1) * SECOND or times[-1] >= start + DAY - SECOND:
        raise ValueError(f"Window outside {day}")
    if labels.shape != (n,) or not np.isin(labels, range(len(LABELS))).all():
        raise ValueError(f"Invalid labels on {day}")
    if snapshot.shape != (n, 3) or flat.shape != (n, 23):
        raise ValueError(f"Unexpected input dimensions on {day}")
    # The sixth feature triple is the snapshot at prediction time.
    if not np.array_equal(snapshot, flat[:, 15:18]) or not np.isfinite(flat).all():
        raise ValueError(f"Misaligned or nonfinite inputs on {day}")
    return rows


def load_training() -> dict[str, np.ndarray]:
    days = [load_day(day, "train") for day in TRAIN_DAYS]
    return {key: np.concatenate([day[key] for day in days]) for key in days[0]}


def fit_scaling(values: np.ndarray) -> dict:
    """Use the population standard deviation across all training rows."""
    std = values.std(axis=0)
    std[np.ptp(values, axis=0) == 0] = 0
    return {"mean": values.mean(axis=0).tolist(), "std": std.tolist()}


def standardize(values: np.ndarray, scaling: dict) -> np.ndarray:
    """Keep training-constant columns at zero even if later values change."""
    std = np.asarray(scaling["std"])
    result = np.zeros(values.shape, dtype=np.float64)
    return np.divide(values - scaling["mean"], std, out=result, where=std > 0)


def main() -> None:
    train = load_training()
    labels = train["label"]
    counts = np.bincount(labels, minlength=len(LABELS))
    if np.any(counts == 0):
        raise ValueError("All three direction classes must occur in training")

    # argmax resolves ties by the first index in UNCHANGED, UP, DOWN order.
    rules = {"always_unchanged": LABELS.index("UNCHANGED"), "training_majority": int(counts.argmax())}
    weights = labels.size / (len(LABELS) * counts)
    report = {
        "training_days": [day.isoformat() for day in TRAIN_DAYS],
        "rows": labels.size,
        "label_order": LABELS,
        "counts": counts.tolist(),
        "constant_predictions": rules,
        "class_weights": weights.tolist(),
        "scaling": {key: fit_scaling(train[key]) for key in INPUTS},
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "preparation.json").write_text(text + "\n", encoding="utf-8")
    print(f"{labels.size:,} training examples across {len(TRAIN_DAYS)} days")
    for name, count, weight in zip(LABELS, counts, weights, strict=True):
        print(f"{name}: {count:,} examples, weight {weight:.6f}")
    for name, code in rules.items():
        print(f"{name}: {LABELS[code]}")


if __name__ == "__main__":
    main()
