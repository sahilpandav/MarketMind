"""Compare the four frozen pilot methods on the two validation dates."""

import json
from hashlib import sha256

import numpy as np

from build_examples import LABELS
from fit_baselines import SETTINGS
from prepare_baselines import INPUTS, OUTPUT, TRAIN_DAYS, load_day, standardize
from split_days import split_days


def check_fit(fit: dict) -> None:
    prep = fit["preparation"]
    counts = np.asarray(prep["counts"])
    if (
        fit["settings"] != SETTINGS
        or prep["training_days"] != [day.isoformat() for day in TRAIN_DAYS]
        or prep["label_order"] != list(LABELS)
        or counts.shape != (len(LABELS),)
        or np.any(counts <= 0)
        or counts.sum() != prep["rows"]
    ):
        raise ValueError("Unexpected pilot settings, training dates or labels")
    rules = {"always_unchanged": LABELS.index("UNCHANGED"), "training_majority": int(counts.argmax())}
    if prep["constant_predictions"] != rules:
        raise ValueError("Constant rules disagree with the training labels")
    for key in INPUTS:
        if not 0 < fit["models"][key]["iterations"] < SETTINGS["max_iter"]:
            raise ValueError(f"Check convergence for {key}")


def predict(rows: dict, fit: dict) -> dict[str, np.ndarray]:
    """All methods use the same rows. Neither labels nor timestamps are features."""
    prep = fit["preparation"]
    n = rows["time_us"].size
    predictions = {name: np.full(n, code) for name, code in prep["constant_predictions"].items()}
    for key in INPUTS:
        model = fit["models"][key]
        values = standardize(rows[key], prep["scaling"][key])
        scores = values @ np.asarray(model["coefficients"]).T + model["intercepts"]
        if scores.shape != (n, len(LABELS)) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid class scores for {key}")
        # Softmax preserves the order of scores, including ties.
        predictions[key] = scores.argmax(axis=1)
    return predictions


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Count actual classes by row and predicted classes by column."""
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(matrix, (actual, predicted), 1)
    classes = {}
    for i, label in enumerate(LABELS):
        hits = int(matrix[i, i])
        support = int(matrix[i].sum())
        calls = int(matrix[:, i].sum())
        classes[label] = {
            "actual": support,
            "predicted": calls,
            "precision": hits / calls if calls else 0.0,
            "recall": hits / support if support else 0.0,
            "f1": 2 * hits / (support + calls) if support + calls else 0.0,
        }
    return {
        "accuracy": int(matrix.trace()) / actual.size,
        "macro_f1": sum(row["f1"] for row in classes.values()) / len(LABELS),
        "per_class": classes,
        "confusion_matrix": matrix.tolist(),
    }


def compare(actual: np.ndarray, predictions: dict, pair: tuple[str, str] = ("snapshot", "flat")) -> dict:
    """Score all methods and count paired outcomes for the two specified methods."""
    results = {name: metrics(actual, values) for name, values in predictions.items()}
    first, second = pair
    left = predictions[first] == actual
    right = predictions[second] == actual
    # Keep the original pilot report's name for the flat history model.
    a, b = ("snapshot", "history") if pair == ("snapshot", "flat") else pair
    return {
        "rows": actual.size,
        "methods": results,
        f"{b}_minus_{a}_macro_f1": results[second]["macro_f1"] - results[first]["macro_f1"],
        "paired_counts": {
            "both_correct": int((left & right).sum()),
            f"{a}_only_correct": int((left & ~right).sum()),
            f"{b}_only_correct": int((~left & right).sum()),
            "both_wrong": int((~left & ~right).sum()),
        },
    }


def main() -> None:
    model_bytes = (OUTPUT / "models.json").read_bytes()
    fit = json.loads(model_bytes)
    check_fit(fit)
    daily = {}
    labels = []
    predictions = []
    for day in split_days()["validation"]:
        rows = load_day(day, "validation")
        calls = predict(rows, fit)
        daily[day.isoformat()] = compare(rows["label"], calls)
        labels.append(rows["label"])
        predictions.append(calls)

    # Recompute F1 across all examples instead of averaging the two daily F1 scores.
    pooled = compare(np.concatenate(labels), {
        key: np.concatenate([day[key] for day in predictions]) for key in predictions[0]
    })
    report = {
        "partition": "validation",
        "models_sha256": sha256(model_bytes).hexdigest(),
        "label_order": LABELS,
        "daily": daily,
        "pooled": pooled,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUTPUT / "validation.json").write_text(text + "\n", encoding="utf-8")
    for name, result in {**daily, "pooled": pooled}.items():
        print(f"{name} ({result['rows']:,} rows)")
        for method, scores in result["methods"].items():
            print(f"  {method}: macro-F1 {scores['macro_f1']:.6f}, accuracy {scores['accuracy']:.4%}")
        print(f"  History minus snapshot macro-F1: {result['history_minus_snapshot_macro_f1']:+.6f}")


if __name__ == "__main__":
    main()
