"""Fit the two pilot logistic regressions on matching training examples."""

import json
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from build_examples import LABELS
from prepare_baselines import INPUTS, OUTPUT, TRAIN_DAYS, fit_scaling, load_training, standardize


# In scikit-learn 1.10, alpha = 1 / C and l1_ratio = 0 selects pure L2.
SETTINGS = {"solver": "lbfgs", "alpha": 1.0, "l1_ratio": 0.0, "max_iter": 1000, "tol": 1e-4}


def fit_model(values: np.ndarray, labels: np.ndarray, weights: list[float]) -> dict:
    """With three classes, lbfgs fits one joint multinomial model."""
    model = LogisticRegression(class_weight=dict(enumerate(weights)), **SETTINGS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(values, labels)

    iterations = int(model.n_iter_.item())
    if iterations >= model.max_iter:
        raise RuntimeError("Reached the iteration limit. Check convergence before evaluation.")
    if not np.array_equal(model.classes_, np.arange(len(LABELS))):
        raise ValueError("Unexpected class order in fitted model")
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():
        raise ValueError("Nonfinite fitted parameters")
    return {
        "iterations": iterations,
        "coefficients": model.coef_.tolist(),
        "intercepts": model.intercept_.tolist(),
    }


def main() -> None:
    train = load_training()
    prep = json.loads((OUTPUT / "preparation.json").read_text(encoding="utf-8"))
    labels = train["label"]
    counts = np.bincount(labels, minlength=len(LABELS))
    if (
        np.any(counts == 0)
        or prep["training_days"] != [day.isoformat() for day in TRAIN_DAYS]
        or prep["label_order"] != list(LABELS)
        or prep["rows"] != labels.size
        or prep["counts"] != counts.tolist()
        or prep["class_weights"] != (labels.size / (len(LABELS) * counts)).tolist()
    ):
        raise ValueError("Training labels or weights differ from preparation.json")

    models = {}
    for key in INPUTS:
        scaling = prep["scaling"][key]
        if scaling != fit_scaling(train[key]):
            raise ValueError(f"Training statistics for {key} differ from preparation.json")
        values = standardize(train[key], scaling)
        models[key] = fit_model(values, labels, prep["class_weights"])
        print(f"{key}: {labels.size:,} rows, {values.shape[1]} inputs, "
              f"{models[key]['iterations']} iterations, converged")

    # Keep the exact scaling, class order and constant rules with the fitted parameters.
    report = {
        "sklearn_version": sklearn.__version__,
        "settings": SETTINGS,
        "preparation": prep,
        "models": models,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUTPUT / "models.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
