"""Read a fitted model object and derive predictions or development SHAP values."""

from pathlib import Path

import numpy as np
import pandas as pd

METHOD_NAMES = {"ogboost": "OGBoost", "cost_ogboost": "Cost-sensitive OGBoost", "xgboost": "XGBoost"}
CLASSES = ("Low", "Medium", "High")


def read_model(path):
    import cloudpickle
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))

    with Path(path).open("rb") as source:
        model = cloudpickle.load(source)
    if model.get("format") != "pfas-model-v1" or tuple(model["class_names"]) != CLASSES:
        raise ValueError("Expected a PFAS fitted-model object with Low/Medium/High class order.")
    return model


def read_models(paths, analytes, methods):
    """Read the analyte-method combinations used in a manuscript figure."""
    models = [read_model(path) for path in paths]
    expected = {(analyte, method) for analyte in analytes for method in methods}
    observed = [(model["audit"]["analyte"], model["audit"]["method"]) for model in models]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(f"Required analyte-method combinations: {sorted(expected)}")
    for model in models:
        settings = model["audit"]
        if settings["anchor"] != "Lower" or settings["mrl_multiplier"] != 3 or settings["benchmark"]:
            raise ValueError("The figure uses lower-anchor, 3xMRL models with the selected predictors.")
    return models


def matched_test_predictions(models):
    """Collect predictions for the same test wells under each method."""
    predictions = pd.concat([test_predictions(model) for model in models], ignore_index=True)
    for analyte, wells in predictions.groupby("analyte", sort=False):
        reference = None
        for method, group in wells.groupby("method", sort=False):
            current = group.set_index("well_id").sort_index()
            if not current.index.is_unique:
                raise ValueError(f"Duplicate test wells for {analyte}, {method}.")
            if reference is None:
                reference = current.true_class
            else:
                pd.testing.assert_series_equal(reference, current.true_class)
    return predictions


def test_predictions(model):
    data = model["test_data"]
    encoded = model["transform_features"](model["preprocessor"], data, model["covariates"])
    probabilities = model["normalize_probabilities"](model["model"].predict_proba(encoded))
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid test probabilities.")
    true = data["multiclass_label"].to_numpy(dtype=int)
    predicted = probabilities.argmax(axis=1)
    costs = np.array([[0, 350, 350], [6850, 0, 350], [11000000 / 270, 6850, 0]])
    if model["audit"]["anchor"] != "Lower":
        costs = np.array([[0, 350, 350], [10350, 0, 350], [17500000 / 270, 10350, 0]])
    result = pd.DataFrame({
        "well_id": data["MonitoringLocationIdentifier"].astype(str).to_numpy(),
        "analyte": model["audit"]["analyte"], "method": METHOD_NAMES[model["audit"]["method"]],
        "true_index": true, "predicted_index": predicted,
        "true_class": np.asarray(CLASSES)[true], "predicted_class": np.asarray(CLASSES)[predicted],
        "loss": costs[true, predicted],
    })
    for index, name in enumerate(CLASSES):
        result[f"prob_{name.lower()}"] = probabilities[:, index]
    for column in ("lon", "lat"):
        if column in data:
            result[column] = data[column].to_numpy()
    return result


def confusion_counts(predictions):
    rows = []
    for (analyte, method), group in predictions.groupby(["analyte", "method"], sort=False):
        for true in range(3):
            denominator = int((group.true_index == true).sum())
            for predicted in range(3):
                count = int(((group.true_index == true) & (group.predicted_index == predicted)).sum())
                rows.append(dict(analyte=analyte, method=method, true_index=true, predicted_index=predicted,
                                 true_class=CLASSES[true], predicted_class=CLASSES[predicted], count=count,
                                 row_percent=100 * count / denominator if denominator else 0, n_test=len(group)))
    return pd.DataFrame(rows)


def development_shap(model):
    if model["audit"]["method"] == "xgboost":
        raise ValueError("These ordinal-score SHAP plots use OGBoost models.")
    data = model["development_data"]
    encoded = model["transform_features"](model["preprocessor"], data, model["covariates"])
    analyte = model["audit"]["analyte"]
    # Use the original SHAP aggregation and every development observation.
    results = model["compute_shap"](
        {analyte: model["model"]}, {analyte: encoded}, {analyte: data}, {analyte: encoded},
        model["preprocessor"].get_feature_names_out(model["covariates"]), model["covariates"],
        eval_size_per_task=0, seed=model["audit"]["seed"], evaluation_split="development",
    )
    if results is None:
        raise RuntimeError("SHAP could not be computed. Check the model environment.")
    return results
