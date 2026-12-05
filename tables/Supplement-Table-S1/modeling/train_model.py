"""Train one analyte model and return its preprocessing and data partitions."""

import argparse
import importlib
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CLASS_NAMES = ("Low", "Medium", "High")
COST_MATRICES = {
    "Lower": [[0, 1, 1], [19.5714285714, 0, 1], [116.4021164021, 19.5714285714, 0]],
    "Upper": [[0, 1, 1], [29.5714285714, 0, 1], [185.1851851852, 29.5714285714, 0]],
}
PENALTIES = {
    "Lower": [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10],
    "Upper": [0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05],
}


def load_fitting_code():
    os.environ.update(PFAS_LIGHT_IMPORT="1", PFAS_PRESERVE_MISSING_DL="1", PFAS_EXCLUDE_DISCHARGE="1")
    sys.path.insert(0, str(HERE / "models"))
    return importlib.import_module("ordinal_models")


def train_model(data, analyte, model="cost_ogboost", anchor="Lower", predictors=None,
              mrl=3, benchmark=False, seed=2026):
    """Use the original tuning/refit functions on a prepared long-format DataFrame."""
    if model not in ("ogboost", "cost_ogboost", "xgboost"):
        raise ValueError("Choose ogboost, cost_ogboost, or xgboost.")
    if (benchmark or mrl != 3) and predictors is None:
        raise ValueError("Benchmark and 2xMRL fits need an explicit predictor list.")
    if benchmark and model != "cost_ogboost":
        raise ValueError("Use cost-sensitive OGBoost for the noise benchmark.")
    predictor_file = Path(predictors) if predictors else HERE / f"config/3MRL/{anchor}/{analyte}.txt"
    names = predictor_file.read_text().splitlines()
    if not names or "dist_discharge" in names or any(name.startswith("random_noise_") for name in names):
        raise ValueError("Supply substantive predictors without discharge distance or noise controls.")

    fitting = load_fitting_code()
    fitting.set_seed(seed)
    covariates = fitting.get_model_covariates(
        drop_lon_lat=True, distance_source_features=True, soil_geochemistry=True,
        model_covariate_allowlist=fitting.load_model_covariate_allowlist(predictor_file),
        include_random_noise_controls_with_allowlist=benchmark,
    )
    required = {"compound", "detect", "result_most_recent", "DL_most_recent",
                "MonitoringLocationIdentifier", "lon", "lat", *covariates}
    if required - set(data.columns):
        raise ValueError(f"Prepared modeling data are missing fields: {sorted(required - set(data.columns))}")
    prepared = fitting.prepare_dataframe(data, model_covariates=covariates)
    classified, thresholds = fitting.prepare_multiclass_target_dataframe(prepared, [analyte], mrl_multiplier=mrl)
    development, test, split_checks = fitting.split_development_test_within_task(
        classified, seed=seed, development_prop=0.8, test_prop=0.2,
    )
    fitting.validate_development_test_split(development, test)
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)

    # These seeds and tuning options match the original single-analyte jobs.
    fit_seed = seed + 10000 if model == "cost_ogboost" else seed
    costs = np.asarray(COST_MATRICES[anchor]) if model == "cost_ogboost" else None
    if model == "xgboost":
        tuning = fitting.tune_xgboost_within_development(
            development, covariates, seed=fit_seed, n_folds=5, class_weight_exponents=weights,
        )
    else:
        options = dict(seed=fit_seed, n_folds=5, class_weight_exponents=weights, link_functions=["cauchit"])
        if costs is not None:
            options.update(cost_matrix=costs, cost_lambdas=PENALTIES[anchor],
                           cost_selection_rule="elevated_capture_followup", max_followup_fraction=0.40)
        tuning = fitting.tune_ogboost_within_development(development, covariates, **options)
    if tuning is None:
        raise RuntimeError("The requested model library is unavailable; no model was fitted.")

    refit_options = dict(
        selected_params=tuning["selected_params"],
        selected_class_weight_exponent=tuning["selected_class_weight_exponent"], seed=fit_seed,
    )
    if model == "xgboost":
        fitted = fitting.refit_xgboost_on_full_development(development, covariates, **refit_options)
        refit_checks = fitting.validate_full_development_xgboost_refit(fitted, len(development))
    else:
        fitted = fitting.refit_ogboost_on_development(
            development, covariates, selected_cost_lambda=tuning["selected_cost_lambda"],
            cost_matrix=costs, preprocessor=None, **refit_options,
        )
        refit_checks = fitting.validate_full_development_refit(fitted, len(development))

    numeric, categorical = fitting.infer_feature_types(development, covariates)
    categorical_data = fitting.prepare_preprocessor_features(development, covariates, categorical)
    return {
        "format": "pfas-model-v1",
        "model": fitted["model"], "preprocessor": fitted["preprocessor"],
        "covariates": covariates, "class_names": CLASS_NAMES,
        "transform_features": fitting.transform_features,
        "normalize_probabilities": fitting.normalize_multiclass_probabilities,
        "compute_shap": fitting.compute_ogboost_decision_shap_importance,
        "development_data": development, "test_data": test,
        "tuning": tuning, "thresholds": thresholds,
        "audit": {
            "analyte": analyte, "method": model, "anchor": anchor, "mrl_multiplier": mrl,
            "seed": seed, "fit_seed": fit_seed, "benchmark": benchmark,
            "n_development": len(development), "n_test": len(test),
            "n_final_refit": fitted["n_final_refit"], "split_checks": split_checks,
            "refit_checks": refit_checks,
            "numeric_ranges": {name: [float(development[name].min()), float(development[name].max())] for name in numeric},
            "categorical_levels": {name: sorted(categorical_data[name].unique().tolist()) for name in categorical},
        },
    }


def save_model(model_object, path):
    import cloudpickle

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new model filename: {path}")
    cloudpickle.register_pickle_by_value(load_fitting_code())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        cloudpickle.dump(model_object, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared well_data.gpkg")
    parser.add_argument("--analyte", choices=["PFOA", "PFOS", "PFBA", "PFPeA"], required=True)
    parser.add_argument("--model", choices=["ogboost", "cost_ogboost", "xgboost"], default="cost_ogboost")
    parser.add_argument("--anchor", choices=["Lower", "Upper"], default="Lower")
    parser.add_argument("--predictors", type=Path)
    parser.add_argument("--mrl", type=int, choices=[2, 3], default=3)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New fitted-model .pkl file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The model output already exists; choose a new filename.")
    if not args.data.is_file():
        parser.error(f"Input GeoPackage not found: {args.data}")
    data = load_fitting_code().load_gpkg(str(args.data))
    fitted = train_model(data, args.analyte, args.model, args.anchor,
                       args.predictors, args.mrl, args.benchmark)
    save_model(fitted, args.output)
    print(f"Saved {args.analyte} {args.model}: {fitted['audit']['n_final_refit']} development wells.")


if __name__ == "__main__":
    main()
