"""Predict Low, Medium, and High probabilities on a prepared covariate grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ("low", "medium", "high")
CELLS_PER_CHUNK = 100000
DISTANCE_CAP_METERS = 50000


def predict_probabilities(model_bundle, grid_covariates):
    predictors = model_bundle["covariates"]
    grid_covariates = grid_covariates.copy()
    missing_predictors = set(predictors) - set(grid_covariates.columns)
    if missing_predictors:
        raise ValueError(f"Missing grid predictors: {sorted(missing_predictors)}")

    # Apply the same distance cap used to prepare the training data.
    for predictor in predictors:
        if predictor.startswith("dist_") and predictor != "dist_naics_collapsed":
            grid_covariates[predictor] = grid_covariates[predictor].clip(upper=DISTANCE_CAP_METERS)

    valid_cells = np.ones(len(grid_covariates), dtype=bool)
    for predictor in model_bundle["audit"]["numeric_ranges"]:
        valid_cells &= np.isfinite(grid_covariates[predictor])
    for predictor, known_levels in model_bundle["audit"]["categorical_levels"].items():
        valid_cells &= grid_covariates[predictor].isin(known_levels)

    # Leave cells with missing values or unseen categories blank on the map.
    probabilities = np.full((len(grid_covariates), 3), np.nan)
    if valid_cells.any():
        encoded_covariates = model_bundle["transform_features"](
            model_bundle["preprocessor"], grid_covariates.loc[valid_cells], predictors
        )
        probabilities[valid_cells] = model_bundle["normalize_probabilities"](
            model_bundle["model"].predict_proba(encoded_covariates)
        )

    valid_probabilities = probabilities[valid_cells]
    within_bounds = ((valid_probabilities >= 0) & (valid_probabilities <= 1)).all()
    sum_to_one = np.allclose(valid_probabilities.sum(axis=1), 1, atol=2e-7, rtol=0)
    if not within_bounds or not sum_to_one:
        raise ValueError("Predicted class probabilities are invalid.")
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Saved model object")
    parser.add_argument("--grid", type=Path, required=True, help="Directory containing the prepared grid chunks")
    parser.add_argument("--output", type=Path, required=True, help="New directory for probability chunks")
    args = parser.parse_args()
    import cloudpickle

    if args.output.exists():
        parser.error("Output directory already exists; choose a new path.")

    # Pickle files can execute code. Load only a model exported by our workflow.
    with args.bundle.open("rb") as model_file:
        model_bundle = cloudpickle.load(model_file)
    new_model = (model_bundle.get("format") == "pfas-model-v1"
                 and tuple(model_bundle.get("class_names", ())) == ("Low", "Medium", "High")
                 and model_bundle["audit"]["n_final_refit"] == model_bundle["audit"]["n_development"])
    if not new_model and not model_bundle.get("inference_only_cost_sensitive_fit_unchanged"):
        parser.error("Expected a full-development fitted model or a verified inference bundle.")

    grid_manifest = json.loads((args.grid / "manifest.json").read_text())
    chunk_paths = sorted(args.grid.glob("chunk_*.npz"))
    number_of_chunks = (grid_manifest["n_cells"] + CELLS_PER_CHUNK - 1) // CELLS_PER_CHUNK
    expected_chunks = [f"chunk_{index:03d}.npz" for index in range(number_of_chunks)]
    if [path.name for path in chunk_paths] != expected_chunks:
        parser.error("Grid chunk sequence is incomplete.")

    args.output.mkdir(parents=True)
    total_cells = 0
    predicted_cells = 0
    previous_cell_id = None
    for chunk_path in chunk_paths:
        with np.load(chunk_path, allow_pickle=False) as chunk:
            cell_ids = chunk["fid"]
            if not len(cell_ids) or not (np.diff(cell_ids) > 0).all():
                raise ValueError("Grid identifiers must be unique and sorted within chunks.")
            if previous_cell_id is not None and cell_ids[0] <= previous_cell_id:
                raise ValueError("Grid chunks overlap or are out of order.")
            previous_cell_id = cell_ids[-1]
            if not np.isfinite(chunk["x"]).all() or not np.isfinite(chunk["y"]).all():
                raise ValueError("Grid coordinates must be finite.")

            grid_covariates = pd.DataFrame(chunk["numeric"], columns=grid_manifest["numeric"])
            for column_index, predictor in enumerate(grid_manifest["categorical"]):
                grid_covariates[predictor] = chunk["categorical"][:, column_index]
            probabilities = predict_probabilities(model_bundle, grid_covariates)
            valid_cells = np.isfinite(probabilities).all(axis=1)

            predictions = {name: chunk[name] for name in ("fid", "cell_id", "x", "y")}
            for class_index, class_name in enumerate(CLASS_NAMES):
                predictions[f"prob_{class_name}"] = probabilities[:, class_index].astype("float32")
            predictions["prob_medium_high"] = probabilities[:, 1:].sum(axis=1).astype("float32")
            np.savez_compressed(args.output / chunk_path.name, **predictions)
            total_cells += len(grid_covariates)
            predicted_cells += int(valid_cells.sum())

    if total_cells != grid_manifest["n_cells"]:
        raise ValueError(
            f"Incomplete grid: {total_cells} of {grid_manifest['n_cells']} cells."
        )
    prediction_summary = {
        "total_cells": total_cells,
        "predicted_cells": predicted_cells,
        "masked_cells": total_cells - predicted_cells,
        "no_spatial_smoothing": True,
        "model_refitted": False,
    }
    (args.output / "prediction_audit.json").write_text(json.dumps(prediction_summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
