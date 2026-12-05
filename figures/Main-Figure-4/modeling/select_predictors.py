"""Keep predictors with SHAP importance above all five random-noise controls."""

import argparse
import csv
import math
from pathlib import Path

NOISE_PREDICTORS = {f"random_noise_{index}" for index in range(1, 6)}


def select_predictors(rows):
    predictor_names = [row["feature"] for row in rows]
    if len(predictor_names) != len(set(predictor_names)) or not NOISE_PREDICTORS.issubset(predictor_names):
        raise ValueError("Require unique predictors and all five noise controls.")
    if len({row["compound"] for row in rows}) != 1:
        raise ValueError("Screen each analyte and fitted configuration separately.")
    # Calculate screening importances over all development wells.
    for row in rows:
        importance = float(row["mean_abs_shap"])
        if not math.isfinite(importance) or importance < 0:
            raise ValueError("Invalid mean absolute SHAP importance.")
        if row.get("shap_evaluation_split") not in ("development", "training"):
            raise ValueError("Importance must be evaluated on development/training data.")
        if int(row["shap_evaluation_n"]) != int(row["shap_evaluation_pool_n"]):
            raise ValueError("Subsampled SHAP values are not accepted.")
        if row.get("shap_evaluation_scope") != "all_development":
            raise ValueError("Expected all development wells.")
        if row.get("shap_computation_method") != "exact_additive_tree_shap":
            raise ValueError("Expected exact additive Tree SHAP.")
        additivity_error = float(row["shap_additivity_max_abs_error"])
        if not math.isfinite(additivity_error) or additivity_error > 1e-5:
            raise ValueError("SHAP additivity check did not pass.")
    noise_threshold = max(
        float(row["mean_abs_shap"]) for row in rows if row["feature"] in NOISE_PREDICTORS
    )
    retained_predictors = [
        row["feature"]
        for row in rows
        if row["feature"] not in NOISE_PREDICTORS and float(row["mean_abs_shap"]) > noise_threshold
    ]
    if not retained_predictors:
        raise ValueError("No substantive predictors exceeded the noise benchmark.")
    return noise_threshold, retained_predictors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shap_csv", type=Path, help="SHAP summary for one analyte and model configuration")
    parser.add_argument("output", type=Path, help="New text file for retained predictors")
    args = parser.parse_args()
    with args.shap_csv.open(newline="") as shap_file:
        noise_threshold, retained_predictors = select_predictors(list(csv.DictReader(shap_file)))
    if args.output.exists():
        parser.error("Output already exists; choose a new path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(retained_predictors) + "\n")
    print(f"Maximum noise importance: {noise_threshold:.8g}; retained predictors: {len(retained_predictors)}")


if __name__ == "__main__":
    main()
