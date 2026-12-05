"""Reproduce Table S1 from saved predictor lists or trained model objects."""

import argparse
import csv
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "modeling"))
from model_predictions import read_model
sys.path.insert(0, str(FOLDER / "formatting"))
from format_predictor_table import format_predictor_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, help="Trained model objects; omit to use the saved predictor lists")
    parser.add_argument("--output", type=Path, default=FOLDER / "results", help="New output directory (default: results/)")
    parser.add_argument("--analytes", nargs="+", choices=("PFPeA", "PFBA", "PFOA", "PFOS"),
                        default=["PFOA", "PFOS", "PFBA", "PFPeA"], help="Analytes to include, in column order")
    args = parser.parse_args()
    if len(set(args.analytes)) != len(args.analytes):
        parser.error("List each analyte only once.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    output = args.output.resolve()
    if not args.models:
        output.mkdir(parents=True)
        format_predictor_table(FOLDER / "input/Supplement-Table-S1.csv", FOLDER / "modeling/config/3MRL", output, args.analytes)
        return
    models = [read_model(path) for path in args.models]
    expected = {(analyte, anchor) for analyte in args.analytes for anchor in ("Lower", "Upper")}
    received = [(model["audit"]["analyte"], model["audit"]["anchor"]) for model in models]
    if len(received) != len(expected) or set(received) != expected:
        parser.error("Supply one lower- and one upper-anchor model for each selected analyte.")
    if any(model["audit"]["method"] != "cost_ogboost" or model["audit"]["mrl_multiplier"] != 3
           or model["audit"]["benchmark"] for model in models):
        parser.error("Table S1 uses final cost-sensitive 3xMRL models without noise controls.")
    with (FOLDER / "input/Supplement-Table-S1.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        fields, definitions = reader.fieldnames, list(reader)
    selected = set().union(*(set(model["covariates"]) for model in models))
    if selected - {row["variable"] for row in definitions}:
        parser.error("Add definitions for new predictors before making the table.")
    output.mkdir(parents=True)
    rows = [row.copy() for row in definitions if row["variable"] in selected]
    for model in models:
        analyte, anchor = model["audit"]["analyte"], model["audit"]["anchor"]
        names = model["covariates"]
        predictor_file = output / f"modeling/config/3MRL/{anchor}/{analyte}.txt"
        predictor_file.parent.mkdir(parents=True, exist_ok=True)
        predictor_file.write_text("\n".join(names) + "\n")
        for row in rows:
            row[f"{analyte} {anchor}"] = "TRUE" if row["variable"] in names else "FALSE"
    with (output / "Supplement-Table-S1.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    format_predictor_table(output / "Supplement-Table-S1.csv", output / "modeling/config/3MRL", output, args.analytes)


if __name__ == "__main__":
    main()
