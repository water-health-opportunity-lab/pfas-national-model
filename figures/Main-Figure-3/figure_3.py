"""PFOA and PFOS regional screening losses."""

import argparse
from pathlib import Path
import subprocess
import sys

FOLDER = Path(__file__).resolve().parent
FIGURE = "Main-Figure-3"
ANALYTES = ['PFOA', 'PFOS']
sys.path.insert(0, str(FOLDER / "modeling"))
sys.path.insert(0, str(FOLDER / "plotting"))
from model_predictions import read_models, matched_test_predictions
from reproduce_saved_figure import reproduce_saved_figure, add_analyte_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, help="Saved model objects")
    parser.add_argument("--output", type=Path, default=FOLDER / "results")
    parser.add_argument("--predictions", type=Path, help="Matched test-well predictions CSV")
    add_analyte_argument(parser)
    args = parser.parse_args()
    analytes = args.analytes or ANALYTES
    if len(set(analytes)) != len(analytes):
        parser.error("List each analyte only once.")
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory.")

    project = FOLDER.parents[1]
    if not args.models:
        reproduce_saved_figure(FOLDER, output, args.predictions, analytes=args.analytes)
        return
    if args.predictions is not None:
        parser.error("Choose either model objects or a predictions CSV.")
    from pyproj import Transformer

    models = read_models(args.models, analytes, ["ogboost", "cost_ogboost"])
    predictions = matched_test_predictions(models)
    projection = Transformer.from_crs(4326, 5070, always_xy=True)
    predictions["x"], predictions["y"] = projection.transform(
        predictions.lon.to_numpy(), predictions.lat.to_numpy()
    )
    output.mkdir(parents=True)
    locations = output / "matched_test_losses.csv"
    predictions.to_csv(locations, index=False)
    subprocess.run([
        "Rscript", str(FOLDER / "plotting/plot_screening_losses.R"),
        str(locations), str(output / FIGURE), *analytes,
    ], cwd=project, check=True)
    print(f"Figure saved in {output}")


if __name__ == "__main__":
    main()
