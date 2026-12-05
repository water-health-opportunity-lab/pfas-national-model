"""PFOA and PFOS probability surfaces."""

import argparse
from pathlib import Path
import subprocess
import sys

FOLDER = Path(__file__).resolve().parent
FIGURE = "Main-Figure-5"
ANALYTES = ['PFOA', 'PFOS']
sys.path.insert(0, str(FOLDER / "modeling"))
sys.path.insert(0, str(FOLDER / "plotting"))
from model_predictions import read_models
from reproduce_saved_figure import reproduce_saved_figure, add_analyte_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, help="Saved model objects")
    parser.add_argument("--output", type=Path, default=FOLDER / "results")
    parser.add_argument("--grid", type=Path, help="Prepared covariate-grid directory")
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
        if args.grid is not None:
            parser.error("Supply --models when predicting on a new grid.")
        reproduce_saved_figure(FOLDER, output, analytes=args.analytes)
        return
    if args.grid is None:
        parser.error("Supply --grid with the prepared covariate grid.")
    from color_probability_grid import color_probability_grid

    models = read_models(args.models, analytes, ["cost_ogboost"])
    output.mkdir(parents=True)
    for path, model in zip(args.models, models):
        analyte = model["audit"]["analyte"]
        probabilities = output / f"{analyte}_probabilities"
        subprocess.run([
            sys.executable, str(FOLDER / "modeling/predict_grid_probabilities.py"),
            "--bundle", str(path.resolve()), "--grid", str(args.grid.resolve()),
            "--output", str(probabilities),
        ], cwd=project, check=True)
        color_probability_grid(probabilities, args.grid / "manifest.json", output, analyte)
    subprocess.run([
        "Rscript", str(FOLDER / "plotting/plot_surfaces.R"),
        str(output), FIGURE, *analytes,
    ], cwd=project, check=True)
    print(f"Figure saved in {output}")


if __name__ == "__main__":
    main()
