"""PFBA and PFPeA confusion matrices."""

import argparse
from pathlib import Path
import subprocess
import sys

FOLDER = Path(__file__).resolve().parent
FIGURE = "Supplement-Figure-S3"
ANALYTES = ['PFBA', 'PFPeA']
sys.path.insert(0, str(FOLDER / "modeling"))
sys.path.insert(0, str(FOLDER / "plotting"))
from model_predictions import read_models, matched_test_predictions, confusion_counts
from reproduce_saved_figure import reproduce_saved_figure, add_analyte_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, help="Saved model objects")
    parser.add_argument("--output", type=Path, default=FOLDER / "results")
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
        reproduce_saved_figure(FOLDER, output, analytes=args.analytes)
        return
    models = read_models(args.models, analytes, ["ogboost", "cost_ogboost"])
    predictions = matched_test_predictions(models)
    output.mkdir(parents=True)
    counts = output / "confusion_counts.csv"
    confusion_counts(predictions).to_csv(counts, index=False)
    subprocess.run([
        "Rscript", str(FOLDER / "plotting/plot_confusion_matrices.R"),
        str(counts), str(output / FIGURE), *analytes,
    ], cwd=project, check=True)
    print(f"Figure saved in {output}")


if __name__ == "__main__":
    main()
