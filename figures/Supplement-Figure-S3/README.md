# PFBA and PFPeA concentration-category prediction

For PFBA and PFPeA, we compare ordinary and cost-sensitive OGBoost using
matched held-out test wells and the same retained predictors. The
confusion matrices show class-specific recall and misclassification
patterns, including elevated concentrations classified as Low.
Both models use the 3xMRL outcome, and cost-sensitive OGBoost uses the
manuscript's lower-anchor cost matrix.

## Data inputs

Rows represent true classes and columns represent predicted classes, both
ordered Low, Medium, High. Cells give counts and percentages within each
true class; diagonal percentages are class-specific recall.
Low is at or below the method reporting limit (MRL), Medium is above the
MRL and at or below three
times the MRL, and High is above three times the MRL.

Included plotting inputs: `input/Supplement-Figure-S3.csv`.

To retrain, use `well_data.gpkg` and the predictor lists for each analyte
and cost anchor in `modeling/config/3MRL/{Lower,Upper}/{PFOA,PFOS,PFBA,PFPeA}.txt`.
Distance to discharge sources is excluded.

The well file contains `compound`, `MonitoringLocationIdentifier`,
`detect`, `result_most_recent`, `DL_most_recent`, `lon`, `lat`,
and the retained predictors. Concentrations and source-reported analytical
limits are in ng/L. These fields determine sample eligibility and the
concentration category; analytical limits are excluded as predictors.
Saved `.pkl` objects contain the model, preprocessing, predictor names,
development/test partitions, and tuning results.

Data DOI:
[Zenodo, doi:10.5281/zenodo.24852283](https://doi.org/10.5281/zenodo.24852283).
See the root README for deposit availability.

## Reproduce the figure

Select `PFPeA`, `PFBA`, `PFOA`, or `PFOS` with `--analytes`, in the
desired plot order. Omit the option to reproduce the manuscript figure.

```sh
python figure_s3.py --analytes PFBA --output results-pfba
```

For several compounds, use, for example, `--analytes PFPeA PFBA PFOA PFOS`.
When using `--models`, supply only the model objects for the selected
analytes, including both ordinary and cost-sensitive OGBoost.

Draw the matrices from the included class counts:

```sh
python figure_s3.py
```

## Retrain the models

Run these commands from this folder after installing
`modeling/requirements.in` and the software listed in the root README.

```sh
python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFBA --model ogboost --anchor Lower \
  --output /path/to/models/PFBA_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFBA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFBA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFPeA --model ogboost --anchor Lower \
  --output /path/to/models/PFPeA_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFPeA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFPeA_cost_ogboost_Lower.pkl
```

Training holds out 20% of wells for testing, tunes by five-fold stratified
cross-validation within the 80% development set, and refits the selected
configuration on all development wells. Each command saves a model object.

The two methods use the same retained predictors and test wells for each
analyte. Each well is assigned to the class with the largest fitted probability;
the cost matrix enters cost-sensitive training.

Generate the figure from the trained models:

```sh
python figure_s3.py --models \
  /path/to/models/PFBA_ogboost_Lower.pkl \
  /path/to/models/PFBA_cost_ogboost_Lower.pkl \
  /path/to/models/PFPeA_ogboost_Lower.pkl \
  /path/to/models/PFPeA_cost_ogboost_Lower.pkl \
  --output results
```

## Output files

The script writes `Supplement-Figure-S3.pdf` and `Supplement-Figure-S3.png` to a new
`results/` directory. Use `--output` to choose a different, unused directory.
The figure script calls the R plotting functions and LaTeX templates in
`plotting/` automatically.
