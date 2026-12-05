# Environmental predictor contributions for PFBA and PFPeA

SHAP values describe how environmental predictors contribute to PFBA and
PFPeA concentration-category predictions from cost-sensitive OGBoost.
We rank predictors by mean absolute SHAP values over the full 80%
development dataset and show the ten leading predictors for each analyte.
As in Main Figure 4, the models use the 3xMRL definition and the
manuscript's lower-anchor cost matrix.

## Data inputs

SHAP values describe contributions to the fitted ordinal score, with
positive values moving the score toward higher concentration categories.
For categorical predictors, importance is the sum of mean absolute SHAP
values across encoded levels. The plotted contribution is the sum of their
signed SHAP values within each well.

Included plotting inputs: `input/SHAP-summary.pdf`, `input/Supplement-Figure-S4-rankings.csv`.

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
python figure_s4.py --analytes PFPeA --output results-pfpea
```

For several compounds, use, for example, `--analytes PFPeA PFBA PFOA PFOS`.
When using `--models`, supply only the model objects for the selected
analytes.

Use the included SHAP panel and rankings to reproduce the saved figure:

```sh
python figure_s4.py
```

## Retrain the models

Run these commands from this folder after installing
`modeling/requirements.in` and the software listed in the root README.

```sh
python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFBA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFBA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFPeA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFPeA_cost_ogboost_Lower.pkl
```

Training holds out 20% of wells for testing, tunes by five-fold stratified
cross-validation within the 80% development set, and refits the selected
configuration on all development wells. Each command saves a model object.

Calculate SHAP over all development wells and draw the figure:

```sh
python figure_s4.py --models \
  /path/to/models/PFBA_cost_ogboost_Lower.pkl \
  /path/to/models/PFPeA_cost_ogboost_Lower.pkl \
  --output results
```

## Output files

The script writes `Supplement-Figure-S4.pdf` and `Supplement-Figure-S4.png` to a new
`results/` directory. Use `--output` to choose a different, unused directory.
Model-based output also contains the calculated SHAP values and predictor-importance summaries.
The figure script calls the R plotting functions and LaTeX templates in
`plotting/` automatically.
