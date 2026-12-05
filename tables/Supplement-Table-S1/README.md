# Environmental predictor definitions and model membership

The table defines the environmental predictors and identifies their
inclusion in each cost-sensitive OGBoost model for the four compounds and
two cost anchors. It includes all predictors retained in at least one
model after VIF and SHAP screening. All eight configurations use the
3xMRL outcome.

## Data inputs

Continuous candidates undergo VIF screening, with categorical variables
handled separately. A predictor is retained when its mean absolute SHAP value
over all development wells exceeds the largest importance among five
standard-normal noise controls in that analyte and cost configuration.
The noise controls are removed before final training.

Included table input: `input/Supplement-Table-S1.csv`.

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

## Reproduce the table

Select `PFPeA`, `PFBA`, `PFOA`, or `PFOS` with `--analytes`, in the
desired column order. Omit the option to reproduce the manuscript table.

```sh
python table_s1.py --analytes PFPeA --output results-pfpea
```

For several compounds, use, for example, `--analytes PFPeA PFBA PFOA PFOS`.
When using `--models`, supply only the model objects for the selected
analytes, including both cost anchors.

The included CSV supplies predictor names, definitions, types, and membership.
The script combines these definitions with the included predictor lists:

```sh
python table_s1.py
```

## Retrain the models

Run these commands from this folder after installing
`modeling/requirements.in` and the software listed in the root README.

```sh
python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOA --model cost_ogboost --anchor Upper \
  --output /path/to/models/PFOA_cost_ogboost_Upper.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOS --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOS_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOS --model cost_ogboost --anchor Upper \
  --output /path/to/models/PFOS_cost_ogboost_Upper.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFBA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFBA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFBA --model cost_ogboost --anchor Upper \
  --output /path/to/models/PFBA_cost_ogboost_Upper.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFPeA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFPeA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFPeA --model cost_ogboost --anchor Upper \
  --output /path/to/models/PFPeA_cost_ogboost_Upper.pkl
```

Training holds out 20% of wells for testing, tunes by five-fold stratified
cross-validation within the 80% development set, and refits the selected
configuration on all development wells. Each command saves a model object.

Read membership from the saved models and combine it with the predictor
definitions:

```sh
python table_s1.py --models \
  /path/to/models/PFOA_cost_ogboost_Lower.pkl \
  /path/to/models/PFOA_cost_ogboost_Upper.pkl \
  /path/to/models/PFOS_cost_ogboost_Lower.pkl \
  /path/to/models/PFOS_cost_ogboost_Upper.pkl \
  /path/to/models/PFBA_cost_ogboost_Lower.pkl \
  /path/to/models/PFBA_cost_ogboost_Upper.pkl \
  /path/to/models/PFPeA_cost_ogboost_Lower.pkl \
  /path/to/models/PFPeA_cost_ogboost_Upper.pkl \
  --output results
```

## Output files

The script writes `Supplement-Table-S1.pdf` and `Supplement-Table-S1.png` to a new
`results/` directory. Use `--output` to choose a different, unused directory.
The output includes the selected predictor-membership CSV; model-based
reproduction also writes lists derived from the saved models.
The script calls the formatting function and LaTeX templates in
`formatting/` automatically. The table uses `mathpazo`.
