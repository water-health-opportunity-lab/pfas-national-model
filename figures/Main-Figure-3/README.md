# Geographic distribution of PFOA and PFOS screening losses

The regional maps compare screening losses from ordinary and cost-sensitive
OGBoost at held-out PFOA and PFOS wells under the 3xMRL definition. Each
well's loss is the entry in the manuscript's lower-anchor dollar cost
matrix for its true and predicted classes. Mapping these losses shows
where costly misclassifications occur.

## Data inputs

The two regions cover Delaware and Mississippi with surrounding states.
Point color and size represent the assigned loss; correct predictions have
zero loss. Regional summaries give the arithmetic mean loss, number of test
wells, and High-to-Low error count for each analyte and method. Both methods
use matched test wells and the same retained predictors.

Included plotting inputs: `input/Main-Figure-3-summary.csv`, `input/regions.json`, `input/state_boundaries_5070.json`.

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

Reproduction from saved predictions also requires
`matched_test_losses.csv`, supplied separately. It contains `well_id`,
`analyte`, `method`, `true_class`, `predicted_class`, `loss`,
`x`, and `y`, with coordinates in EPSG:5070.
`input/regions.json` defines the two map windows;
`input/state_boundaries_5070.json` supplies their geographic context.
The model-based command below generates the matched predictions directly.

## Reproduce the figure

Select `PFPeA`, `PFBA`, `PFOA`, or `PFOS` with `--analytes`, in the
desired plot order. Omit the option to reproduce the manuscript figure.

```sh
python figure_3.py --analytes PFPeA --predictions /path/to/matched_test_losses.csv --output results-pfpea
```

For several compounds, use, for example, `--analytes PFPeA PFBA PFOA PFOS`.
When using `--models`, supply only the model objects for the selected
analytes, including both ordinary and cost-sensitive OGBoost.

The predictions CSV must contain both methods for every selected analyte
in the mapped regions.

Supply the saved test-well predictions to redraw the two regional maps:

```sh
python figure_3.py --predictions /path/to/matched_test_losses.csv
```

## Retrain the models

Run these commands from this folder after installing
`modeling/requirements.in` and the software listed in the root README.

```sh
python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOA --model ogboost --anchor Lower \
  --output /path/to/models/PFOA_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOS --model ogboost --anchor Lower \
  --output /path/to/models/PFOS_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOS --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOS_cost_ogboost_Lower.pkl
```

Training holds out 20% of wells for testing, tunes by five-fold stratified
cross-validation within the 80% development set, and refits the selected
configuration on all development wells. Each command saves a model object.

The two methods use the same retained predictors and test wells for each
analyte. Each well is assigned to the class with the largest fitted
probability. The cost matrix enters cost-sensitive training and the
subsequent loss calculation.

Generate the figure from the trained models:

```sh
python figure_3.py --models \
  /path/to/models/PFOA_ogboost_Lower.pkl \
  /path/to/models/PFOA_cost_ogboost_Lower.pkl \
  /path/to/models/PFOS_ogboost_Lower.pkl \
  /path/to/models/PFOS_cost_ogboost_Lower.pkl \
  --output results
```

## Output files

The script writes `Main-Figure-3.pdf` and `Main-Figure-3.png` to a new
`results/` directory. Use `--output` to choose a different, unused directory.
The script also writes regional loss summaries and,
in model-based mode, the matched test-well prediction CSV.
The figure script calls the R plotting functions and LaTeX templates in
`plotting/` automatically.
