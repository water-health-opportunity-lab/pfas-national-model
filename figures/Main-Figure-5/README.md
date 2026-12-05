# National probabilities of elevated PFOA and PFOS concentrations

We apply the fitted cost-sensitive OGBoost models to environmental
covariates on a 1 km grid across the contiguous United States. The maps
show the combined probability of Medium and High PFOA and PFOS
concentrations, corresponding to concentrations above the compound-specific
MRL. The models use the full 80% development dataset, the 3xMRL definition,
and the manuscript's lower-anchor cost matrix.

## Data inputs

The saved model and preprocessing are applied to grid covariates,
including revised well-depth values. Medium + High is the sum of the two
class probabilities and corresponds to a concentration above the
compound-specific method reporting limit (MRL).

Included plotting inputs: `input/Main-Figure-5_ras1.png`, `input/Main-Figure-5_ras2.png`, `input/PFOA_medium_high.png`, `input/PFOS_medium_high.png`, `input/grid_manifest.json`, `input/palette.json`, `input/state_boundaries_5070.json`.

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

For grid prediction, extract `prediction_grid.zip` to obtain
`prediction_grid/`, containing `manifest.json` and numbered `.npz`
files with cell identifiers, coordinates, and covariates. The grid uses
1 km cells in EPSG:5070 and includes the revised well-depth values.

## Reproduce the figure

Select `PFPeA`, `PFBA`, `PFOA`, or `PFOS` with `--analytes`, in the
desired plot order. Omit the option to reproduce the manuscript figure.

```sh
python figure_5.py --analytes PFOS --output results-pfos
```

For several compounds, use, for example, `--analytes PFPeA PFBA PFOA PFOS`.
When using `--models`, supply only the model objects for the selected
analytes.

The included map images cover PFOA and PFOS. To render PFBA or PFPeA with
this script, supply its cost-sensitive model with `--models` and the
covariate grid with `--grid`.

Use the included map images or source panels:

```sh
python figure_5.py
```

## Retrain the models

Run these commands from this folder after installing
`modeling/requirements.in` and the software listed in the root README.

```sh
python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOA --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOA_cost_ogboost_Lower.pkl

python modeling/train_model.py --data /path/to/well_data.gpkg \
  --analyte PFOS --model cost_ogboost --anchor Lower \
  --output /path/to/models/PFOS_cost_ogboost_Lower.pkl
```

Training holds out 20% of wells for testing, tunes by five-fold stratified
cross-validation within the 80% development set, and refits the selected
configuration on all development wells. Each command saves a model object.

Predict grid probabilities using the saved preprocessing and model, then
draw the maps. Full-resolution probabilities are stored in chunks, with
smaller images for plotting. Cells with missing numeric values or unseen
categorical levels are masked. The maps display cell-level model probabilities.

```sh
python figure_5.py --models \
  /path/to/models/PFOA_cost_ogboost_Lower.pkl \
  /path/to/models/PFOS_cost_ogboost_Lower.pkl \
  --output results --grid /path/to/prediction_grid
```

## Output files

The script writes `Main-Figure-5.pdf` and `Main-Figure-5.png` to a new
`results/` directory. Use `--output` to choose a different, unused directory.
Model-based output also retains cell-level probabilities and the images used to draw the maps.
The figure script calls the R plotting functions and LaTeX templates in
`plotting/` automatically.
