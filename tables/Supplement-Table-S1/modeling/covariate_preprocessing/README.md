# Environmental covariates for wells and national prediction

We link sampled wells to hydrogeologic and soil conditions, land use,
well characteristics, and potential PFAS sources. The scripts also prepare
environmental covariates on a 1 km grid across the contiguous United States,
where the fitted models generate predicted class probabilities.

## Covariate extraction and prediction grid

| Script | Purpose |
| --- | --- |
| `extract_well_covariates.R` | Combines raster and polygon attributes at well locations with interpolated soil-geochemistry measurements and distances to potential PFAS sources. Selected numeric fields are median-imputed before saving `wells_covars_physical_source_updated.gpkg`. |
| `create_prediction_grid.R` | Constructs 1 km grid-center points within the contiguous United States in EPSG:5070, with cell identifiers saved in `nonextracted_CONUS_grid.geojson`. |
| `extract_grid_covariates.R` | Combines covariate extraction and soil-geochemistry interpolation at grid points. Missing continuous values are imputed using the median of five nearby observed cells; categorical values use majority vote, with ties resolved by proximity. |
| `calculate_source_distances.R` | Adds nearest-source distances in EPSG:5070 to the physical grid in `conus_map_predictors.gpkg`, capping distances at 50,000 m. Inventories include federal sites, Superfund sites, spills, airports, treatment facilities, and industrial categories. |

## Well data and predictor screening

`prepare_well_data.R` reshapes the merged well GeoPackage into
analyte-specific long-format records and prepares covariates, capping
selected source distances at 50,000 m. Detected concentrations are retained
regardless of the reported analytical limit. Nondetections are retained
when that limit is known and does not exceed the compound-specific method
reporting limit (MRL), allowing assignment to Low. The script saves
pre-VIF well data and class summaries.

`screen_model_covariates.R` specifies the prepared-data paths, excludes
distance to discharge sources, and invokes `screen_covariates_by_vif.R`.
Following the decisions in `Soil_geochemistry_predictors_triage_AKT.xlsx`,
the latter removes constant, duplicate, and linearly dependent continuous
predictors. It then repeatedly removes the predictor with the largest
variance inflation factor (VIF) until all remaining VIFs are at most 10.
Precipitation and the categorical predictors (aquifer lithology, drainage
class, and rock lithology) are retained outside this screen.

Source and target datasets are screened separately. The continuous
predictors retained in both are combined with the categorical predictors
and saved as GeoPackages and predictor lists, with VIF summaries.
## SHAP-based predictor selection

Final training uses the included retained-predictor lists. To repeat the
SHAP screen, run `modeling/train_model.py` from the figure or table folder
with the complete post-VIF list supplied through `--predictors`, the
`--benchmark` option, and `--model cost_ogboost`. Select the compound
with `--analyte` and the cost anchor with `--anchor`. Benchmark training
adds five independent standard-normal noise variables.

Use `read_model` and `development_shap` in
`modeling/model_predictions.py` to calculate ordinal-score SHAP values
over all development wells. Save the returned `aggregated_task` table
as a CSV, then pass it and a new predictor-list filename to
`modeling/select_predictors.py`:

```sh
python modeling/select_predictors.py /path/to/development_shap.csv /path/to/retained_predictors.txt
```

Retain a substantive predictor only when its mean absolute SHAP importance
exceeds the largest importance among the five noise variables. Repeat
this screen for each analyte and cost anchor. Train the final models with
the retained list supplied through `--predictors` and omit `--benchmark`
to exclude noise controls.

## Model inputs

The scripts specify the source paths and geochemistry workbook. Training
uses the prepared target-well data in `well_data.gpkg`; national
prediction uses `prediction_grid/`. Lists in
`../config/3MRL/{Lower,Upper}/{analyte}.txt` identify the final predictors
for each analyte and cost anchor.
