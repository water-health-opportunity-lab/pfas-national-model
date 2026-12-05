# Cost-Sensitive Prediction of PFAS Concentration Levels in U.S. Groundwater

Exposure to per- and polyfluoroalkyl substances (PFAS) through contaminated
drinking water is a public health concern, given the evidence linking
exposure to some PFAS with
[adverse health outcomes](https://www.epa.gov/pfas/our-current-understanding-human-health-and-environmental-risks-pfas).
Monitoring in public water systems has expanded through programs such as
the [Fifth Unregulated Contaminant Monitoring Rule (UCMR 5)](https://www.epa.gov/dwucmr/fifth-unregulated-contaminant-monitoring-rule).
Private domestic wells are outside federal drinking water regulation
under the [Safe Drinking Water Act](https://www.epa.gov/sdwa/overview-safe-drinking-water-act),
and PFAS concentrations in many remain unknown. Predicting groundwater
contamination can help identify wells that warrant confirmatory sampling
and support public health surveillance. Local investigations of PFAS
occurrence in U.S. waters date to the early 2000s
([Hansen et al., 2002](https://doi.org/10.1021/es010780r)),
but groundwater measurements remain spatially sparse
([Tokranov et al., 2024](https://pubs.usgs.gov/publication/70260109)).
Concentrations below analytical reporting limits are left-censored.
Spatial sparsity and censoring make continuous concentration prediction
challenging at the national scale.

We approach PFAS prediction as multiclass classification, defining three
ordered concentration categories (Low, Medium, and High) relative to
compound-specific method reporting limits (MRLs). We use
[ordinal gradient boosting (OGBoost; Sharabiani et al., 2025)](https://doi.org/10.48550/arXiv.2502.13456)
to account for this ordering while capturing nonlinear relationships and
interactions among environmental predictors. In environmental screening,
underclassification may delay the identification and remediation of
contaminated wells, whereas overclassification may incur unnecessary
testing costs. We therefore develop cost-sensitive OGBoost, incorporating
asymmetric misclassification costs informed by testing prices, treatment
reimbursement limits, and settlement-based household costs directly into
the ordinal boosting objective. We apply these methods to PFBA, PFPeA,
PFOA, and PFOS, comparing performance on held-out test wells, examining
environmental predictor contributions, and mapping predicted class
probabilities across the contiguous United States.

## Repository organization

Each figure or table folder has one reproduction script, with model
training and prediction functions in `modeling/` and R functions and
LaTeX templates in `plotting/` or `formatting/`.

```text
figures/Main-Figure-2/
  README.md
  modeling/
    train_model.py              # data -> trained model object
    model_predictions.py       # model -> predictions or SHAP values
    config/                    # retained predictor lists
    models/                    # fitting functions
  figure_2.py                   # model objects -> confusion matrices
  plotting/                     # R functions and LaTeX templates
  input/                        # plotting data and source panels
    Main-Figure-2.csv
  Main-Figure-2.pdf
  Main-Figure-2.png
```

Main Figures 2-5 and Supplementary Figures S1-S4 are under `figures/`.
Supplementary Table S1 is under `tables/`, with `table_s1.py` as its
entry point.

| Folder | Scientific content |
| --- | --- |
| [Main Figure 2](figures/Main-Figure-2/README.md) | Class-specific performance and underclassification of PFOA and PFOS by ordinary and cost-sensitive OGBoost |
| [Main Figure 3](figures/Main-Figure-3/README.md) | Geographic distribution of screening losses at held-out PFOA and PFOS wells |
| [Main Figure 4](figures/Main-Figure-4/README.md) | Environmental predictor contributions to PFOA and PFOS predictions |
| [Main Figure 5](figures/Main-Figure-5/README.md) | National probabilities of Medium or High PFOA and PFOS concentrations |
| [Figure S1](figures/Supplement-Figure-S1/README.md) | Geographic variation in PFBA concentration-category probabilities |
| [Figure S2](figures/Supplement-Figure-S2/README.md) | Geographic variation in PFPeA concentration-category probabilities |
| [Figure S3](figures/Supplement-Figure-S3/README.md) | Class-specific performance and underclassification of PFBA and PFPeA by ordinary and cost-sensitive OGBoost |
| [Figure S4](figures/Supplement-Figure-S4/README.md) | Environmental predictor contributions to PFBA and PFPeA predictions |
| [Table S1](tables/Supplement-Table-S1/README.md) | Definitions of retained predictors and membership in analyte- and cost-specific models |

The training code supports all three methods. The manuscript confusion
matrices and cost maps compare ordinary OGBoost with cost-sensitive OGBoost
under the manuscript's lower-anchor cost matrix.

## Data availability

Well observations combine Water Quality Portal (WQP) records with UCMR 5,
which monitored 29 PFAS in public water systems during 2023-2025.

Reserved data DOI:
[Zenodo, doi:10.5281/zenodo.24852283](https://doi.org/10.5281/zenodo.24852283).
The deposit is awaiting publication.

| File | Role |
| --- | --- |
| `well_data.gpkg` | Prepared well observations, concentration results, reporting limits, and environmental covariates for model training |
| `prediction_grid/` | National covariates on a 1 km grid, stored as `manifest.json` and numbered `.npz` files |
| `modeling/config/3MRL/{Lower,Upper}/{analyte}.txt` | Final predictor lists for each analyte and cost anchor, following VIF and SHAP screening |

Use `well_data.gpkg` for training and extract `prediction_grid.zip` to
obtain `prediction_grid/`. The data deposit also includes
`probability_surfaces.zip`, with GeoTIFF rasters and cell-level probabilities
for all four analytes under the manuscript cost matrix.
`predictor_definitions.csv` describes the predictors, and `README.txt`
documents the data formats. Each figure or table folder includes the
retained-predictor lists. Distance to discharge sources is excluded from
these model configurations.

## Model training and reproduction

The models use three ordered categories defined by each analyte's method
reporting limit (MRL):

| Category | Concentration |
| --- | --- |
| Low | At or below the MRL |
| Medium | Above the MRL and at or below three times the MRL |
| High | Above three times the MRL |

XGBoost is the nominal multiclass baseline. OGBoost and cost-sensitive OGBoost use an ordinal
likelihood, with a shared fitted score and ordered thresholds determining
the class probabilities.

Use `--analytes` to select `PFPeA`, `PFBA`, `PFOA`, or `PFOS` in the
desired output order. Omit it to reproduce the manuscript configuration.
For example, from `figures/Main-Figure-2/`:

```sh
python figure_2.py --analytes PFPeA --output results-pfpea
python figure_2.py --analytes PFPeA PFBA PFOA PFOS --output results-all
```

Saved confusion counts and SHAP panels cover all four analytes; available
map panels are listed in each map README. Other maps require model objects
and the prediction grid. With `--models`, supply only the objects for the
selected analytes. Training selects an analyte with `--analyte`.

Run a script without `--models` to use saved results, for example:

```sh
python figure_2.py
```

Table S1 uses its included CSV and predictor lists when `table_s1.py` is
run without `--models`. Figure 3 additionally requires
`--predictions /path/to/matched_test_losses.csv`, a separate file containing
test-well predictions and locations. The scripts write PDF and PNG outputs
to a new `results/` directory; use `--output` to choose another directory.

To regenerate results from newly trained models, follow the commands in
the corresponding README:

1. Run `modeling/train_model.py` with the well data, analyte, model, and
   predictor configuration. For each analyte, 20% of wells are held out for
   testing. Five-fold stratified cross-validation within the remaining 80%
   selects the tree hyperparameters, class-weight exponent, and, for
   cost-sensitive OGBoost, the penalty strength. The selected configuration
   is then refitted from scratch on all development wells.
2. The resulting `.pkl` object stores the model, preprocessing, predictor
   names, development/test partitions, and tuning results.
3. Pass the objects to the figure script or `table_s1.py` with `--models`.
   The script calculates predictions, SHAP values, or predictor membership
   and produces the figure or table. Surface figures also require
   `--grid /path/to/prediction_grid`.

Cost-sensitive fitting uses the dollar cost matrix divided by the testing
cost, while screening-loss maps use the corresponding dollar amounts. The
manuscript matrix assigns $350 to overclassification, $6,850 to
Medium-to-Low and High-to-Medium errors, and $11 million / 270
(approximately $40,741) to High-to-Low errors. The manuscript draws these
values from
[published testing prices](https://www.michigan.gov/pfasresponse/drinking-water/laboratories),
a [private-well treatment reimbursement program](https://www.merrimacknh.gov/sites/g/files/vyhlif3456/f/uploads/merrimack_private_well_owners_pfas_grant_reimbursement_program_final_5-8-2023.pdf),
and [reported Peshtigo settlement amounts and household counts](https://www.wpr.org/environment/peshtigo-residents-reach-17-5m-class-action-settlement-tyco-over-pfas-contamination).
These amounts define the penalties for screening errors. Ordinary OGBoost and XGBoost have no cost penalty. All three methods
assign the category with the largest fitted probability.

Final training uses the included retained-predictor lists. Covariate
preparation screens continuous predictors for collinearity using variance
inflation factors (VIFs); categorical predictors are retained separately.
To repeat the subsequent SHAP screen, supply the complete post-VIF list
with `--predictors` and `--benchmark` when training a cost-sensitive
OGBoost model. Five independent standard-normal noise variables serve as
benchmarks. Calculate SHAP over all development wells, then pass the aggregate CSV to
`modeling/select_predictors.py`. Retain a substantive predictor only when
its mean absolute SHAP value exceeds the largest importance among the five
noise variables. Repeat this screen for each analyte and cost anchor, then
train the final models with the retained predictors and no noise controls.

SHapley Additive exPlanations (SHAP) quantify predictor contributions to
the fitted ordinal score over the full development dataset. National
probability surfaces apply the saved models and preprocessing to
environmental covariates on the 1 km grid. Medium + High sums the two class
probabilities. Grid predictions are calculated directly from covariates;
out-of-sample predictive performance is evaluated at held-out wells.

## Software requirements

Restore the R packages from the repository root:

```sh
Rscript -e 'renv::restore()'
```

From the figure or table folder, install its Python dependencies:

```sh
python -m pip install -r modeling/requirements.in
```

The R environment covers data retrieval, covariate preparation, and plotting.
Figures use `mathpazo` and `tikzDevice`; add a TeX distribution with TikZ,
LuaLaTeX, and pdfLaTeX to `PATH`.

## Citation and license

The linked sources document the monitoring programs, ordinal model, and
practical basis of the screening costs. The repository retains its original
[license](LICENSE).
