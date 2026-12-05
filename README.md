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

### Model specification

Three ordered concentration categories are defined by each analyte's method
reporting limit (MRL):

| Category | Concentration |
| --- | --- |
| Low | At or below the MRL |
| Medium | Above the MRL and at or below three times the MRL |
| High | Above three times the MRL |

XGBoost treats the categories as nominal; OGBoost uses an ordinal likelihood
with a shared fitted score and ordered thresholds. Cost-sensitive OGBoost
adds an asymmetric misclassification penalty to this training objective.
All three methods assign the category with the largest fitted probability.

The manuscript cost matrix (dollars) has true classes in rows and predicted
classes in columns:

| True class | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Low | 0 | 350 | 350 |
| Medium | 6,850 | 0 | 350 |
| High | 40,741 | 6,850 | 0 |

These penalties draw on
[published testing prices](https://www.michigan.gov/pfasresponse/drinking-water/laboratories),
a [private-well treatment reimbursement program](https://www.merrimacknh.gov/sites/g/files/vyhlif3456/f/uploads/merrimack_private_well_owners_pfas_grant_reimbursement_program_final_5-8-2023.pdf),
and [reported Peshtigo settlement amounts and household counts](https://www.wpr.org/environment/peshtigo-residents-reach-17-5m-class-action-settlement-tyco-over-pfas-contamination).
The High-to-Low cost is $11 million / 270, rounded here to $40,741.
Training uses costs divided by $350; screening-loss maps use dollar amounts
calculated from the unrounded ratio.

### Model training

Continuous predictors undergo variance inflation factor (VIF) screening;
categorical predictors are retained separately. For each analyte and cost
anchor, SHAP screening retains predictors whose mean absolute SHAP importance
over all development wells exceeds the maximum importance of five
standard-normal noise controls.

We reserve 20% of wells for testing and use 80% for development. Five-fold
stratified cross-validation selects tree hyperparameters, the class-weight
exponent, and the cost penalty strength where applicable. Each final model
is fitted from scratch on all development wells using the retained
predictors, with preprocessing and class weights recomputed on that set.

### Reproducing results

Figures and tables can be reproduced from saved results or regenerated by
retraining the models. For example, from `figures/Main-Figure-2/`, redraw
the confusion matrices using the included counts:

```sh
python figure_2.py
```

See individual READMEs for inputs, training commands, and model-based
reproduction. Predictor-screening instructions are in their
`modeling/covariate_preparation/README.md` files.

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

## License

The code is distributed under the [GNU General Public License v3.0](LICENSE).
