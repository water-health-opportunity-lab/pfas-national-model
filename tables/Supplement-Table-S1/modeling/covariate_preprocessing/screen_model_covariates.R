#!/usr/bin/env Rscript
# Screen the well covariates with discharge distance excluded.
script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
script_dir <- dirname(normalizePath(script_file))
root <- "/Users/jileilin/Desktop/Research/PFAS"
Sys.setenv(
  PFAS_USE_PREPARED_DATA = "1",
  PFAS_SOURCE_DATA = file.path(root, "source_model_report36.gpkg"),
  PFAS_TARGET_DATA = file.path(root, "output/report38_data/target_report38_pre_vif.gpkg"),
  PFAS_EXCLUDE_DISCHARGE = "1",
  PFAS_PREP_OUTPUT_DIR = file.path(root, "output/report38_2_covariates"),
  PFAS_PREP_OUTPUT_SOURCE = file.path(root, "source_model_report38_2.gpkg"),
  PFAS_PREP_OUTPUT_TARGET = file.path(root, "target_model_report38_2.gpkg")
)
source(file.path(script_dir, "screen_covariates_by_vif.R"))
