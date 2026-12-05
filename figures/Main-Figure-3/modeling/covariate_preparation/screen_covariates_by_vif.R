#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(car)
  library(dplyr)
  library(readxl)
  library(sf)
})

set.seed(2026)

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
script_dir <- dirname(normalizePath(script_file))
root <- Sys.getenv("PFAS_ROOT", "/Users/jileilin/Desktop/Research/PFAS")
triage_path <- Sys.getenv(
  "PFAS_GEOCHEMISTRY_DECISIONS",
  file.path(root, "Soil_geochemistry_predictors_triage_AKT.xlsx")
)
raw_covariate_path <- file.path(
  root,
  "wells_covars_soil_percent_07.27.2026.gpkg"
)
source_path <- file.path(root, "source_model_20260727_soil_percent.gpkg")
target_path <- file.path(root, "target_model_20260727_soil_percent.gpkg")
# The prepared files still contain the pre-VIF soil percentages. This
# explicit mode reruns VIF without requiring the original geochemistry extract.
use_prepared <- identical(Sys.getenv("PFAS_USE_PREPARED_DATA", "0"), "1")
if (use_prepared) {
  source_path <- Sys.getenv(
    "PFAS_SOURCE_DATA", file.path(root, "source_model_report33.gpkg")
  )
  target_path <- Sys.getenv(
    "PFAS_TARGET_DATA", file.path(root, "target_model_report33.gpkg")
  )
}
pipeline_path <- file.path(script_dir, "../models/ordinal_models.py")
output_dir <- Sys.getenv("PFAS_PREP_OUTPUT_DIR", file.path(root, "output", "report33_pct_wells_removed_covariates"))
output_source_path <- Sys.getenv("PFAS_PREP_OUTPUT_SOURCE", file.path(
  root,
  "source_model_report33_pct_wells_removed.gpkg"
))
output_target_path <- Sys.getenv("PFAS_PREP_OUTPUT_TARGET", file.path(
  root,
  "target_model_report33_pct_wells_removed.gpkg"
))

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

well_id <- "MonitoringLocationIdentifier"
decision_column <- "***Final Decision***"
feature_column <- "Feature Name"
categorical_covariates <- c(
  "aquifer_lithology",
  "drainage_class_int",
  "lith"
)
soil_percent_covariates <- c("p_clay", "p_sand", "p_silt")
removed_soil_texture_covariates <- c("s_text_class", "soil_text_class")
colleague_removed_covariates <- c(
  "avg_clay",
  "avg_sand",
  "avg_silt",
  "wtdep_min",
  "pct_wells"
)
noise_controls <- paste0("random_noise_", 1:5)
distance_source_covariates <- c(
  "dist_fed_known",
  "dist_fed_suspected",
  "dist_discharge",
  "dist_superfund_pfas",
  "dist_superfund_npl",
  "dist_spills",
  "dist_part139_airports",
  "dist_treatment_plants",
  "dist_onsite_systems",
  "dist_naics_collapsed"
)
protected_covariates <- "precip"
vif_threshold <- 10

# The workbook omits the trailing "a" in these two raw feature codes.
# Both rows are final Drop decisions, but resolving the aliases is necessary
# to ensure that the actual columns cannot remain in the Report 33 model.
feature_aliases <- c(
  a_tot_14 = "a_tot_14a",
  c_tot_14 = "c_tot_14a"
)

expected_keep <- c(
  "a_c_org",
  "c_ca",
  "c_tot_clay",
  "c_k",
  "c_al",
  "c_amorph",
  "c_calcite",
  "c_p"
)

read_first_layer <- function(path) {
  layer <- st_layers(path)$name[[1L]]
  st_read(path, layer = layer, quiet = TRUE)
}

parse_pipeline_covariates <- function(path) {
  lines <- readLines(path, warn = FALSE)
  start <- grep("^COVARIATES = \\[$", lines)
  if (length(start) != 1L) {
    stop("Could not locate the Python COVARIATES declaration.")
  }
  relative_end <- grep(
    "^\\]$",
    lines[seq.int(start + 1L, length(lines))]
  )
  if (!length(relative_end)) {
    stop("Could not locate the end of the Python COVARIATES declaration.")
  }
  block <- lines[
    seq.int(start + 1L, start + relative_end[[1L]] - 1L)
  ]
  quoted <- regmatches(block, gregexpr('"[^"]+"', block))
  values <- gsub(
    '^"|"$',
    "",
    unlist(quoted, use.names = FALSE)
  )
  if (!length(values) || anyDuplicated(values)) {
    stop("The Python COVARIATES declaration could not be parsed uniquely.")
  }
  values
}

triage <- read_excel(
  triage_path,
  sheet = "Variable Triage",
  .name_repair = "minimal"
)
names(triage) <- trimws(names(triage))
required_triage_columns <- c(
  "Variable (as listed)",
  decision_column,
  feature_column
)
missing_triage_columns <- setdiff(required_triage_columns, names(triage))
if (length(missing_triage_columns)) {
  stop(
    "The triage workbook is missing columns: ",
    paste(missing_triage_columns, collapse = ", ")
  )
}

triage <- triage %>%
  transmute(
    variable = trimws(as.character(.data[["Variable (as listed)"]])),
    final_decision = trimws(as.character(.data[[decision_column]])),
    workbook_feature = trimws(as.character(.data[[feature_column]]))
  )
if (
  nrow(triage) != 74L ||
    anyNA(triage) ||
    any(triage$variable == "") ||
    any(triage$workbook_feature == "")
) {
  stop("Expected 74 complete rows in the workbook triage table.")
}
if (!setequal(unique(triage$final_decision), c("Keep", "Drop"))) {
  stop("Final Decision must contain only Keep or Drop.")
}
if (anyDuplicated(triage$workbook_feature)) {
  stop("The workbook feature-name mapping is not unique.")
}

triage$resolved_feature <- ifelse(
  triage$workbook_feature %in% names(feature_aliases),
  unname(feature_aliases[triage$workbook_feature]),
  triage$workbook_feature
)
if (anyDuplicated(triage$resolved_feature)) {
  stop("The resolved soil-geochemistry feature names are not unique.")
}

retained_geochemistry <- triage$resolved_feature[
  triage$final_decision == "Keep"
]
dropped_geochemistry <- triage$resolved_feature[
  triage$final_decision == "Drop"
]
if (!identical(retained_geochemistry, expected_keep)) {
  stop(
    "The workbook Keep decisions changed. Review before updating Report 33. ",
    "Observed: ", paste(retained_geochemistry, collapse = ", ")
  )
}
if (
  length(retained_geochemistry) != 8L ||
    length(dropped_geochemistry) != 66L
) {
  stop("Expected 8 Keep and 66 Drop decisions.")
}

if (!use_prepared) {
  raw_covariates <- read_first_layer(raw_covariate_path)
  raw_covariates[[well_id]] <- as.character(raw_covariates[[well_id]])
  if (anyDuplicated(raw_covariates[[well_id]])) {
    stop("The July 27 covariate GeoPackage must contain one row per well.")
  }
  missing_raw_geochemistry <- setdiff(
    triage$resolved_feature,
    names(raw_covariates)
  )
  if (length(missing_raw_geochemistry)) {
    stop(
      "Resolved workbook fields missing from the July 27 GeoPackage: ",
      paste(missing_raw_geochemistry, collapse = ", ")
    )
  }
}

source <- read_first_layer(source_path)
target <- read_first_layer(target_path)
source[[well_id]] <- as.character(source[[well_id]])
target[[well_id]] <- as.character(target[[well_id]])

replace_soil_geochemistry <- function(model, dataset) {
  if (!use_prepared) {
    raw_index <- match(model[[well_id]], raw_covariates[[well_id]])
    if (anyNA(raw_index)) {
      stop(
        dataset, " has ", sum(is.na(raw_index)),
        " records whose wells are absent from the July 27 GeoPackage."
      )
    }
  }

  outcome_columns <- intersect(
    c(well_id, "compound", "detect", "result_most_recent", "DL_most_recent"),
    names(model)
  )
  outcomes_before <- st_drop_geometry(model[outcome_columns])
  existing_geochemistry <- intersect(
    triage$resolved_feature,
    names(model)
  )
  if (use_prepared) {
    if (!setequal(existing_geochemistry, retained_geochemistry)) {
      stop(dataset, " does not have the prepared Report 33 geochemistry set.")
    }
    updated <- model %>%
      select(-any_of(c(removed_soil_texture_covariates, colleague_removed_covariates)))
  } else {
    updated <- model %>%
      select(-any_of(c(
        existing_geochemistry,
        removed_soil_texture_covariates,
        colleague_removed_covariates
      )))
    for (feature in retained_geochemistry) {
      updated[[feature]] <- raw_covariates[[feature]][raw_index]
    }
  }

  if (nrow(updated) != nrow(model)) {
    stop(dataset, " record count changed during geochemistry replacement.")
  }
  if (!identical(updated[[well_id]], model[[well_id]])) {
    stop(dataset, " record order changed during geochemistry replacement.")
  }
  if (!identical(outcomes_before, st_drop_geometry(updated[outcome_columns]))) {
    stop(dataset, " outcomes or detection-limit metadata changed.")
  }
  if (any(dropped_geochemistry %in% names(updated))) {
    stop(dataset, " retains a soil-geochemistry field marked Drop.")
  }
  if (!all(retained_geochemistry %in% names(updated))) {
    stop(dataset, " is missing a soil-geochemistry field marked Keep.")
  }
  if (any(removed_soil_texture_covariates %in% names(updated))) {
    stop(dataset, " retains a removed soil-texture categorical field.")
  }
  if (any(colleague_removed_covariates %in% names(updated))) {
    stop(dataset, " retains a predictor removed by the research team.")
  }
  if (!all(soil_percent_covariates %in% names(updated))) {
    stop(dataset, " is missing clay, sand, or silt percentage.")
  }
  soil_percent_values <- st_drop_geometry(updated[soil_percent_covariates])
  if (
    !all(vapply(soil_percent_values, is.numeric, logical(1))) ||
      anyNA(soil_percent_values) ||
      any(!vapply(
        soil_percent_values,
        function(x) all(is.finite(x)),
        logical(1)
      ))
  ) {
    stop(dataset, " has nonnumeric, missing, or nonfinite soil percentages.")
  }
  retained_values <- st_drop_geometry(updated[retained_geochemistry])
  retained_values[] <- lapply(
    retained_values,
    function(x) suppressWarnings(as.numeric(x))
  )
  if (
    anyNA(retained_values) ||
      any(!vapply(retained_values, function(x) all(is.finite(x)), logical(1)))
  ) {
    stop(dataset, " has missing or nonfinite retained geochemistry values.")
  }
  updated
}

source_updated <- replace_soil_geochemistry(source, "source")
target_updated <- replace_soil_geochemistry(target, "target")

pipeline_covariates <- parse_pipeline_covariates(pipeline_path)
legacy_geochemistry <- pipeline_covariates[
  grepl("^(a|c)_", pipeline_covariates)
]
candidate_covariates <- unique(c(
  setdiff(pipeline_covariates, legacy_geochemistry),
  retained_geochemistry
))
candidate_model_covariates <- unique(c(
  setdiff(
    candidate_covariates[
      !grepl("^impact_", candidate_covariates)
    ],
    c(
      noise_controls,
      removed_soil_texture_covariates,
      colleague_removed_covariates,
      "lon",
      "lat"
    )
  ),
  distance_source_covariates,
  soil_percent_covariates
))
if (identical(Sys.getenv("PFAS_EXCLUDE_DISCHARGE", "0"), "1")) {
  candidate_model_covariates <- setdiff(candidate_model_covariates, "dist_discharge")
  source_updated$dist_discharge <- NULL
  target_updated$dist_discharge <- NULL
}
numeric_candidates <- setdiff(
  candidate_model_covariates,
  categorical_covariates
)
if (!all(soil_percent_covariates %in% numeric_candidates)) {
  stop("Clay, sand, and silt percentages must all enter numerical VIF screening.")
}
if (any(removed_soil_texture_covariates %in% candidate_model_covariates)) {
  stop("A removed soil-texture categorical predictor entered VIF screening.")
}
if (any(colleague_removed_covariates %in% candidate_model_covariates)) {
  stop("A research-team exclusion entered VIF screening.")
}

drop_duplicate_columns <- function(df) {
  keep <- rep(TRUE, ncol(df))
  removed <- character(0)
  if (ncol(df) > 1L) {
    for (i in seq_len(ncol(df) - 1L)) {
      if (!keep[[i]]) next
      for (j in seq.int(i + 1L, ncol(df))) {
        if (keep[[j]] && identical(df[[i]], df[[j]])) {
          keep[[j]] <- FALSE
          removed <- c(removed, names(df)[[j]])
        }
      }
    }
  }
  list(data = df[, keep, drop = FALSE], removed = unique(removed))
}

drop_dependent_columns <- function(df, tolerance = 1e-7) {
  matrix_x <- as.matrix(df)
  qr_x <- qr(matrix_x, tol = tolerance)
  if (qr_x$rank >= ncol(matrix_x)) {
    return(list(data = df, removed = character(0)))
  }
  retained_index <- qr_x$pivot[seq_len(qr_x$rank)]
  retained <- colnames(matrix_x)[retained_index]
  list(
    data = as.data.frame(matrix_x[, retained, drop = FALSE]),
    removed = setdiff(colnames(matrix_x), retained)
  )
}

drop_aliased_columns <- function(df) {
  removed <- character(0)
  current <- df
  repeat {
    if (ncol(current) <= 1L) break
    fit <- lm(rnorm(nrow(current)) ~ ., data = current)
    aliased <- is.na(coef(fit))
    aliased <- names(aliased)[
      aliased & names(aliased) != "(Intercept)"
    ]
    if (!length(aliased)) break
    removed <- c(removed, aliased[[1L]])
    current <- current[
      ,
      setdiff(names(current), aliased[[1L]]),
      drop = FALSE
    ]
  }
  list(data = current, removed = unique(removed))
}

compute_vif <- function(df) {
  if (ncol(df) <= 1L) {
    return(data.frame(
      predictor = names(df),
      vif = NA_real_,
      stringsAsFactors = FALSE
    ))
  }
  fit <- lm(rnorm(nrow(df)) ~ ., data = df)
  values <- car::vif(fit)
  if (is.matrix(values)) {
    values <- values[, 1L]
  }
  data.frame(
    predictor = names(values),
    vif = as.numeric(values),
    stringsAsFactors = FALSE
  ) %>%
    arrange(desc(vif), predictor)
}

iterative_vif <- function(df, threshold) {
  current <- df
  removal_rows <- list()
  iteration <- 0L
  repeat {
    iteration <- iteration + 1L
    alias_result <- drop_aliased_columns(current)
    if (length(alias_result$removed)) {
      for (variable in alias_result$removed) {
        removal_rows[[length(removal_rows) + 1L]] <- data.frame(
          iteration = iteration,
          predictor = variable,
          reason = "aliased coefficient",
          vif_at_removal = Inf,
          stringsAsFactors = FALSE
        )
      }
      current <- alias_result$data
    }
    if (ncol(current) <= 1L) break
    table <- compute_vif(current)
    maximum <- max(table$vif, na.rm = TRUE)
    if (!is.finite(maximum) || maximum <= threshold) break
    variable <- table$predictor[[which.max(table$vif)]]
    removal_rows[[length(removal_rows) + 1L]] <- data.frame(
      iteration = iteration,
      predictor = variable,
      reason = paste0("VIF > ", threshold),
      vif_at_removal = maximum,
      stringsAsFactors = FALSE
    )
    current <- current[
      ,
      setdiff(names(current), variable),
      drop = FALSE
    ]
  }
  list(
    data = current,
    removals = if (length(removal_rows)) {
      bind_rows(removal_rows)
    } else {
      data.frame(
        iteration = integer(0),
        predictor = character(0),
        reason = character(0),
        vif_at_removal = numeric(0)
      )
    },
    final = compute_vif(current)
  )
}

prepare_vif_matrix <- function(model, dataset) {
  wells <- model %>%
    st_drop_geometry() %>%
    distinct(.data[[well_id]], .keep_all = TRUE)
  missing_candidates <- setdiff(numeric_candidates, names(wells))
  if (length(missing_candidates)) {
    stop(
      dataset, " is missing VIF candidates: ",
      paste(missing_candidates, collapse = ", ")
    )
  }
  matrix <- wells[, numeric_candidates, drop = FALSE]
  matrix[] <- lapply(
    matrix,
    function(x) suppressWarnings(as.numeric(x))
  )
  if (anyNA(matrix)) {
    missing <- names(matrix)[colSums(is.na(matrix)) > 0L]
    stop(
      dataset, " has missing values in VIF candidates: ",
      paste(missing, collapse = ", ")
    )
  }
  zero_variance <- names(matrix)[vapply(
    matrix,
    function(x) length(unique(x)) <= 1L,
    logical(1)
  )]
  if (length(zero_variance)) {
    matrix <- matrix[
      ,
      setdiff(names(matrix), zero_variance),
      drop = FALSE
    ]
  }

  protected <- intersect(protected_covariates, names(matrix))
  vif_input <- matrix[, setdiff(names(matrix), protected), drop = FALSE]
  duplicate_result <- drop_duplicate_columns(vif_input)
  dependent_result <- drop_dependent_columns(duplicate_result$data)
  alias_result <- drop_aliased_columns(dependent_result$data)
  initial_vif <- compute_vif(alias_result$data)
  filter_result <- iterative_vif(alias_result$data, vif_threshold)

  removal_frame <- function(predictors, reason) {
    data.frame(
      predictor = predictors,
      reason = rep(reason, length(predictors)),
      stringsAsFactors = FALSE
    )
  }
  removed_pre_vif <- bind_rows(
    removal_frame(zero_variance, "zero variance"),
    removal_frame(duplicate_result$removed, "duplicate column"),
    removal_frame(dependent_result$removed, "linear dependence"),
    removal_frame(alias_result$removed, "aliased coefficient")
  )
  retained_numeric <- unique(c(names(filter_result$data), protected))

  initial_vif$dataset <- dataset
  final_vif <- filter_result$final
  final_vif$dataset <- dataset
  iterative_removals <- data.frame(
    dataset = rep(dataset, nrow(filter_result$removals)),
    filter_result$removals,
    stringsAsFactors = FALSE
  )
  removed_pre_vif <- data.frame(
    dataset = rep(dataset, nrow(removed_pre_vif)),
    removed_pre_vif,
    stringsAsFactors = FALSE
  )
  status <- data.frame(
    dataset = dataset,
    predictor = numeric_candidates,
    retained = numeric_candidates %in% retained_numeric,
    protected = numeric_candidates %in% protected,
    reason = ifelse(
      numeric_candidates %in% retained_numeric,
      ifelse(
        numeric_candidates %in% protected,
        "retained (scientifically protected)",
        "retained after VIF"
      ),
      "removed before or during VIF"
    ),
    stringsAsFactors = FALSE
  )

  list(
    n_wells = nrow(wells),
    initial = initial_vif,
    final = final_vif,
    iterative_removals = iterative_removals,
    pre_vif_removals = removed_pre_vif,
    status = status,
    retained_numeric = retained_numeric
  )
}

source_result <- prepare_vif_matrix(source_updated, "source")
target_result <- prepare_vif_matrix(target_updated, "target")
common_retained_numeric <- intersect(
  source_result$retained_numeric,
  target_result$retained_numeric
)
common_retained_model <- candidate_model_covariates[
  candidate_model_covariates %in%
    c(common_retained_numeric, categorical_covariates)
]
if (!all(categorical_covariates %in% common_retained_model)) {
  stop("A categorical predictor was not preserved outside VIF.")
}
if (any(noise_controls %in% common_retained_model)) {
  stop("A random-noise benchmark entered the substantive VIF allowlist.")
}
if (any(dropped_geochemistry %in% common_retained_model)) {
  stop("A soil-geochemistry field marked Drop entered the model allowlist.")
}
if (any(removed_soil_texture_covariates %in% common_retained_model)) {
  stop("A removed soil-texture categorical field entered the model allowlist.")
}
if (any(colleague_removed_covariates %in% common_retained_model)) {
  stop("A research-team exclusion entered the model allowlist.")
}

soil_percent_status <- bind_rows(
  source_result$status[
    source_result$status$predictor %in% soil_percent_covariates,
    ,
    drop = FALSE
  ],
  target_result$status[
    target_result$status$predictor %in% soil_percent_covariates,
    ,
    drop = FALSE
  ]
)
if (nrow(soil_percent_status) != 2L * length(soil_percent_covariates)) {
  stop("The VIF status is incomplete for clay, sand, and silt percentages.")
}
soil_percent_status$common_model_retained <- (
  soil_percent_status$predictor %in% common_retained_numeric
)

triage$vif_retained_source <- (
  triage$resolved_feature %in% source_result$retained_numeric
)
triage$vif_retained_target <- (
  triage$resolved_feature %in% target_result$retained_numeric
)
triage$vif_retained_common <- (
  triage$resolved_feature %in% common_retained_numeric
)

write.csv(
  triage,
  file.path(output_dir, "soil_geochemistry_final_decisions.csv"),
  row.names = FALSE
)
write.csv(
  bind_rows(source_result$initial, target_result$initial),
  file.path(output_dir, "vif_initial.csv"),
  row.names = FALSE
)
write.csv(
  bind_rows(source_result$final, target_result$final),
  file.path(output_dir, "vif_final.csv"),
  row.names = FALSE
)
write.csv(
  bind_rows(
    source_result$pre_vif_removals,
    target_result$pre_vif_removals,
    source_result$iterative_removals %>%
      select(dataset, predictor, reason, vif_at_removal),
    target_result$iterative_removals %>%
      select(dataset, predictor, reason, vif_at_removal)
  ),
  file.path(output_dir, "vif_removed.csv"),
  row.names = FALSE
)
write.csv(
  bind_rows(source_result$status, target_result$status),
  file.path(output_dir, "vif_predictor_status.csv"),
  row.names = FALSE
)
write.csv(
  soil_percent_status,
  file.path(output_dir, "soil_percent_vif_status.csv"),
  row.names = FALSE
)
writeLines(
  common_retained_model,
  file.path(output_dir, "report33_vif_retained_model_covariates.txt")
)
writeLines(
  intersect(retained_geochemistry, common_retained_numeric),
  file.path(output_dir, "report33_vif_retained_soil_geochemistry.txt")
)
write.csv(
  data.frame(
    predictor = colleague_removed_covariates,
    reason = "Removed following research-team review",
    stringsAsFactors = FALSE
  ),
  file.path(output_dir, "research_team_predictor_exclusions.csv"),
  row.names = FALSE
)

input_paths <- c(source = source_path, target = target_path, triage = triage_path)
if (!use_prepared) input_paths <- c(input_paths, raw_covariates = raw_covariate_path)
write.csv(
  data.frame(
    role = names(input_paths),
    path = normalizePath(input_paths),
    md5 = unname(tools::md5sum(input_paths)),
    prepared_input_mode = use_prepared
  ),
  file.path(output_dir, "input_provenance.csv"),
  row.names = FALSE
)

if (file.exists(output_source_path)) {
  file.remove(output_source_path)
}
st_write(
  source_updated,
  output_source_path,
  layer = "source_model",
  delete_layer = TRUE,
  quiet = TRUE
)
if (file.exists(output_target_path)) {
  file.remove(output_target_path)
}
st_write(
  target_updated,
  output_target_path,
  layer = "target_model",
  delete_layer = TRUE,
  quiet = TRUE
)

summary <- data.frame(
  dataset = c("source", "target"),
  wells = c(source_result$n_wells, target_result$n_wells),
  numeric_candidates = length(numeric_candidates),
  retained_numeric = c(
    length(source_result$retained_numeric),
    length(target_result$retained_numeric)
  ),
  maximum_final_vif = c(
    max(source_result$final$vif, na.rm = TRUE),
    max(target_result$final$vif, na.rm = TRUE)
  ),
  stringsAsFactors = FALSE
)
write.csv(
  summary,
  file.path(output_dir, "vif_summary.csv"),
  row.names = FALSE
)

cat("Workbook decisions: 8 Keep; 66 Drop\n")
cat("Workbook aliases resolved:", paste(names(feature_aliases), collapse = ", "), "\n")
cat("Report 33 retained before VIF:", paste(retained_geochemistry, collapse = ", "), "\n")
cat(
  "Report 33 retained after common VIF:",
  paste(intersect(retained_geochemistry, common_retained_numeric), collapse = ", "),
  "\n"
)
cat("VIF threshold:", vif_threshold, "\n")
print(summary)
cat("Soil-percentage VIF status:\n")
print(soil_percent_status)
cat("Soil-texture categorical predictors removed: TRUE\n")
cat(
  "Predictors removed following research-team review:",
  paste(colleague_removed_covariates, collapse = ", "),
  "\n"
)
cat("Substantive predictors after common VIF:", length(common_retained_model), "\n")
cat("Source dataset:", output_source_path, "\n")
cat("Target dataset:", output_target_path, "\n")
