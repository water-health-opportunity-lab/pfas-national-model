# Rank by mean absolute SHAP; display signed contributions for every development well.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
folder <- dirname(dirname(normalizePath(script)))
source(file.path(folder, "plotting/figure_helpers.R"))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 3)
results <- normalizePath(args[1])
name <- args[2]
analytes <- args[-c(1, 2)]
definitions <- read.csv(file.path(folder, "modeling/config/final_model_variables.csv"))
plots <- list()
for (analyte in analytes) {
  importance <- read.csv(file.path(results, paste0(analyte, "_importance.csv")))
  values <- read.csv(file.path(results, paste0(analyte, "_shap.csv")), stringsAsFactors = FALSE)
  top <- head(importance$feature[order(importance$mean_abs_shap, decreasing = TRUE)], 10)
  stopifnot(all(values$shap_evaluation_split == "development"),
            all(values$shap_evaluation_n == values$shap_evaluation_pool_n))
  values <- values[values$raw_feature %in% top, ]
  wells <- sort(unique(values$sample_position))
  if (anyDuplicated(values[c("sample_position", "raw_feature", "transformed_feature")])) stop("Duplicated SHAP component.")
  shap <- matrix(0, length(wells), length(top), dimnames = list(NULL, top))
  features <- as.data.frame(matrix(NA_real_, length(wells), length(top), dimnames = list(NULL, top)))
  for (feature in top) {
    selected <- values[values$raw_feature == feature, ]
    # Sum signed contributions of encoded levels for each original categorical variable.
    components <- length(unique(selected$transformed_feature))
    if (length(table(selected$sample_position)) != length(wells) || any(table(selected$sample_position) != components)) stop("Incomplete SHAP components.")
    contributions <- tapply(selected$shap_value, selected$sample_position, sum)
    shap[, feature] <- contributions[as.character(wells)]
    first <- selected[!duplicated(selected$sample_position), ]
    features[[feature]] <- if (components == 1L) first$feature_value[match(wells, first$sample_position)] else rep(0.5, length(wells))
  }
  labels <- definitions$description[match(top, definitions$variable)]
  labels[is.na(labels)] <- top[is.na(labels)]
  labels <- make.unique(vapply(labels, function(label) paste(strwrap(label, width = 28L), collapse = "\n"), character(1)))
  stopifnot(all(is.finite(shap)), all(is.finite(as.matrix(features))))
  colnames(shap) <- names(features) <- labels
  object <- shapviz::shapviz(shap, X = features)
  plots[[analyte]] <- shapviz::sv_importance(object, kind = "beeswarm", max_display = 10,
    bee_width = 0.36, bee_adjust = 0.5,
    viridis_args = list(begin = 0.08, end = 0.92, option = "inferno"),
    color_bar_title = "Feature value", alpha = 0.52, size = 0.58) +
    ggplot2::labs(title = analyte, subtitle = paste0("Development wells: n = ", length(wells)),
                  x = "SHAP contribution to the fitted ordinal score", y = NULL) +
    ggplot2::theme_bw(base_size = 11, base_family = "serif") +
    ggplot2::theme(panel.grid.minor = ggplot2::element_blank(), plot.title = ggplot2::element_text(face = "bold"))
}
set.seed(2026)
figure <- open_figure(file.path(results, name), 10.5, 4.5 * length(plots))
for (i in seq_along(plots)) {
  print(plots[[i]], vp = viewport(x = .5, y = 1 - (i - .5) / length(plots),
        width = 1, height = 1 / length(plots)))
}
close_figure(figure)
