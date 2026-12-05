script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
figure_folder <- dirname(dirname(normalizePath(script_file)))
arguments <- commandArgs(trailingOnly = TRUE)
source(file.path(figure_folder, "plotting/figure_helpers.R"))
if (!length(arguments) || !file.exists(arguments[1])) {
  stop("Supply matched_test_losses.csv with test-well coordinates and losses.")
}
output <- if (length(arguments) >= 2) arguments[2] else file.path(figure_folder, "Main-Figure-3")
test_wells <- read.csv(arguments[1], colClasses = c(well_id = "character"))
rings <- read_state_boundaries(file.path(figure_folder, "input", "state_boundaries_5070.json"))
regions <- jsonlite::fromJSON(file.path(figure_folder, "input", "regions.json"))
methods <- c("OGBoost", "Cost-sensitive OGBoost")
analytes <- if (length(arguments) > 2) arguments[-c(1, 2)] else c("PFOA", "PFOS")
stopifnot(!anyDuplicated(analytes), all(analytes %in% test_wells$analyte))
classes <- c("Low", "Medium", "High")
loss_matrix <- matrix(c(0, 350, 350, 6850, 0, 350, 11000000 / 270, 6850, 0),
                      3, 3, byrow = TRUE)
loss_values <- c(0, 350, 6850, 11000000 / 270)
loss_colours <- c("#bdbdbd", "#f6bd60", "#e85d3f", "#a50f15")
loss_sizes <- c(.7, 1.4, 2.4, 3.5)
panel_x <- c(.17, .40, .66, .89)
figure_height <- 1.5 + 2.5 * length(analytes)
panel_y <- .91 - (seq_along(analytes) - .5) * .84 / length(analytes)
panel_width <- .215
panel_height <- 2.08 / figure_height
summaries <- list()

figure <- open_figure(output, 12, figure_height)
draw_label("Held-out test wells", .5, .975, 11)
draw_label(c("Delaware and surrounding states", "Mississippi and surrounding states"),
           c(.285, .775), .925, 13, TRUE)
draw_label(rep(methods, 2), panel_x, .88, 10.5, TRUE)
draw_label(analytes, .025, panel_y, 13, TRUE, rot = 90)

# Use the same region boundaries for both methods.
for (region_index in seq_along(regions$regions)) {
  region <- regions$regions[region_index]
  bounds <- unlist(regions$bounds[[region]])
  for (analyte_index in seq_along(analytes)) {
    selected <- test_wells[
      test_wells$analyte == analytes[analyte_index] & test_wells$method %in% methods &
      test_wells$x >= bounds[1] & test_wells$x <= bounds[2] &
      test_wells$y >= bounds[3] & test_wells$y <= bounds[4], ]
    ordinary <- selected[selected$method == methods[1], ]
    cost_sensitive <- selected[selected$method == methods[2], ]
    stopifnot(!anyDuplicated(ordinary$well_id), !anyDuplicated(cost_sensitive$well_id),
              setequal(ordinary$well_id, cost_sensitive$well_id))
    cost_sensitive <- cost_sensitive[match(ordinary$well_id, cost_sensitive$well_id), ]
    stopifnot(identical(ordinary$true_class, cost_sensitive$true_class))

    for (method_index in seq_along(methods)) {
      wells <- if (method_index == 1) ordinary else cost_sensitive
      expected_loss <- loss_matrix[cbind(match(wells$true_class, classes),
                                         match(wells$predicted_class, classes))]
      stopifnot(nrow(wells) > 0, all(abs(wells$loss - expected_loss) < 1e-7))
      column <- (region_index - 1) * 2 + method_index
      height <- min(panel_height, panel_width * 12 * diff(bounds[3:4]) / diff(bounds[1:2]) / figure_height)
      width <- height * figure_height * diff(bounds[1:2]) / diff(bounds[3:4]) / 12
      pushViewport(viewport(x = panel_x[column], y = panel_y[analyte_index],
        width = width, height = height, xscale = bounds[1:2], yscale = bounds[3:4], clip = "on"))
      draw_states(rings, bounds)
      for (loss_index in seq_along(loss_values)) {
        points <- wells[abs(wells$loss - loss_values[loss_index]) < 1e-5, ]
        if (nrow(points)) {
          grid.points(unit(points$x, "native"), unit(points$y, "native"), pch = 21,
            size = unit(loss_sizes[loss_index], "mm"),
            gp = gpar(fill = loss_colours[loss_index],
                      col = if (loss_index == 1) NA else "white", lwd = .25))
        }
      }
      popViewport()
      draw_label(sprintf("$n=%d$; mean loss = US\\$%s", nrow(wells),
                         format(round(mean(wells$loss)), big.mark = ",", trim = TRUE)),
                 panel_x[column], panel_y[analyte_index] - panel_height / 2 - .023, 8.8)
      summaries[[length(summaries) + 1]] <- data.frame(
        region = region, analyte = analytes[analyte_index], method = methods[method_index],
        n = nrow(wells), mean_loss = mean(wells$loss),
        high_to_low = sum(wells$true_class == "High" & wells$predicted_class == "Low"))
    }
  }
}
draw_label("Assigned screening loss (US\\$)", .5, .055, 11)
legend_x <- c(.18, .37, .55, .74)
grid.points(unit(legend_x, "npc"), unit(rep(.025, 4), "npc"), pch = 21,
            size = unit(loss_sizes, "mm"), gp = gpar(fill = loss_colours, col = NA))
draw_label(c("0 (correct)", "350", "6,850", "40,740.74"),
           legend_x + .018, .025, 10, just = "left")
close_figure(figure)
write.csv(do.call(rbind, summaries), paste0(output, "-summary.csv"),
          row.names = FALSE)
