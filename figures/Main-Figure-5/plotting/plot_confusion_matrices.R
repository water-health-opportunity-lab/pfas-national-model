# Draw the selected analytes using a common class order and colour scale.
plot_confusion_matrices <- function(count_file, output_path, analytes = c("PFOA", "PFOS")) {
  cells <- read.csv(count_file)
  methods <- c("OGBoost", "Cost-sensitive OGBoost")
  classes <- c("Low", "Medium", "High")
  colours <- colorRampPalette(c("#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"))(101)
  figure_width <- 0.952 + 2.924 * length(analytes)
  panel_width <- 2.176 / figure_width
  panel_x <- (.986 + (seq_along(analytes) - .5) * 2.924) / figure_width
  panel_y <- c(.715, .295)
  panel_height <- .28
  stopifnot(length(analytes) >= 1, length(analytes) <= 4,
            !anyDuplicated(analytes), all(analytes %in% cells$analyte))

  figure <- open_figure(output_path, figure_width, 4.6)
  for (analyte_index in seq_along(analytes)) {
    analyte <- analytes[analyte_index]
    test_count <- unique(cells$n_test[cells$analyte == analyte])
    stopifnot(length(test_count) == 1)
    draw_label(analyte, panel_x[analyte_index], .97, 15, TRUE)
    draw_label(sprintf("$n=%s$", format(test_count, big.mark = ",", trim = TRUE)),
               panel_x[analyte_index], .93)
    for (method_index in seq_along(methods)) {
      panel <- cells[cells$analyte == analyte & cells$method == methods[method_index], ]
      stopifnot(nrow(panel) == 9, sum(panel$count) == test_count)
      stopifnot(all(abs(tapply(panel$row_percent, panel$true_index, sum) - 100) < 1e-7))
      stopifnot(setequal(paste(panel$true_index, panel$predicted_index),
                        as.vector(outer(0:2, 0:2, paste))))
      pushViewport(viewport(x = panel_x[analyte_index], y = panel_y[method_index],
        width = panel_width, height = panel_height, xscale = c(0, 3), yscale = c(0, 3)))
      for (cell_index in seq_len(nrow(panel))) {
        cell <- panel[cell_index, ]
        x <- cell$predicted_index + .5
        y <- 2.5 - cell$true_index
        grid.rect(unit(x, "native"), unit(y, "native"), unit(1, "native"), unit(1, "native"),
          gp = gpar(fill = colours[round(cell$row_percent) + 1], col = "white", lwd = 1.2))
        text_colour <- if (cell$row_percent >= 70) "white" else "#151515"
        grid.text(format(cell$count, big.mark = ",", trim = TRUE),
          unit(x, "native"), unit(y + .13, "native"), gp = gpar(fontsize = 11, col = text_colour))
        grid.text(sprintf("%.1f\\%%", cell$row_percent),
          unit(x, "native"), unit(y - .17, "native"), gp = gpar(fontsize = 9, col = text_colour))
      }
      popViewport()
      draw_label(classes, panel_x[analyte_index] + c(-1, 0, 1) * panel_width / 3,
                 panel_y[method_index] - panel_height / 2 - .025)
      if (analyte_index == 1) {
        draw_label(classes, panel_x[analyte_index] - panel_width / 2 - .012,
                   panel_y[method_index] + c(1, 0, -1) * panel_height / 3, just = "right")
      }
    }
  }
  draw_label(methods, .018, panel_y, 10.5, TRUE, rot = 90)
  draw_label("True class", .045, .51, 11, rot = 90)
  draw_label("Predicted class", .55, .067, 12)
  grid.rect(x = .39 + (seq_along(colours) - .5) / 101 * .32, y = .026,
            width = .32 / 101 + 1e-5, height = .013, gp = gpar(fill = colours, col = NA))
  draw_label("Row percentage", .32, .026, 10, just = "right")
  draw_label("0", .38, .026, 10, just = "right")
  draw_label("100\\%", .75, .026, 10, just = "left")
  close_figure(figure)
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
  source(file.path(dirname(normalizePath(script)), "figure_helpers.R"))
  arguments <- commandArgs(trailingOnly = TRUE)
  if (length(arguments) < 2) stop("Supply a counts CSV and output filename.")
  analytes <- if (length(arguments) > 2) arguments[-c(1, 2)] else c("PFOA", "PFOS")
  plot_confusion_matrices(arguments[1], arguments[2], analytes)
}
