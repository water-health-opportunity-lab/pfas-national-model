script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
figure_folder <- dirname(dirname(normalizePath(script_file)))
arguments <- commandArgs(trailingOnly = TRUE)
source(file.path(figure_folder, "plotting/figure_helpers.R"))
rings <- read_state_boundaries(file.path(figure_folder, "input", "state_boundaries_5070.json"))
grid_manifest <- jsonlite::fromJSON(file.path(figure_folder, "input", "grid_manifest.json"))
extent <- unlist(grid_manifest$extent)
colours <- unlist(jsonlite::fromJSON(file.path(figure_folder, "input", "palette.json")))
stopifnot(length(extent) == 4)
analytes <- if (length(arguments) > 1) arguments[-1] else c("PFOA", "PFOS")
stopifnot(all(analytes %in% c("PFOA", "PFOS")), !anyDuplicated(analytes))
panel_x <- (seq_along(analytes) - .5) / length(analytes)
figure_width <- 5.75 * length(analytes)
panel_width <- .94 / length(analytes)
output <- if (length(arguments)) arguments[1] else stop("Supply an output filename.")
figure <- open_figure(output, figure_width, 4.4)
for (analyte_index in seq_along(analytes)) {
  analyte <- analytes[analyte_index]
  draw_label(paste0("(", letters[analyte_index], ") ", analyte),
             panel_x[analyte_index], .955, 15, TRUE)
  panel_height <- panel_width * figure_width * diff(extent[3:4]) / diff(extent[1:2]) / 4.4
  pushViewport(viewport(x = panel_x[analyte_index], y = .55, width = panel_width, height = panel_height,
    xscale = extent[1:2], yscale = extent[3:4], clip = "on"))
  layer <- png::readPNG(file.path(figure_folder, "input", paste0(analyte, "_medium_high.png")), native = TRUE)
  grid.raster(layer, width = 1, height = 1, interpolate = FALSE)
  draw_states(rings, extent, fill = FALSE)
  popViewport()
}
draw_probability_scale(colours)
close_figure(figure)
