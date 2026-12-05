# Draw concentration-category probabilities for the requested analytes.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
folder <- dirname(dirname(normalizePath(script)))
source(file.path(folder, "plotting/figure_helpers.R"))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 3)
results <- normalizePath(args[1])
name <- args[2]
analytes <- args[-c(1, 2)]
extent <- unlist(jsonlite::fromJSON(file.path(results, "grid_manifest.json"))$extent)
colours <- unlist(jsonlite::fromJSON(file.path(results, "palette.json")))
rings <- read_state_boundaries(file.path(folder, "input", "state_boundaries_5070.json"))
main <- name == "Main-Figure-5"
categories <- if (main) "medium_high" else c("medium", "high", "medium_high")
category_labels <- c(medium = "Medium", high = "High", medium_high = "Medium + High")
columns <- if (main) min(2L, length(analytes)) else 3L
rows <- if (main) ceiling(length(analytes) / columns) else length(analytes)
width <- if (main) 5.75 * columns else 12
height <- if (main) 4.4 * rows else 3.5 * rows
panel_width <- .94 / columns
figure <- open_figure(file.path(results, name), width, height)
for (i in seq_along(analytes)) {
  for (j in seq_along(categories)) {
    row <- if (main) ceiling(i / columns) else i
    column <- if (main) (i - 1L) %% columns + 1L else j
    x <- (column - .5) / columns
    y <- .15 + .8 * (rows - row + .5) / rows
    title <- if (main) analytes[i] else paste(analytes[i], category_labels[categories[j]], sep = ": ")
    draw_label(title, x, .15 + .8 * (rows - row + .98) / rows, 13, TRUE)
    panel_height <- panel_width * width * diff(extent[3:4]) / diff(extent[1:2]) / height
    pushViewport(viewport(x = x, y = y, width = panel_width, height = panel_height,
      xscale = extent[1:2], yscale = extent[3:4], clip = "on"))
    layer <- png::readPNG(file.path(results, paste0(analytes[i], "_", categories[j], ".png")), native = TRUE)
    grid.raster(layer, width = 1, height = 1, interpolate = FALSE)
    draw_states(rings, extent, fill = FALSE)
    popViewport()
  }
}
draw_probability_scale(colours, label = if (main) "Fitted probability of Medium + High" else "Fitted probability")
close_figure(figure)
