# Shared typography, PDF export, and state boundaries for manuscript figures.
suppressPackageStartupMessages({
  library(grid)
  library(tikzDevice)
})

draw_label <- function(label, x, y, size = 11, bold = FALSE, ...) {
  grid.text(label, x = x, y = y,
    gp = gpar(fontfamily = "serif", fontsize = size,
              fontface = if (bold) "bold" else "plain"), ...)
}

open_figure <- function(output_path, width, height) {
  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
  output_path <- file.path(normalizePath(dirname(output_path)), basename(output_path))
  previous_directory <- setwd(dirname(output_path))
  tikz(paste0(basename(output_path), ".tex"), width = width, height = height,
    pointsize = 11, standAlone = TRUE, documentDeclaration = "\\documentclass{article}",
    bg = "white", packages = c("\\usepackage{tikz}", "\\usepackage[T1]{fontenc}",
      "\\usepackage[sc]{mathpazo}", "\\usepackage{graphicx}", "\\usepackage{xcolor}"))
  grid.newpage()
  grid.rect(gp = gpar(fill = "white", col = NA))
  list(path = output_path, previous_directory = previous_directory)
}

close_figure <- function(figure) {
  dev.off()
  on.exit(setwd(figure$previous_directory))
  tex_file <- paste0(basename(figure$path), ".tex")
  source <- readLines(tex_file)
  source <- sub("\\documentclass{article}",
                "\\documentclass[tikz,border=2pt]{standalone}", source, fixed = TRUE)
  writeLines(source, tex_file)
  compiler <- Sys.which("lualatex")
  if (!nzchar(compiler)) stop("Add LuaLaTeX to PATH before building figures.")
  status <- system2(compiler, c("-interaction=nonstopmode", "-halt-on-error", shQuote(tex_file)),
                    env = paste0("TEXMFCACHE=", shQuote(tempdir())),
                    stdout = paste0(figure$path, "-compile.log"),
                    stderr = paste0(figure$path, "-compile.err"))
  if (status != 0) stop("LaTeX compilation failed; see the figure's compile log.")
  png_files <- pdftools::pdf_convert(paste0(figure$path, ".pdf"), format = "png", dpi = 300,
                                    filenames = paste0(figure$path, "-page%d.%s"), verbose = FALSE)
  stopifnot(length(png_files) == 1,
            file.rename(png_files[1], paste0(figure$path, ".png")))
  invisible(figure$path)
}

read_state_boundaries <- function(path) {
  boundaries <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  rings <- list()
  for (feature in boundaries$features) {
    polygons <- if (feature$geometry$type == "Polygon") {
      list(feature$geometry$coordinates)
    } else feature$geometry$coordinates
    for (polygon in polygons) {
      for (ring in polygon) rings[[length(rings) + 1L]] <- do.call(rbind, lapply(ring, unlist))
    }
  }
  rings
}

draw_states <- function(rings, bounds, fill = TRUE) {
  for (ring in rings) {
    if (max(ring[, 1]) < bounds[1] || min(ring[, 1]) > bounds[2] ||
        max(ring[, 2]) < bounds[3] || min(ring[, 2]) > bounds[4]) next
    if (fill) {
      grid.polygon(unit(ring[, 1], "native"), unit(ring[, 2], "native"),
                   gp = gpar(fill = "#fbfbfb", col = "#999999", lwd = .35))
    } else {
      grid.lines(unit(ring[, 1], "native"), unit(ring[, 2], "native"),
                 gp = gpar(col = "#555555", lwd = .35))
    }
  }
}

draw_probability_scale <- function(colours, label = "Fitted probability of Medium + High") {
  number_of_colours <- length(colours)
  grid.rect(x = .32 + (seq_along(colours) - .5) / number_of_colours * .36, y = .075,
            width = .36 / number_of_colours + 1e-5, height = .012,
            gp = gpar(fill = colours, col = NA))
  draw_label(c("0.00", "0.50", "1.00"), c(.32, .50, .68), .053, 8)
  draw_label(label, .5, .10, 9)
}
