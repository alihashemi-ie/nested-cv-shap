#!/usr/bin/env Rscript
# =============================================================================
# shap_figures.R
# SHAP beeswarm + dependence figures from a long-format SHAP file.
#
# R counterpart of python/shap_figures.py. Reads  shap_values_long.csv  written
# by EITHER pipeline (python/nested_cv_pipeline.py or r/nested_cv_pipeline.R):
#   columns: row, feature, feature_value, shap_value
# No model is refitted, so figures can be re-made instantly.
#
# Figures (<fig-dir>/):
#   shap_beeswarm          coloured SHAP summary (top features by mean |SHAP|)
#   shap_dependence_grid   grid of dependence plots (patchwork, shared legend)
#   shap_dependence/       one file per feature (only with --individual)
#
# Colour = within-feature percentile of the feature value (low = yellow,
# high = purple, missing = grey), so differently scaled variables are comparable.
#
# Examples
#   Rscript shap_figures.R --out output
#   Rscript shap_figures.R --input output/_local_only/shap_values_long.csv
#   Rscript shap_figures.R --features age bmi --ncols 2 --labels ../labels.example.json
#   Rscript shap_figures.R --ref-lines "thickness=4,5" --formats png pdf --dpi 600
#   Rscript shap_figures.R --no-smooth --individual
#
# Options
#   --input FILE        long CSV (default: <out>/_local_only/shap_values_long.csv)
#   --out DIR           pipeline output folder (default: output)
#   --fig-dir DIR       where to write figures (default: <out>/figures)
#   --features A B ...  features for the dependence grid (case-insensitive);
#                       default: top --n-features by mean |SHAP|
#   --n-features N      default 6        --ncols N   default 2
#   --max-display N     beeswarm rows, default 15
#   --labels FILE       JSON {column: display label}
#   --ref-lines F=v1,v2 dotted vertical reference lines (repeatable)
#   --title TEXT        title of the dependence grid
#   --formats png pdf   (also tiff, svg)           --dpi N   default 300
#   --no-smooth         drop the red LOESS curve   --individual   one file per feature
#   --skip beeswarm|dependence
#
# Packages: data.table, ggplot2, patchwork (grid only), jsonlite (--labels)
# =============================================================================
suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

PALETTE <- c("#FDBE2D", "#E89A67", "#C96A91", "#9C3FAE", "#5A00D6")

# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
parse_cli <- function(args) {
  out <- list(); key <- NULL
  for (a in args) {
    if (startsWith(a, "--")) { key <- sub("^--", "", a); out[[key]] <- character(0) }
    else if (!is.null(key)) out[[key]] <- c(out[[key]], a)
  }
  out
}

parse_ref_lines <- function(specs) {
  out <- list()
  for (s in specs) {
    if (!grepl("=", s, fixed = TRUE)) stop("Bad --ref-lines entry '", s, "'. Use FEATURE=v1,v2")
    nm <- trimws(sub("=.*$", "", s))
    out[[tolower(nm)]] <- as.numeric(strsplit(sub("^[^=]*=", "", s), ",")[[1]])
  }
  out
}

make_labeler <- function(path = NULL) {
  labs <- list()
  if (!is.null(path)) {
    if (!requireNamespace("jsonlite", quietly = TRUE)) stop("--labels needs the 'jsonlite' package.")
    labs <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  }
  function(f) { v <- labs[[f]]; if (is.null(v)) f else v }
}

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
load_shap_long <- function(path) {
  if (!file.exists(path)) {
    stop("File not found: ", path, "\nRun a pipeline first, or point to it with --input / --out.")
  }
  dt <- fread(path)
  miss <- setdiff(c("row", "feature", "feature_value", "shap_value"), names(dt))
  if (length(miss)) stop("Missing column(s) in ", path, ": ", paste(miss, collapse = ", "))
  dt[, feature := as.character(feature)]
  dt[is.finite(shap_value)]
}

importance_table <- function(dt) {
  imp <- dt[, .(mean_abs = mean(abs(shap_value))), by = feature]
  imp[order(-mean_abs)]
}

resolve_features <- function(requested, available) {
  hit <- available[match(tolower(requested), tolower(available))]
  if (anyNA(hit)) {
    message("Not found: ", paste(requested[is.na(hit)], collapse = ", "))
    message("Available: ", paste(available, collapse = ", "))
  }
  unique(hit[!is.na(hit)])
}

add_value_pct <- function(d) {
  d <- copy(d)
  d[, missing := !is.finite(feature_value)]
  d[, value_pct := NA_real_]
  d[missing == FALSE, value_pct := frank(feature_value, ties.method = "average") / .N, by = feature]
  d
}

colour_scale <- function() {
  scale_colour_gradientn(colours = PALETTE, values = c(0, .25, .5, .75, 1), limits = c(0, 1),
                         breaks = c(0, 1), labels = c("Low", "High"), name = "Feature value")
}

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
plot_beeswarm <- function(dt, label, max_display = 15, seed = 1234) {
  imp <- head(importance_table(dt), max_display)
  nf <- nrow(imp)
  d <- add_value_pct(dt[feature %in% imp$feature])
  set.seed(seed)
  d[, y := (nf - match(feature, imp$feature) + 1L) + runif(.N, -0.23, 0.23)]
  ylab <- paste0(vapply(imp$feature, label, character(1)), "   ", sprintf("%.3f", imp$mean_abs))

  ggplot(d, aes(x = shap_value, y = y)) +
    geom_vline(xintercept = 0, linewidth = 0.65, colour = "black") +
    geom_point(data = d[missing == FALSE], aes(colour = value_pct), alpha = 0.7, size = 2) +
    geom_point(data = d[missing == TRUE], colour = "grey55", alpha = 0.75, size = 1.8) +
    colour_scale() +
    scale_y_continuous(breaks = seq_len(nf), labels = rev(ylab), expand = expansion(mult = 0.025)) +
    labs(x = "SHAP value (impact on model output)", y = NULL) +
    theme_minimal(base_size = 13) +
    theme(panel.grid.major.y = element_line(colour = "grey90"),
          panel.grid.minor = element_blank(),
          axis.text = element_text(colour = "grey25"),
          axis.title.x = element_text(margin = margin(t = 10)),
          legend.position = "bottom", plot.margin = margin(10, 25, 15, 15))
}

dependence_panel <- function(d, feat_label, smooth = TRUE, ref_x = NULL, base_size = 12) {
  d <- d[is.finite(feature_value) & is.finite(shap_value)]
  d[, value_pct := frank(feature_value, ties.method = "average") / .N]
  p <- ggplot(d, aes(x = feature_value, y = shap_value, colour = value_pct)) +
    geom_point(shape = 16, size = 1.8, alpha = 0.85)
  for (x in ref_x) p <- p + geom_vline(xintercept = x, colour = "#555555", linetype = "dotted", linewidth = 0.5)
  nu <- uniqueN(d$feature_value)
  if (smooth && nrow(d) >= 5 && nu >= 2) {
    p <- p + geom_smooth(inherit.aes = FALSE, aes(x = feature_value, y = shap_value),
                         method = if (nu >= 10) "loess" else "lm", formula = y ~ x,
                         span = 0.75, se = FALSE, colour = "red", linewidth = 0.7)
  }
  p + colour_scale() +
    labs(x = feat_label, y = paste0("SHAP value for ", feat_label)) +
    theme_bw(base_size = base_size) +
    theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "grey92"),
          axis.text = element_text(colour = "grey30"), legend.position = "bottom",
          plot.margin = margin(6, 10, 6, 6))
}

plot_dependence_grid <- function(dt, features, label, ncols = 2, smooth = TRUE,
                                 ref_lines = list(), title = NULL) {
  if (!requireNamespace("patchwork", quietly = TRUE)) {
    stop("The grid needs the 'patchwork' package: install.packages(\"patchwork\")")
  }
  plots <- lapply(features, function(f)
    suppressWarnings(dependence_panel(dt[feature == f], label(f), smooth, ref_lines[[tolower(f)]])))
  fig <- patchwork::wrap_plots(plots, ncol = ncols, guides = "collect") &
    theme(legend.position = "bottom")
  if (!is.null(title)) fig <- fig + patchwork::plot_annotation(title = title)
  fig
}

# ----------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------
save_fig <- function(plot, folder, stub, formats, width, height, dpi) {
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  for (ext in tolower(formats)) {
    path <- file.path(folder, paste0(stub, ".", ext))
    args <- list(filename = path, plot = plot, width = width, height = height, bg = "white")
    if (ext %in% c("png", "tif", "tiff", "jpg", "jpeg")) args$dpi <- dpi
    if (ext %in% c("tif", "tiff")) args$compression <- "lzw"
    if (ext == "pdf" && capabilities("cairo")) args$device <- cairo_pdf
    suppressWarnings(do.call(ggsave, args))
    cat("  Saved:", path, "\n")
  }
}

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
main <- function(args = commandArgs(trailingOnly = TRUE)) {
  cli <- parse_cli(args)
  out_dir  <- if (!is.null(cli$out)) cli$out[1] else "output"
  input    <- if (!is.null(cli$input)) cli$input[1] else file.path(out_dir, "_local_only", "shap_values_long.csv")
  fig_dir  <- if (!is.null(cli[["fig-dir"]])) cli[["fig-dir"]][1] else file.path(out_dir, "figures")
  formats  <- if (length(cli$formats)) cli$formats else c("png", "pdf")
  dpi      <- if (!is.null(cli$dpi)) as.numeric(cli$dpi[1]) else 300
  ncols    <- if (!is.null(cli$ncols)) as.integer(cli$ncols[1]) else 2L
  n_feat   <- if (!is.null(cli[["n-features"]])) as.integer(cli[["n-features"]][1]) else 6L
  max_disp <- if (!is.null(cli[["max-display"]])) as.integer(cli[["max-display"]][1]) else 15L
  smooth   <- is.null(cli[["no-smooth"]])
  skip     <- cli$skip
  label    <- make_labeler(if (!is.null(cli$labels)) cli$labels[1] else NULL)
  ref_lines <- parse_ref_lines(cli[["ref-lines"]])

  cat("Loading:", input, "\n")
  dt <- load_shap_long(input)
  all_feat <- importance_table(dt)$feature
  cat(sprintf("Rows: %d | features: %d\n", uniqueN(dt$row), length(all_feat)))

  if (!"beeswarm" %in% skip) {
    cat("\nBeeswarm...\n")
    nf <- min(max_disp, length(all_feat))
    save_fig(plot_beeswarm(dt, label, max_disp), fig_dir, "shap_beeswarm", formats,
             width = 10.5, height = max(6.5, 0.52 * nf + 1.5), dpi = dpi)
  }

  if (!"dependence" %in% skip) {
    cat("\nDependence plots...\n")
    features <- if (length(cli$features)) resolve_features(cli$features, all_feat) else
      head(all_feat, n_feat)
    if (!length(features)) stop("No valid features selected.")
    if (is.null(cli$features)) cat("  Selected (top mean |SHAP|):", paste(features, collapse = ", "), "\n")
    ncols <- max(1L, min(ncols, length(features)))
    nrows <- ceiling(length(features) / ncols)
    grid <- plot_dependence_grid(dt, features, label, ncols, smooth, ref_lines,
                                 title = if (!is.null(cli$title)) cli$title[1] else NULL)
    save_fig(grid, fig_dir, "shap_dependence_grid", formats,
             width = 5.5 * ncols, height = 4.3 * nrows + 0.8, dpi = dpi)

    if (!is.null(cli$individual)) {
      for (i in seq_along(features)) {
        f <- features[i]
        p <- dependence_panel(dt[feature == f], label(f), smooth, ref_lines[[tolower(f)]], base_size = 13)
        save_fig(p, file.path(fig_dir, "shap_dependence"),
                 sprintf("%02d_%s", i, gsub("[^A-Za-z0-9_.-]+", "_", f)),
                 formats, width = 8.5, height = 6.3, dpi = dpi)
      }
    }
  }
  cat("\nFinished.\n")
  invisible(NULL)
}

if (sys.nframe() == 0L) main()
