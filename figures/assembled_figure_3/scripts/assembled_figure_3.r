list_of_packages <- c("ggplot2", "dplyr", "patchwork", "magick", "grid", "RColorBrewer")
for (package in list_of_packages) {
    suppressPackageStartupMessages(
        suppressWarnings(
            library(package, character.only = TRUE, quietly = TRUE, warn.conflicts = FALSE)
        )
    )
}

find_git_root <- function() {
    cwd <- getwd()
    if (dir.exists(file.path(cwd, ".git"))) {
        return(cwd)
    }
    current_path <- cwd
    while (dirname(current_path) != current_path) {
        parent_path <- dirname(current_path)
        if (dir.exists(file.path(parent_path, ".git"))) {
            return(parent_path)
        }
        current_path <- parent_path
    }
    stop("No Git root directory found.")
}

root_dir <- find_git_root()
source(file.path(root_dir, "utils", "r_plot_themes.r"))
source(file.path(root_dir, "utils", "r_plot_funcs.r"))

module_dir <- file.path(root_dir, "figures", "assembled_figure_3")
source_panels_dir <- file.path(module_dir, "data", "source_panels")
media_dir <- file.path(module_dir, "media")
figures_dir <- file.path(module_dir, "figures")
# the pages of each panel's plots, saved by the panel notebooks; deleted once they are in the
# pages of the individual plots
panels_dir <- file.path(figures_dir, "panels")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

pad_image_to_aspect <- function(img, target_aspect, gravity = "center") {
    #' Pad a magick image with white to an exact width/height aspect ratio,
    #' keeping the original UNDISTORTED. Whitespace is added to whichever
    #' dimension is too short; `gravity` places the image within the padded
    #' box ("center", "west" = flush left, "east" = flush right, ...).
    #' Returns the image unchanged when `target_aspect` is NULL.
    if (is.null(target_aspect)) {
        return(img)
    }
    info <- magick::image_info(img)
    w <- info$width
    h <- info$height
    if (target_aspect > w / h) {
        new_w <- round(h * target_aspect)
        new_h <- h
    } else {
        new_w <- w
        new_h <- round(w / target_aspect)
    }
    magick::image_extent(
        img, geometry = paste0(new_w, "x", new_h),
        gravity = gravity, color = "white"
    )
}

embed_pdf_page_panel <- function(path, page, target_aspect = NULL, gravity = "center") {
    #' Rasterizes one page of a PDF, trims its (mostly white) border margin, and
    #' wraps it as a patchwork-compatible panel that exactly fills its grid cell
    #' (unit(1, "npc") width/height). Filling a cell only avoids distortion
    #' when the cell's aspect matches the image's, so pass `target_aspect`
    #' (the cell's width/height) to letterbox-pad the trimmed image to that
    #' aspect first: the plot then keeps its proportions and any leftover
    #' space in the cell becomes whitespace (placed per `gravity`) instead
    #' of stretch. Uses the `pdftoppm` CLI (poppler-utils) rather than
    #' magick::image_read_pdf(), which additionally requires the R
    #' `pdftools` package.
    if (!file.exists(path)) {
        stop(
            "missing ", path, " - run the notebook that saves this figure first."
        )
    }
    png_root <- tempfile()
    status <- system2(
        "pdftoppm",
        c("-f", page, "-l", page, "-r", "600", "-png", "-singlefile", path, png_root)
    )
    if (status != 0) stop("pdftoppm failed with status ", status)
    on.exit(unlink(paste0(png_root, ".png")), add = TRUE)
    img <- pad_image_to_aspect(
        magick::image_trim(magick::image_read(paste0(png_root, ".png"))),
        target_aspect, gravity
    )
    wrap_elements(
        full = grid::rasterGrob(
            as.raster(img), interpolate = TRUE,
            width = unit(1, "npc"), height = unit(1, "npc")
        )
    )
}

# Panel aspect ratios (width / height) are measured from the trimmed images, so
# re-rendered panels never need hand-updated numbers.
trimmed_aspect <- function(path, page) {
    #' Width / height of one page of a PDF after trimming its white border.
    png_root <- tempfile()
    system2("pdftoppm", c("-f", page, "-l", page, "-r", "50", "-png", "-singlefile", path, png_root))
    on.exit(unlink(paste0(png_root, ".png")), add = TRUE)
    info <- magick::image_info(magick::image_trim(magick::image_read(paste0(png_root, ".png"))))
    info$width / info$height
}

heatmap_path <- file.path(figures_dir, "heatmap_panel.pdf")
pca_path <- file.path(figures_dir, "pca_panel.pdf")
baseline_path <- file.path(figures_dir, "baseline_panel.pdf")
# the UMAP of all cells with single-cell crops (T), from umap_image_frame.ipynb
sc_umap_crops_path <- file.path(figures_dir, "sc_umap_image_frame.pdf")
# the single-cell PCA with crops, the UMAPs with single-cell crops (2D crops, and 3D crops
# beside the PCA), from umap_image_frame.ipynb: not in the figure, only on the pages of the
# individual plots
sc_pca_crops_path <- file.path(figures_dir, "sc_pca_image_frame.pdf")
umap_crops_path <- file.path(figures_dir, "umap_image_frame.pdf")
umap_crops_3d_path <- file.path(figures_dir, "umap_image_frame_3d.pdf")
sc_pca_path <- file.path(figures_dir, "sc_pca_panel.pdf")
umap_path <- file.path(figures_dir, "umap_panel.pdf")

aspect_a <- trimmed_aspect(heatmap_path, page = 1)
aspect_b <- trimmed_aspect(pca_path, page = 1)
aspect_c <- trimmed_aspect(baseline_path, page = 1)
aspect_d <- trimmed_aspect(sc_umap_crops_path, page = 1)
aspect_d_lower <- trimmed_aspect(sc_pca_path, page = 1)
aspect_e <- trimmed_aspect(umap_path, page = 1)

# Layout (tags follow position):
#   A heatmaps (full width)
#   B PCA | C baseline differences
#   single cells by tumor type and scree, below B
#   UMAPs of all cells and of the DMSO cells, and both split by tumor type (full width)
#   UMAP of all cells with crops (full width)
# B above the single-cell PCA (left) and C (right) split their rows' width so that both columns
# fill their cells at the same height: left width / aspect_b + row_gap + left width / aspect_d_lower
# = right width / aspect_c.
fig_width <- 20
row_gap <- 0.4
left_col_width <- (fig_width / aspect_c - row_gap) / (1 / aspect_b + 1 / aspect_d_lower + 1 / aspect_c)
right_col_width <- fig_width - left_col_width

# The UMAPs and the crops fill their corners, so their rows are taller by the height of the
# panel letter.
tag_space <- 0.4
row_heights <- c(
    fig_width / aspect_a,
    left_col_width / aspect_b,
    left_col_width / aspect_d_lower,
    fig_width / aspect_e + tag_space,
    fig_width / aspect_d + tag_space
)

panel_a <- embed_pdf_page_panel(heatmap_path, page = 1, target_aspect = fig_width / row_heights[1])
panel_b <- embed_pdf_page_panel(pca_path, page = 1, target_aspect = left_col_width / row_heights[2])
panel_c <- embed_pdf_page_panel(
    baseline_path, page = 1, target_aspect = right_col_width / (row_heights[2] + row_gap + row_heights[3])
)
panel_d <- embed_pdf_page_panel(
    sc_umap_crops_path, page = 1, target_aspect = fig_width / row_heights[5], gravity = "south"
)
panel_d_lower <- embed_pdf_page_panel(sc_pca_path, page = 1, target_aspect = left_col_width / row_heights[3])
panel_e <- embed_pdf_page_panel(
    umap_path, page = 1, target_aspect = fig_width / row_heights[4], gravity = "south"
)

fig_height <- sum(row_heights) + 4 * row_gap
dims <- set_plot_size(fig_width, fig_height)

assembled_figure <- (
    wrap_plots(
        A = panel_a, B = panel_b, C = panel_c, D = panel_d, E = panel_d_lower, F = panel_e,
        design = "AA\n##\nBC\n#C\nEC\n##\nFF\n##\nDD",
        widths = c(left_col_width, right_col_width),
        heights = c(
            row_heights[1], row_gap, row_heights[2], row_gap, row_heights[3], row_gap,
            row_heights[4], row_gap, row_heights[5]
        )
    )
    + plot_annotation(tag_levels = list(c("", "", "", "T", "", "")))
    & theme(plot.margin = margin(2, 2, 2, 2), plot.tag = element_text(face = "bold", size = 18))
)

save_ggplot(
    assembled_figure,
    file.path(figures_dir, "assembled_figure_3.png"),
    width = dims$width, height = dims$height, dpi = 300, limitsize = FALSE
)

# Every plot on a page of its own, in the order of its panel identifier (A-T): the pages
# saved by each panel notebook, and the UMAP with crops (T) from its PDF; then the
# single-cell PCA with crops, the UMAPs with 2D crops and the UMAP and PCA with 3D crops
crops_page <- file.path(tempdir(), "sc_umap_image_frame_page_1.pdf")
status <- system2("pdfseparate", c("-f", 1, "-l", 1, sc_umap_crops_path, crops_page))
if (status != 0) stop("pdfseparate failed with status ", status)
individual_pages <- c(
    file.path(
        panels_dir,
        c(
            "heatmap_panel_plots.pdf", "pca_panel_plots.pdf", "sc_pca_panel_plots.pdf",
            "baseline_panel_plots.pdf", "umap_panel_plots.pdf"
        )
    ),
    crops_page,
    sc_pca_crops_path,
    umap_crops_path
)
# the 3D comparison is skipped by umap_image_frame.ipynb when the raw z-stacks are missing
if (file.exists(umap_crops_3d_path)) {
    individual_pages <- c(individual_pages, umap_crops_3d_path)
} else {
    message("No ", basename(umap_crops_3d_path), ": the pages of the 3D crops are left out.")
}
individual_plots_path <- file.path(figures_dir, "assembled_figure_3_individual_plots.pdf")
panel_pages <- individual_pages[startsWith(individual_pages, panels_dir)]
if (!any(file.exists(panel_pages)) && file.exists(individual_plots_path)) {
    # a rerun of this notebook alone: the panel pages were merged and deleted by the last
    # run, and no panel notebook has run since, so the pages of the individual plots are current
    message(
        "No panel pages in figures/panels/: ", basename(individual_plots_path),
        " is kept as it is. Run the panel notebooks first to rebuild it."
    )
} else {
    missing <- individual_pages[!file.exists(individual_pages)]
    if (length(missing) > 0) {
        stop("missing ", paste(basename(missing), collapse = ", "), " - run the panel notebooks first.")
    }
    status <- system2("pdfunite", c(individual_pages, individual_plots_path))
    if (status != 0) stop("pdfunite failed with status ", status)
    # the pages of each panel are now in the pages of the individual plots
    unlink(panels_dir, recursive = TRUE)
}
