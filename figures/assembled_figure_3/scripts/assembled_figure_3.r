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
sc_pca_crops_path <- file.path(figures_dir, "sc_pca_image_frame.pdf")
sc_pca_path <- file.path(figures_dir, "sc_pca_panel.pdf")

aspect_a <- trimmed_aspect(heatmap_path, page = 1)
aspect_b <- trimmed_aspect(pca_path, page = 1)
aspect_c <- trimmed_aspect(baseline_path, page = 1)
aspect_d <- trimmed_aspect(sc_pca_crops_path, page = 1)
aspect_d_lower <- trimmed_aspect(sc_pca_path, page = 1)

# Layout (tags follow position):
#   A heatmaps (full width)
#   B PCA | C baseline differences
#   D single-cell PCA with crops (full width)
#     its scree, variance share and loading plots (full width, part of D)
# B and C split their row's width so that both fill their cells at the same height.
fig_width <- 20
left_col_width <- fig_width * aspect_b / (aspect_b + aspect_c)
right_col_width <- fig_width - left_col_width

# The crops of D fill its corners, so its row is taller by the height of the panel letter.
tag_space <- 0.4
row_heights <- c(
    fig_width / aspect_a,
    left_col_width / aspect_b,
    fig_width / aspect_d + tag_space,
    fig_width / aspect_d_lower
)

panel_a <- embed_pdf_page_panel(heatmap_path, page = 1, target_aspect = fig_width / row_heights[1])
panel_b <- embed_pdf_page_panel(pca_path, page = 1, target_aspect = left_col_width / row_heights[2])
panel_c <- embed_pdf_page_panel(baseline_path, page = 1, target_aspect = right_col_width / row_heights[2])
panel_d <- embed_pdf_page_panel(
    sc_pca_crops_path, page = 1, target_aspect = fig_width / row_heights[3], gravity = "south"
)
panel_d_lower <- embed_pdf_page_panel(sc_pca_path, page = 1, target_aspect = fig_width / row_heights[4])

row_gap <- 0.4
fig_height <- sum(row_heights) + 3 * row_gap
dims <- set_plot_size(fig_width, fig_height)

assembled_figure <- (
    wrap_plots(
        A = panel_a, B = panel_b, C = panel_c, D = panel_d, E = panel_d_lower,
        design = "AA\n##\nBC\n##\nDD\n##\nEE",
        widths = c(left_col_width, right_col_width),
        heights = c(row_heights[1], row_gap, row_heights[2], row_gap, row_heights[3], row_gap, row_heights[4])
    )
    + plot_annotation(tag_levels = list(c("A", "B", "C", "D", "")))
    & theme(plot.margin = margin(2, 2, 2, 2), plot.tag = element_text(face = "bold", size = 18))
)

save_ggplot(
    assembled_figure,
    file.path(figures_dir, "assembled_figure_3.png"),
    width = dims$width, height = dims$height, dpi = 300, limitsize = FALSE
)
