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
# the panels and the pages of their plots, saved by the panel notebooks; deleted once they are
# in the figure and in the pages of the individual plots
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

heatmap_path <- file.path(panels_dir, "heatmap_panel.pdf")
pca_path <- file.path(panels_dir, "pca_panel.pdf")
baseline_path <- file.path(panels_dir, "baseline_panel.pdf")
# the UMAP of all cells with single-cell crops (V), from umap_image_frame.ipynb
sc_umap_crops_path <- file.path(figures_dir, "sc_umap_image_frame.pdf")
# the single-cell PCA with crops, the UMAPs with single-cell crops (2D crops, and 3D crops
# beside the PCA), from umap_image_frame.ipynb: not in the figure, only on the pages of the
# individual plots
sc_pca_crops_path <- file.path(panels_dir, "sc_pca_image_frame.pdf")
umap_crops_path <- file.path(figures_dir, "umap_image_frame.pdf")
umap_crops_3d_path <- file.path(figures_dir, "umap_image_frame_3d.pdf")
sc_pca_path <- file.path(panels_dir, "sc_pca_panel.pdf")
umap_dmso_path <- file.path(panels_dir, "umap_dmso_panel.pdf")
umap_all_path <- file.path(panels_dir, "umap_all_panel.pdf")

# figures/panels/ is deleted at the end of every run, so the panel notebooks must run first
figure_panels <- c(
    baseline_path, umap_dmso_path, heatmap_path, pca_path, sc_pca_path, umap_all_path, sc_umap_crops_path
)
missing <- figure_panels[!file.exists(figure_panels)]
if (length(missing) > 0) {
    stop("missing ", paste(basename(missing), collapse = ", "), " - run the panel notebooks first.")
}

aspect_baseline <- trimmed_aspect(baseline_path, page = 1)
aspect_umap_dmso <- trimmed_aspect(umap_dmso_path, page = 1)
aspect_heatmap <- trimmed_aspect(heatmap_path, page = 1)
aspect_pca <- trimmed_aspect(pca_path, page = 1)
aspect_sc_pca <- trimmed_aspect(sc_pca_path, page = 1)
aspect_umap_all <- trimmed_aspect(umap_all_path, page = 1)
aspect_crops <- trimmed_aspect(sc_umap_crops_path, page = 1)

# Layout (tags follow position), the analyses of the DMSO samples alone first:
#   A-D baseline differences | E-G UMAPs of the DMSO cells
#   H-L heatmaps (full width)
#   M-P PCA of the consensus profiles, above Q-R single-cell PCA | S-U UMAPs of all cells
#   V   UMAP of all cells with crops (full width)
# The columns of a row split its width so that both fill their cells at the same height.
fig_width <- 20
row_gap <- 0.4
col_gap <- 0.3
dmso_height <- (fig_width - col_gap) / (aspect_baseline + aspect_umap_dmso)
dmso_widths <- c(aspect_baseline, aspect_umap_dmso) * dmso_height
# left width / aspect_pca + row_gap + left width / aspect_sc_pca = right width / aspect_umap_all
left_width <- (
    ((fig_width - col_gap) / aspect_umap_all - row_gap)
    / (1 / aspect_pca + 1 / aspect_sc_pca + 1 / aspect_umap_all)
)
all_widths <- c(left_width, fig_width - col_gap - left_width)
pca_heights <- left_width / c(aspect_pca, aspect_sc_pca)
all_height <- sum(pca_heights) + row_gap
heatmap_height <- fig_width / aspect_heatmap
# The crops fill their corners, so their row is taller by the height of the panel letter.
tag_space <- 0.4
crops_height <- fig_width / aspect_crops + tag_space

panel_baseline <- embed_pdf_page_panel(baseline_path, page = 1, target_aspect = dmso_widths[1] / dmso_height)
panel_umap_dmso <- embed_pdf_page_panel(umap_dmso_path, page = 1, target_aspect = dmso_widths[2] / dmso_height)
panel_heatmap <- embed_pdf_page_panel(heatmap_path, page = 1, target_aspect = fig_width / heatmap_height)
panel_pca <- embed_pdf_page_panel(pca_path, page = 1, target_aspect = left_width / pca_heights[1])
panel_sc_pca <- embed_pdf_page_panel(sc_pca_path, page = 1, target_aspect = left_width / pca_heights[2])
panel_umap_all <- embed_pdf_page_panel(umap_all_path, page = 1, target_aspect = all_widths[2] / all_height)
panel_crops <- embed_pdf_page_panel(
    sc_umap_crops_path, page = 1, target_aspect = fig_width / crops_height, gravity = "south"
)

section_heights <- c(dmso_height, heatmap_height, all_height, crops_height)
fig_height <- sum(section_heights) + 3 * row_gap
dims <- set_plot_size(fig_width, fig_height)

dmso_row <- wrap_plots(
    A = panel_baseline, B = panel_umap_dmso,
    design = "A#B", widths = c(dmso_widths[1], col_gap, dmso_widths[2])
)
all_row <- wrap_plots(
    A = panel_pca, B = panel_sc_pca, C = panel_umap_all,
    design = "A#C\n##C\nB#C", widths = c(all_widths[1], col_gap, all_widths[2]),
    heights = c(pca_heights[1], row_gap, pca_heights[2])
)
assembled_figure <- (
    wrap_plots(
        A = dmso_row, B = panel_heatmap, C = all_row, D = panel_crops,
        design = "A\n#\nB\n#\nC\n#\nD",
        heights = c(
            section_heights[1], row_gap, section_heights[2], row_gap, section_heights[3], row_gap,
            section_heights[4]
        )
    )
    # only the crops are lettered here: the other panels carry the letters of their plots
    + plot_annotation(tag_levels = list(c(rep("", 6), "V")))
    & theme(plot.margin = margin(2, 2, 2, 2), plot.tag = element_text(face = "bold", size = 18))
)

save_ggplot(
    assembled_figure,
    file.path(figures_dir, "assembled_figure_3.png"),
    width = dims$width, height = dims$height, dpi = 300, limitsize = FALSE
)
# the same figure as a PDF; the panels are embedded as the images they were read as (600 dpi)
ggsave(
    file.path(figures_dir, "assembled_figure_3.pdf"), assembled_figure,
    width = dims$width, height = dims$height, limitsize = FALSE
)

# Every plot on a page of its own, in the order of its panel identifier (A-V): the pages
# saved by each panel notebook, and the UMAP with crops (V) from its PDF; then the
# single-cell PCA with crops, the UMAPs with 2D crops and the UMAP and PCA with 3D crops
crops_page <- file.path(tempdir(), "sc_umap_image_frame_page_1.pdf")
status <- system2("pdfseparate", c("-f", 1, "-l", 1, sc_umap_crops_path, crops_page))
if (status != 0) stop("pdfseparate failed with status ", status)
individual_pages <- c(
    file.path(
        panels_dir,
        c(
            "baseline_panel_plots.pdf", "umap_dmso_panel_plots.pdf", "heatmap_panel_plots.pdf",
            "pca_panel_plots.pdf", "sc_pca_panel_plots.pdf", "umap_all_panel_plots.pdf"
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
missing <- individual_pages[!file.exists(individual_pages)]
if (length(missing) > 0) {
    stop("missing ", paste(basename(missing), collapse = ", "), " - run the panel notebooks first.")
}
status <- system2("pdfunite", c(individual_pages, individual_plots_path))
if (status != 0) stop("pdfunite failed with status ", status)
# the panels are now in the figure and their plots in the pages of the individual plots
unlink(panels_dir, recursive = TRUE)
