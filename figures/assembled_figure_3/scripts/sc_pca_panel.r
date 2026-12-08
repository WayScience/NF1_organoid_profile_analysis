packages <- c("ggplot2", "dplyr", "arrow", "patchwork")
for (pkg in packages) {
    suppressPackageStartupMessages(
        suppressWarnings(
            library(pkg, character.only = TRUE)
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
scores_path <- file.path(module_dir, "results", "sc_pca_scores.parquet")
loadings_path <- file.path(module_dir, "results", "pca_loadings.parquet")
drivers_path <- file.path(module_dir, "results", "pca_drivers.parquet")
figures_dir <- file.path(module_dir, "figures")
sc_pca_panel_path <- file.path(figures_dir, "sc_pca_panel.pdf")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

PROFILE <- "single_cells"
N_TOP_FEATURES <- 10
SEED <- 0
BASE_SIZE <- 14
# points are drawn as an image at this resolution; text and axes stay vector
RASTER_DPI <- 600
PAGE_WIDTH <- 26
PAGE_HEIGHT <- 6

set.seed(SEED)
scores <- arrow::read_parquet(scores_path) %>%
    mutate(tumor_type = factor(Metadata_Biology_TumorType, levels = names(tumor_type_palette))) %>%
    # random drawing order, so that no tumor type covers the others
    slice_sample(prop = 1)
drivers <- arrow::read_parquet(drivers_path) %>% filter(profile == PROFILE)
loadings <- arrow::read_parquet(loadings_path) %>% filter(profile == PROFILE)
loadings <- loadings %>% inner_join(parse_3d_features(unique(loadings$feature)), by = "feature")
axis_labels <- pc_axis_labels(drivers)

scores_by_tumor_type <- (
    ggplot(scores, aes(x = PC1, y = PC2, colour = tumor_type))
    + ggrastr::rasterise(geom_point(size = 0.3, alpha = 0.5, stroke = 0), dpi = RASTER_DPI)
    + scale_colour_manual(values = tumor_type_palette, name = NULL)
    + guides(colour = guide_legend(override.aes = list(size = 4, alpha = 1)))
    + labs(x = axis_labels[["PC1"]], y = axis_labels[["PC2"]], title = "Single cells by tumor type")
    + theme_manuscript(base_size = BASE_SIZE)
    + theme(panel.grid = element_blank(), legend.position = "bottom")
)
loading_plots <- lapply(c("PC1", "PC2"), function(pc) {
    (
        plot_pc_loadings(loadings, pc, N_TOP_FEATURES, BASE_SIZE)
        + guides(fill = guide_legend(nrow = 2, title = NULL))
        + theme(legend.position = "bottom")
    )
})

sc_pca_panel <- (
    (
        scores_by_tumor_type
        | plot_pc_scree(drivers, BASE_SIZE)
        | plot_pc_drivers(drivers, "Between cells of one patient", base_size = BASE_SIZE)
        | loading_plots[[1]]
        # the feature types have the colours of the plot beside it
        | (loading_plots[[2]] + theme(legend.position = "none"))
    )
    + plot_layout(widths = c(1, 0.9, 0.9, 0.7, 0.7))
)
save_plots_pdf(list(sc_pca_panel), sc_pca_panel_path, width = PAGE_WIDTH, height = PAGE_HEIGHT)
