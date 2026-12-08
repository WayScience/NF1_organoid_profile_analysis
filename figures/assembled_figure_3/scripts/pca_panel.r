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
scores_path <- file.path(module_dir, "results", "pca_scores.parquet")
loadings_path <- file.path(module_dir, "results", "pca_loadings.parquet")
drivers_path <- file.path(module_dir, "results", "pca_drivers.parquet")
figures_dir <- file.path(module_dir, "figures")
pca_panel_path <- file.path(figures_dir, "pca_panel.pdf")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

PROFILE <- "consensus"
# the components on the scatter plots' axes, and how many features to name for each
COMPONENTS <- c("PC1", "PC2")
N_TOP_FEATURES <- 10
BASE_SIZE <- 14
# points are drawn as an image at this resolution; text and axes stay vector
RASTER_DPI <- 600
PAGE_WIDTH <- 15
PAGE_HEIGHT <- 15.5

scores <- arrow::read_parquet(scores_path) %>%
    mutate(
        patient = Metadata_Biology_PatientTumor,
        tumor_type = factor(Metadata_Biology_TumorType, levels = names(tumor_type_palette)),
        treatment_group = factor(
            ifelse(
                Metadata_Experiment_Treatment %in% c("DMSO", "Staurosporine"),
                Metadata_Experiment_Treatment, "Other drug"
            ),
            levels = c("DMSO", "Staurosporine", "Other drug")
        )
    ) %>%
    # controls drawn last, on top of the other drugs
    arrange(desc(treatment_group))

drivers <- arrow::read_parquet(drivers_path) %>% filter(profile == PROFILE)
loadings <- arrow::read_parquet(loadings_path) %>% filter(profile == PROFILE)
loadings <- loadings %>% inner_join(parse_3d_features(unique(loadings$feature)), by = "feature")
axis_labels <- pc_axis_labels(drivers)

plot_scores <- function(color_by, palette, color_title) {
    (
        ggplot(scores, aes(x = .data[[COMPONENTS[1]]], y = .data[[COMPONENTS[2]]]))
        + geom_hline(yintercept = 0, colour = "grey85")
        + geom_vline(xintercept = 0, colour = "grey85")
        + ggrastr::rasterise(
            geom_point(
                aes(fill = .data[[color_by]], shape = treatment_group, size = treatment_group),
                colour = "grey20", stroke = 0.4
            ),
            dpi = RASTER_DPI
        )
        + scale_fill_manual(values = palette, name = color_title)
        + scale_shape_manual(values = c(DMSO = 22, Staurosporine = 24, `Other drug` = 21), name = "Treatment")
        + scale_size_manual(values = c(DMSO = 4, Staurosporine = 4, `Other drug` = 2), name = "Treatment")
        + guides(
            fill = guide_legend(override.aes = list(shape = 21, size = 4), order = 1),
            shape = guide_legend(order = 2), size = guide_legend(order = 2)
        )
        + labs(
            x = axis_labels[[COMPONENTS[1]]], y = axis_labels[[COMPONENTS[2]]],
            title = paste("Consensus profiles by", tolower(color_title))
        )
        + theme_manuscript(base_size = BASE_SIZE)
        + theme(panel.grid = element_blank())
    )
}
scores_by_tumor_type <- plot_scores("tumor_type", tumor_type_palette, "Tumor type")
scores_by_patient <- plot_scores("patient", patient_palette, "Patient")

loading_plots <- lapply(COMPONENTS, function(pc) plot_pc_loadings(loadings, pc, N_TOP_FEATURES, BASE_SIZE))

driver_row <- (
    plot_pc_scree(drivers, BASE_SIZE)
    | plot_pc_drivers(drivers, "Between treatments of one patient", base_size = BASE_SIZE)
)

# each row is laid out on its own, so the long feature names do not indent the scatters
score_row <- scores_by_tumor_type | scores_by_patient
loading_row <- (
    (loading_plots[[1]] | loading_plots[[2]])
    + plot_layout(guides = "collect")
    & theme(legend.position = "bottom")
)
pca_panel <- (
    (wrap_elements(full = score_row) / wrap_elements(full = driver_row) / wrap_elements(full = loading_row))
    + plot_layout(heights = c(1.1, 1.1, 1))
)
save_plots_pdf(list(pca_panel), pca_panel_path, width = PAGE_WIDTH, height = PAGE_HEIGHT)
