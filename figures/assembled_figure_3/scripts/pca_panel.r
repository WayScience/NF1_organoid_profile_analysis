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
drivers_path <- file.path(module_dir, "results", "pca_drivers.parquet")
figures_dir <- file.path(module_dir, "figures")
# the panel, and its plots one per page: read by assembled_figure_3.ipynb, which deletes them
# once they are in the figure and in the pages of the individual plots
panels_dir <- file.path(figures_dir, "panels")
pca_panel_path <- file.path(panels_dir, "pca_panel.pdf")
individual_plots_path <- file.path(panels_dir, "pca_panel_plots.pdf")
dir.create(panels_dir, recursive = TRUE, showWarnings = FALSE)

PROFILE <- "consensus"
# the components on the scatter plots' axes
COMPONENTS <- c("PC1", "PC2")
BASE_SIZE <- 14
# points are drawn as an image at this resolution; text and axes stay vector
RASTER_DPI <- 600
PAGE_WIDTH <- 15
PAGE_HEIGHT <- 12
# Panel identifiers of this panel's plots, and their size on this page: 30 pt prints as 18 pt
# once the panel is scaled to its place in Figure 3 (page width 15 in, figure width 8.9 in).
TAGS <- LETTERS[13:16]
TAG_SIZE <- 30
# opacity of the points: some transparency, so overlapping profiles stay visible
POINT_ALPHA <- 0.6

scores <- arrow::read_parquet(scores_path) %>%
    mutate(
        patient = Metadata_Biology_PatientTumor,
        tumor_type = factor(Metadata_Biology_TumorType, levels = names(tumor_type_palette)),
        treatment_group = factor(
            ifelse(
                Metadata_Experiment_Treatment == "DMSO", "DMSO", "Drug"
            ),
            levels = c("DMSO", "Drug")
        )
    ) %>%
    # DMSO drawn last, on top of the drugs
    arrange(desc(treatment_group))

drivers <- arrow::read_parquet(drivers_path) %>% filter(profile == PROFILE)
axis_labels <- pc_axis_labels(drivers)

plot_scores <- function(color_by, palette, color_title) {
    (
        ggplot(scores, aes(x = .data[[COMPONENTS[1]]], y = .data[[COMPONENTS[2]]]))
        + geom_hline(yintercept = 0, colour = "grey85")
        + geom_vline(xintercept = 0, colour = "grey85")
        + ggrastr::rasterise(
            geom_point(
                aes(fill = .data[[color_by]], shape = treatment_group, size = treatment_group),
                colour = "grey20", stroke = 0.4, alpha = POINT_ALPHA
            ),
            dpi = RASTER_DPI
        )
        + scale_fill_manual(values = palette, name = color_title)
        + scale_shape_manual(values = c(DMSO = 24, Drug = 21), name = "Treatment")
        + scale_size_manual(values = c(DMSO = 4, Drug = 2), name = "Treatment")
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

n_patients <- scores %>% distinct(patient, tumor_type) %>% count(tumor_type)
facet_labels <- setNames(
    sprintf("%s (%d patient%s)", n_patients$tumor_type, n_patients$n, ifelse(n_patients$n == 1, "", "s")),
    n_patients$tumor_type
)
scores_faceted <- (
    ggplot(scores, aes(x = .data[[COMPONENTS[1]]], y = .data[[COMPONENTS[2]]]))
    + geom_hline(yintercept = 0, colour = "grey85")
    + geom_vline(xintercept = 0, colour = "grey85")
    # without the tumor type, every profile is drawn in every facet
    + ggrastr::rasterise(
        geom_point(data = select(scores, -tumor_type), colour = "grey80", shape = 16, size = 1.2),
        dpi = RASTER_DPI
    )
    + ggrastr::rasterise(
        geom_point(
            aes(fill = patient, shape = treatment_group, size = treatment_group),
            colour = "grey20", stroke = 0.4, alpha = POINT_ALPHA
        ),
        dpi = RASTER_DPI
    )
    + facet_wrap(vars(tumor_type), nrow = 1, labeller = as_labeller(facet_labels))
    + scale_fill_manual(values = patient_palette, name = "Patient")
    + scale_shape_manual(values = c(DMSO = 24, Drug = 21), name = "Treatment")
    + scale_size_manual(values = c(DMSO = 4, Drug = 2), name = "Treatment")
    + guides(
        fill = guide_legend(override.aes = list(shape = 21, size = 4), nrow = 3, order = 1),
        shape = guide_legend(order = 2), size = guide_legend(order = 2)
    )
    + labs(
        x = axis_labels[[COMPONENTS[1]]], y = axis_labels[[COMPONENTS[2]]],
        title = "Consensus profiles of the patients of each tumor type",
        subtitle = "Grey: the profiles of all other patients"
    )
    + theme_manuscript(base_size = BASE_SIZE)
    + theme(panel.grid = element_blank(), legend.position = "bottom")
)

plots <- Map(
    add_panel_tag,
    list(
        scores_by_tumor_type, scores_by_patient, scores_faceted,
        plot_pc_scree(drivers, BASE_SIZE)
    ),
    TAGS, TAG_SIZE
)

# each row is laid out on its own, so the legends of one row do not indent the other
score_row <- plots[[1]] | plots[[2]]
facet_row <- (plots[[3]] | plots[[4]]) + plot_layout(widths = c(4.2, 1))
pca_panel <- (
    (wrap_elements(full = score_row) / wrap_elements(full = facet_row))
    + plot_layout(heights = c(1.1, 0.9))
)
save_plots_pdf(list(pca_panel), pca_panel_path, width = PAGE_WIDTH, height = PAGE_HEIGHT)
# every plot of the panel on a page of its own, without its letter
save_plots_pdf(
    lapply(plots, function(p) p + labs(tag = NULL)), individual_plots_path,
    width = c(8, 8.5, 15, 6.5), height = c(6.5, 6.5, 5.5, 6)
)
