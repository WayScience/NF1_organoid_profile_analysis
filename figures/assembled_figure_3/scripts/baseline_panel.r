packages <- c("ggplot2", "dplyr", "tidyr", "arrow", "patchwork", "ComplexHeatmap", "circlize", "grid")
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
patient_means_path <- file.path(module_dir, "results", "baseline_patient_means.parquet")
variance_path <- file.path(module_dir, "results", "baseline_variance_components.parquet")
within_type_path <- file.path(module_dir, "results", "baseline_within_tumor_type.parquet")
scores_path <- file.path(module_dir, "results", "baseline_pca_scores.parquet")
drivers_path <- file.path(module_dir, "results", "pca_drivers.parquet")
figures_dir <- file.path(module_dir, "figures")
baseline_panel_path <- file.path(figures_dir, "baseline_panel.pdf")
individual_dir <- file.path(figures_dir, "individual_plots")
individual_plots_path <- file.path(individual_dir, "baseline_panel_plots.pdf")
dir.create(individual_dir, recursive = TRUE, showWarnings = FALSE)

# rows of the heatmap: features that differ most between tumor types, then between the
# patients of each tumor type
N_BETWEEN_TYPES <- 8
N_WITHIN_TYPE <- 5
Q_THRESHOLD <- 0.05
# a feature is skipped when its patient means correlate more than this with a feature
# already chosen for the same block
MAX_CORRELATION <- 0.8
BASE_SIZE <- 14
# points are drawn as an image at this resolution; text and axes stay vector
RASTER_DPI <- 600
PAGE_WIDTH <- 17
HEATMAP_HEIGHT <- 10.5
PCA_HEIGHT <- 5.8
# Panel identifiers of this panel's plots, and their size on this page: 29 pt prints as 18 pt
# once the panel is scaled to its place in Figure 3 (page width 17 in, figure width 10.4 in).
TAGS <- LETTERS[10:15]
TAG_SIZE <- 29
level_labels <- c(
    tumor_type = "Between tumor types",
    patient = "Between patients of one tumor type",
    well = "Between wells of one patient"
)
level_palette <- setNames(unname(variance_level_palette), level_labels)

patient_means <- arrow::read_parquet(patient_means_path)
variance <- arrow::read_parquet(variance_path)
within_type <- arrow::read_parquet(within_type_path)
features <- parse_3d_features(variance$feature)

tumor_types <- names(tumor_type_palette)
patients <- patient_means %>%
    distinct(patient = Metadata_Biology_PatientTumor, tumor_type = Metadata_Biology_TumorType) %>%
    mutate(tumor_type = factor(tumor_type, levels = tumor_types)) %>%
    arrange(tumor_type, patient)
mean_matrix <- long_to_matrix(
    patient_means, "feature", "Metadata_Biology_PatientTumor", "mean_z",
    col_levels = patients$patient
)

variance_long <- variance %>%
    inner_join(features, by = "feature") %>%
    pivot_longer(names(level_labels), names_to = "level", values_to = "share") %>%
    mutate(level = factor(level_labels[level], levels = level_labels))

variance_plot <- (
    ggplot(variance_long, aes(x = share, y = feature_type, fill = level))
    + geom_boxplot(outlier.size = 0.5, outlier.alpha = 0.4, position = position_dodge2(reverse = TRUE))
    + scale_x_continuous(labels = function(x) paste0(100 * x, "%"), limits = c(0, 1))
    + scale_y_discrete(limits = rev)
    + scale_fill_manual(values = level_palette, name = NULL)
    + labs(
        x = "Share of a feature's DMSO variance", y = NULL,
        title = "Baseline variance"
    )
    + theme_manuscript(base_size = BASE_SIZE)
    + guides(fill = guide_legend(ncol = 1))
    + theme(legend.position = "bottom", panel.grid.minor = element_blank())
)

pick_features <- function(ranked, n) {
    #' The first n features of `ranked` that are not near-duplicates of one already picked.
    picked <- character(0)
    for (feature in ranked) {
        if (length(picked) == n) break
        r <- vapply(
            picked, function(p) abs(cor(mean_matrix[feature, ], mean_matrix[p, ])), numeric(1)
        )
        if (all(r <= MAX_CORRELATION)) picked <- c(picked, feature)
    }
    picked
}

between_block <- "Between tumor\ntypes"
picks <- list(pick_features(arrange(variance, desc(tumor_type))$feature, N_BETWEEN_TYPES))
names(picks) <- between_block
for (type in tumor_types) {
    ranked <- within_type %>%
        filter(Metadata_Biology_TumorType == type, p_adj_bh < Q_THRESHOLD) %>%
        arrange(desc(max_difference))
    picks[[paste("Within", type, sep = "\n")]] <- pick_features(ranked$feature, N_WITHIN_TYPE)
}
picks <- picks[lengths(picks) > 0]
row_features <- unlist(picks, use.names = FALSE)
row_block <- factor(rep(names(picks), lengths(picks)), levels = names(picks))
row_annotations <- features[match(row_features, features$feature), ]

patient_values <- mean_matrix[row_features, , drop = FALSE]
# every patient counts equally in the mean of its tumor type
type_values <- vapply(
    tumor_types,
    function(type) rowMeans(patient_values[, patients$tumor_type == type, drop = FALSE]),
    numeric(nrow(patient_values))
)

limit <- 2
value_col_fun <- colorRamp2(c(-limit, 0, limit), c("#2166AC", "white", "#B2182B"))
text_gp <- gpar(fontsize = BASE_SIZE - 2)
title_gp <- gpar(fontsize = BASE_SIZE, fontface = "bold")
legend_param <- list(title_gp = title_gp, labels_gp = text_gp, nrow = 2)
tumor_annotation <- function(values, show_legend) {
    HeatmapAnnotation(
        `Tumor type` = values, col = list(`Tumor type` = tumor_type_palette),
        show_legend = show_legend, show_annotation_name = FALSE,
        annotation_legend_param = c(list(at = tumor_types), legend_param)
    )
}

type_heatmap <- Heatmap(
    type_values,
    name = "type_mean", col = value_col_fun, show_heatmap_legend = FALSE,
    cluster_rows = FALSE, cluster_columns = FALSE,
    show_row_names = FALSE, column_names_gp = text_gp,
    top_annotation = tumor_annotation(tumor_types, FALSE),
    column_title = "Tumor type\nmean", column_title_gp = title_gp,
    rect_gp = gpar(col = "white"), width = unit(32, "mm")
)
patient_heatmap <- Heatmap(
    patient_values,
    name = "Mean DMSO z-score", col = value_col_fun, heatmap_legend_param = list(
        title_gp = title_gp, labels_gp = text_gp, direction = "horizontal", legend_width = unit(40, "mm")
    ),
    cluster_rows = FALSE, cluster_columns = FALSE,
    row_split = row_block, row_title_rot = 0, row_title_gp = title_gp, row_gap = unit(2.5, "mm"),
    column_split = patients$tumor_type, cluster_column_slices = FALSE,
    column_title_gp = title_gp, column_names_gp = text_gp,
    top_annotation = tumor_annotation(as.character(patients$tumor_type), TRUE),
    right_annotation = rowAnnotation(
        `Feature type` = row_annotations$feature_type,
        col = list(`Feature type` = feature_type_palette),
        show_annotation_name = FALSE, annotation_legend_param = legend_param
    ),
    row_labels = row_annotations$label, row_names_gp = text_gp,
    row_names_max_width = unit(95, "mm"),
    rect_gp = gpar(col = "white")
)
heatmap_grob <- grid.grabExpr(
    draw(
        type_heatmap + patient_heatmap,
        main_heatmap = 2, row_sub_title_side = "left", merge_legends = TRUE,
        heatmap_legend_side = "bottom", ht_gap = unit(5, "mm")
    ),
    width = PAGE_WIDTH * 0.72, height = HEATMAP_HEIGHT
)

scores <- arrow::read_parquet(scores_path)
drivers <- arrow::read_parquet(drivers_path) %>% filter(profile == "baseline_wells")
axis_labels <- pc_axis_labels(drivers)

plot_wells <- function(color_by, palette, color_title) {
    (
        ggplot(scores, aes(x = PC1, y = PC2, fill = .data[[color_by]]))
        + ggrastr::rasterise(
            geom_point(shape = 21, size = 3, colour = "grey20", stroke = 0.4),
            dpi = RASTER_DPI
        )
        + scale_fill_manual(values = palette, name = NULL)
        + labs(x = axis_labels[["PC1"]], y = axis_labels[["PC2"]], title = paste("DMSO wells by", color_title))
        + theme_manuscript(base_size = BASE_SIZE)
        + theme(panel.grid = element_blank(), legend.position = "none")
    )
}
plots <- Map(
    add_panel_tag,
    list(
        variance_plot,
        wrap_elements(full = heatmap_grob),
        plot_wells("Metadata_Biology_TumorType", tumor_type_palette, "tumor type"),
        plot_wells("Metadata_Biology_PatientTumor", patient_palette, "patient"),
        plot_pc_scree(drivers, BASE_SIZE),
        plot_pc_drivers(drivers, "Between wells of one patient", base_size = BASE_SIZE)
    ),
    TAGS, TAG_SIZE
)
pca_row <- (
    plots[[3]] | plots[[4]] | plots[[5]]
    # in the panel, the levels have the colours of the baseline variance plot beside it
    | (plots[[6]] + theme(legend.position = "none"))
)

feature_row <- (
    (plots[[1]] | plots[[2]])
    + plot_layout(widths = c(0.28, 0.72))
)
baseline_panel <- (
    (wrap_elements(full = feature_row) / wrap_elements(full = pca_row))
    + plot_layout(heights = c(HEATMAP_HEIGHT, PCA_HEIGHT))
)
save_plots_pdf(
    list(baseline_panel), baseline_panel_path,
    width = PAGE_WIDTH, height = HEATMAP_HEIGHT + PCA_HEIGHT
)
# every plot of the panel on a page of its own, without its letter; the scatters get the legends they share
# with panel B in the figure
plots[[3]] <- plots[[3]] + theme(legend.position = "right")
plots[[4]] <- plots[[4]] + theme(legend.position = "right")
save_plots_pdf(
    lapply(plots, function(p) p + labs(tag = NULL)), individual_plots_path,
    width = c(6, PAGE_WIDTH * 0.72, 7.5, 8, 6.5, 7.5), height = c(9, HEATMAP_HEIGHT, 6, 6.5, 6, 7)
)
