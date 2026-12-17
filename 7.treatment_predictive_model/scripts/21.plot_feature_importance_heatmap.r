list_of_packages <- c("ggplot2", "dplyr", "tidyr", "arrow", "ComplexHeatmap", "circlize")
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
module_dir <- file.path(root_dir, "7.treatment_predictive_model")
source(file.path(root_dir, "utils", "r_plot_themes.r"))
source(file.path(root_dir, "utils", "r_plot_funcs.r"))
source(file.path(module_dir, "utils", "model_plot_funcs.r"))

# profile (featurization) set to plot - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", "zedprofiler_sc_3D")
MODEL_FAMILY <- "elastic_net"
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- module_path(module_dir, "figures", PROFILE_SET, MODEL_FAMILY)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

importances_path <- file.path(results_dir, "patient_treatment_feature_importances.parquet")
output_pdf_path <- file.path(figures_dir, "feature_importance_heatmap.pdf")

MAX_COLOUR <- 0.5 # relative coefficient at which the colour saturates

importances_df <- read_parquet(importances_path) %>%
    mutate(model = paste(Metadata_Biology_PatientTumor, Metadata_Experiment_Treatment, Metadata_Experiment_Dose))
wide_df <- importances_df %>%
    select(Metadata_feature, model, relative_coefficient) %>%
    pivot_wider(names_from = model, values_from = relative_coefficient)
importance_matrix <- as.matrix(wide_df[, -1])
rownames(importance_matrix) <- wide_df$Metadata_feature
# a feature that no model selected would be an entirely white row
selected <- rowSums(importance_matrix != 0) > 0
importance_matrix <- importance_matrix[selected, , drop = FALSE]
# a model that selected no feature is an all-white column that correlates with
# nothing: it would sit at distance 1 from every model and still be counted
used <- colSums(importance_matrix != 0) > 0
importance_matrix <- importance_matrix[, used, drop = FALSE]
models_df <- importances_df %>%
    distinct(
        model, Metadata_Biology_PatientTumor, Metadata_Experiment_Treatment, Metadata_Experiment_Dose,
        Metadata_Experiment_Target
    ) %>%
    mutate(
        tumor_type = unname(
            tumor_type_lookup_for(Metadata_Biology_PatientTumor, root_dir)[Metadata_Biology_PatientTumor]
        ),
        # the shared palette breaks the longest target name over two lines
        target = factor(
            gsub("histamine H1 receptor", "histamine H1\nreceptor", Metadata_Experiment_Target),
            levels = setdiff(custom_MOA_order, "Control")
        ),
        dose = paste0(Metadata_Experiment_Dose, "uM"),
        label = paste0(
            Metadata_Biology_PatientTumor, "  ", Metadata_Experiment_Treatment, " ", Metadata_Experiment_Dose, " \u00b5M"
        )
    )
models_df <- models_df[match(colnames(importance_matrix), models_df$model), ]
features_df <- importances_df %>%
    distinct(Metadata_feature, Metadata_compartment, Metadata_channel, Metadata_feature_type) %>%
    mutate(channel = if_else(grepl("-", Metadata_channel), "Two channels", Metadata_channel))
features_df <- features_df[match(rownames(importance_matrix), features_df$Metadata_feature), ]
cat(
    nrow(importance_matrix), "features x", ncol(importance_matrix), "models;",
    sum(!selected), "features and", sum(!used), "models dropped as empty\n"
)

correlation_distance <- function(m) {
    # rows of m; a constant row correlates with nothing
    similarity <- suppressWarnings(cor(t(m)))
    similarity[is.na(similarity)] <- 0
    diag(similarity) <- 1
    as.dist(1 - similarity)
}
model_distance <- as.matrix(correlation_distance(t(importance_matrix)))
diag(model_distance) <- Inf
nearest <- apply(model_distance, 1, which.min)
share_same <- function(group) {
    group <- as.character(group)
    expected <- mean((table(group)[group] - 1) / (length(group) - 1))
    sprintf("%.0f%% (chance %.0f%%)", 100 * mean(group[nearest] == group), 100 * expected)
}
nearest_note <- paste0(
    "Most similar other model is from the same patient: ", share_same(models_df$Metadata_Biology_PatientTumor),
    "; has the same target: ", share_same(models_df$target)
)
cat(nearest_note, "\n")

value_colours <- colorRamp2(
    c(-MAX_COLOUR, 0, MAX_COLOUR), c(direction_palette[["down"]], "white", direction_palette[["up"]])
)
present <- function(palette, values) palette[names(palette) %in% as.character(values)]
compartment_colours <- c(sc_compartment_palette, Nucleocentric = "#777777")
channel_colours_all <- c(channel_palette, Brightfield = "#FDBF6F", `Two channels` = "#333333")
annotation_text <- gpar(fontsize = 16, fontface = "bold")
legend_text <- list(title_gp = gpar(fontsize = 16, fontface = "bold"), labels_gp = gpar(fontsize = 14))

draw_importance_heatmap <- function(title, column_split = NULL) {
    top_annotation <- HeatmapAnnotation(
        Patient = models_df$Metadata_Biology_PatientTumor, `Tumor type` = models_df$tumor_type,
        Target = models_df$target, Dose = models_df$dose,
        col = list(
            Patient = present(patient_palette, models_df$Metadata_Biology_PatientTumor),
            `Tumor type` = present(tumor_type_palette, models_df$tumor_type),
            Target = present(custom_MOA_palette, models_df$target),
            Dose = present(dose_label_palette, models_df$dose)
        ),
        annotation_name_gp = annotation_text, annotation_legend_param = legend_text,
        simple_anno_size = unit(0.3, "in")
    )
    left_annotation <- rowAnnotation(
        Compartment = features_df$Metadata_compartment, Channel = features_df$channel,
        `Feature type` = features_df$Metadata_feature_type,
        col = list(
            Compartment = present(compartment_colours, features_df$Metadata_compartment),
            Channel = present(channel_colours_all, features_df$channel),
            `Feature type` = present(importance_type_palette, features_df$Metadata_feature_type)
        ),
        annotation_name_gp = annotation_text, annotation_legend_param = legend_text,
        simple_anno_size = unit(0.3, "in")
    )
    heatmap <- Heatmap(
        importance_matrix, name = "Relative coefficient", col = value_colours,
        cluster_rows = hclust(correlation_distance(importance_matrix), method = "ward.D2"),
        clustering_distance_columns = correlation_distance, clustering_method_columns = "ward.D2",
        column_split = column_split, cluster_column_slices = FALSE,
        column_title_gp = gpar(fontsize = 15, fontface = "bold"), column_title_rot = if (is.null(column_split)) 0 else 45,
        column_gap = unit(0.08, "in"), border = "grey60",
        row_labels = pretty_feature(rownames(importance_matrix)), column_labels = models_df$label,
        row_names_gp = gpar(fontsize = 7), column_names_gp = gpar(fontsize = 9),
        row_names_max_width = unit(5, "in"), column_names_max_height = unit(4, "in"),
        row_dend_width = unit(1.5, "in"), column_dend_height = unit(1.5, "in"),
        top_annotation = top_annotation, left_annotation = left_annotation,
        heatmap_legend_param = c(
            legend_text, list(at = c(-MAX_COLOUR, 0, MAX_COLOUR), legend_height = unit(2, "in"),
            labels = c(paste0("\u2264 -", MAX_COLOUR), "0", paste0("\u2265 ", MAX_COLOUR)))
        ),
        use_raster = FALSE
    )
    draw(
        heatmap, merge_legends = TRUE, padding = unit(c(0.6, 0.3, 0.3, 0.3), "in"),
        column_title = paste0(title, "\n", nearest_note), column_title_gp = gpar(fontsize = 22, fontface = "bold")
    )
    grid.text(
        provenance_label(PROFILE_SET, family = MODEL_FAMILY), x = unit(1, "npc") - unit(0.3, "in"),
        y = unit(0.3, "in"), just = "right", gp = gpar(fontsize = 14, fontface = "bold")
    )
}

patient_split <- factor(
    models_df$Metadata_Biology_PatientTumor,
    levels = sub(" .*$", "", patient_label_levels(models_df$Metadata_Biology_PatientTumor))
)
# all features are named, so the pages are tall; cairo_pdf for the symbols
cairo_pdf(output_pdf_path, width = 34, height = 54, onefile = TRUE, fallback_resolution = 600)
draw_importance_heatmap("Importance of every feature in every patient x treatment model")
draw_importance_heatmap("Importance of every feature in every patient x treatment model, split by patient", column_split = patient_split)
draw_importance_heatmap("Importance of every feature in every patient x treatment model, split by target", column_split = droplevels(models_df$target))
invisible(dev.off())
