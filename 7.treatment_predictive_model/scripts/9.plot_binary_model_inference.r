list_of_packages <- c("ggplot2", "dplyr", "tidyr", "arrow", "ggrastr")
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

# profile (featurization) set and model family to plot - set
# TREATMENT_MODEL_PROFILE_SET / TREATMENT_MODEL_FAMILY to override; default to
# the MLPs of the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", "zedprofiler_sc_3D")
MODEL_FAMILY <- Sys.getenv("TREATMENT_MODEL_FAMILY", "mlp")
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- module_path(module_dir, "figures", PROFILE_SET, MODEL_FAMILY)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

inference_path <- file.path(results_dir, "binary_all_treatments_inference.parquet")
per_patient_treatment_summary_path <- file.path(
    results_dir, "binary_per_patient_treatment_summary.parquet"
)
output_pdf_path <- file.path(figures_dir, "binary_inference.pdf")

inference_df <- read_parquet(inference_path) %>%
    mutate(
        Metadata_Experiment_Treatment = factor(
            Metadata_Experiment_Treatment, levels = treatment_levels(Metadata_Experiment_Treatment)
        ),
        task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))
    )
per_patient_treatment_summary_df <- read_parquet(per_patient_treatment_summary_path)
head(inference_df)

options(repr.plot.width = 22, repr.plot.height = 15)

heatmap_plot <- plot_binary_inference_heatmap(
    per_patient_treatment_summary_df,
    title = "Mean predicted probability per patient x treatment + dose"
)
heatmap_plot

options(repr.plot.width = 28, repr.plot.height = 9)

probability_scatter_plot <- plot_binary_probability_scatter(
    per_patient_treatment_summary_df,
    title = "Cytotoxic-like vs. MEKi-like probability by tumor type"
)
probability_scatter_plot

options(repr.plot.width = 18, repr.plot.height = 11)

probability_by_treatment_plot <- (
    ggplot(
        inference_df,
        aes(
            x = Metadata_Experiment_Treatment, y = Metadata_predicted_probability,
            fill = Metadata_Experiment_Treatment
        )
    )
    + geom_violin(scale = "width", alpha = 0.7, linewidth = 0.3)
    + geom_boxplot(width = 0.12, outlier.shape = NA, fill = "white", alpha = 0.6)
    + scale_fill_manual(values = custom_treatment_palette, guide = "none")
    + facet_wrap(~task_label, ncol = 1)
    + labs(x = NULL, y = "Predicted probability (positive class)", title = "Predicted probability by treatment (all patients, all cells)")
    + theme_manuscript(base_size = 16, x_text = "angled")
)
probability_by_treatment_plot

options(repr.plot.width = 20, repr.plot.height = 16)

probability_vs_distance_plots <- lapply(names(binary_task_labels), function(task) {
    (
        ggplot(
            filter(inference_df, Metadata_task == task),
            aes(
                x = Metadata_distance_from_dmso_centroid,
                y = Metadata_predicted_probability,
                colour = Metadata_Experiment_Treatment
            )
        )
        + rasterise(geom_point(size = 0.4, alpha = 0.3), dpi = 600)
        + geom_hline(yintercept = 0.5, linetype = "dashed", colour = "grey40")
        + scale_colour_manual(values = custom_treatment_palette, guide = "none")
        + facet_wrap(~Metadata_Experiment_Treatment, scales = "free_x")
        + labs(
            x = "Distance from DMSO centroid (standardized feature space)",
            y = "Predicted probability (positive class)",
            title = paste0(binary_task_labels[[task]], ": predicted probability vs. distance from DMSO")
        )
        + theme_manuscript(base_size = 14)
    )
})
probability_vs_distance_plots

save_plots_pdf(
    lapply(c(list(heatmap_plot, probability_scatter_plot, probability_by_treatment_plot), probability_vs_distance_plots), add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY),
    output_pdf_path,
    width = c(22, 28, 18, 20, 20),
    height = c(15, 9, 11, 16, 16)
)
