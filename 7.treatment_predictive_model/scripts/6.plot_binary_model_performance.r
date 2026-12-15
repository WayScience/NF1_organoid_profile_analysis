list_of_packages <- c("ggplot2", "dplyr", "tidyr", "arrow")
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

hparam_search_path <- file.path(results_dir, "binary_hparam_search.parquet")
pr_curve_path <- file.path(results_dir, "binary_pr_curve_points.parquet")
summary_path <- file.path(results_dir, "binary_evaluation_summary.parquet")
predictions_path <- file.path(results_dir, "binary_predictions.parquet")
output_pdf_path <- file.path(figures_dir, "binary_performance.pdf")

positive_class_labels <- c(cytotoxic = "Cytotoxic", meki = "MEKi")

options(repr.plot.width = 16, repr.plot.height = 11)

hparam_search_df <- read_parquet(hparam_search_path) %>%
    filter(Metadata_model_scope == "per_patient") %>%
    mutate(patient_label = patient_label(Metadata_Biology_PatientTumor))

hparam_search_plots <- lapply(names(binary_task_labels), function(task) {
    plot_hparam_search(
        filter(hparam_search_df, Metadata_task == task),
        title = paste0(binary_task_labels[[task]], ": per-patient hyperparameter search"),
        facet_col = "patient_label", y_lab = "ROC AUC"
    )
})
hparam_search_plots

options(repr.plot.width = 14, repr.plot.height = 8)

pr_curve_df <- read_parquet(pr_curve_path)
pr_curve_plots <- lapply(c("test", "train"), function(split) {
    plot_binary_pr_curves(
        filter(pr_curve_df, Metadata_split == split),
        title = paste0("Precision-recall curves (", tolower(split_labels[[split]]), " cells)")
    )
})
pr_curve_plots

options(repr.plot.width = 14, repr.plot.height = 9)

summary_df <- read_parquet(summary_path)
patient_metric_plots <- lapply(names(score_labels), function(metric) {
    plot_binary_patient_metrics(summary_df, metric)
})
patient_metric_plots

options(repr.plot.width = 12, repr.plot.height = 7)

predictions_df <- read_parquet(predictions_path) %>%
    filter(Metadata_model_scope == "per_patient")
binary_confusion_plots <- lapply(names(binary_task_labels), function(task) {
    class_names <- c("DMSO", positive_class_labels[[task]])
    task_predictions_df <- predictions_df %>%
        filter(Metadata_task == task) %>%
        mutate(
            Metadata_true_label = class_names[Metadata_true_label + 1],
            Metadata_predicted_label = class_names[Metadata_predicted_label + 1]
        )
    plot_confusion_matrix(
        build_confusion_df(task_predictions_df, class_levels = class_names),
        title = binary_task_labels[[task]], label_size = 12
    )
})
binary_confusion_plots

all_plots <- c(hparam_search_plots, pr_curve_plots, patient_metric_plots, binary_confusion_plots)
save_plots_pdf(
    lapply(all_plots, add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY), output_pdf_path,
    width = c(16, 16, 14, 14, 14, 14, 12, 12),
    height = c(11, 11, 8, 8, 9, 9, 7, 7)
)
