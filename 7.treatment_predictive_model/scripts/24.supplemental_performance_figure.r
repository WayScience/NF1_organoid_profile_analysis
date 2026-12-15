list_of_packages <- c("ggplot2", "dplyr", "tidyr", "arrow", "patchwork")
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

# Figure 5 and its supplement are built from the MLPs of the 3D ZEDProfiler
# single-cell profiles
PROFILE_SET <- "zedprofiler_sc_3D"
MODEL_FAMILY <- "mlp"
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- module_path(module_dir, "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

binary_hparam_search_path <- file.path(results_dir, "binary_hparam_search.parquet")
binary_summary_path <- file.path(results_dir, "binary_evaluation_summary.parquet")
performance_path <- file.path(results_dir, "one_vs_dmso_performance.parquet")
cross_test_path <- file.path(results_dir, "one_vs_dmso_cross_test.parquet")
supplemental_figure_path <- file.path(figures_dir, "supplemental_performance_figure.pdf")

base_size <- 18

binary_hparam_search_df <- read_parquet(binary_hparam_search_path) %>%
    filter(Metadata_model_scope == "per_patient") %>%
    mutate(patient_label = patient_label(Metadata_Biology_PatientTumor))
binary_training_panels <- lapply(names(binary_task_labels), function(task) {
    plot_hparam_search(
        filter(binary_hparam_search_df, Metadata_task == task),
        title = paste0(binary_task_labels[[task]], ": hyperparameter search"),
        facet_col = "patient_label", y_lab = "ROC AUC", base_size = base_size * 0.75
    )
})

binary_summary_df <- read_parquet(binary_summary_path)
binary_metric_panels <- lapply(names(score_labels), function(metric) {
    plot_binary_patient_metrics(binary_summary_df, metric, base_size = base_size)
})
# panels C and D below show one score each; a third would be dropped silently
stopifnot(length(binary_metric_panels) == 2)

performance_df <- read_parquet(performance_path)
shuffled_df <- read_shuffled_metrics(module_dir, PROFILE_SET)
# P(predicted as class) for both tasks, then mean P(class) for both tasks
panel_grid <- expand.grid(
    task = names(one_vs_dmso_task_labels), metric = names(model_score_labels), stringsAsFactors = FALSE
)
model_panels <- unname(Map(function(task, metric) {
    (
        plot_model_performance(
            performance_df, task, metric, shuffled_df = shuffled_df, base_size = base_size,
            title = paste0(one_vs_dmso_task_labels[[task]], ": each model on its own class")
        )
        + labs(subtitle = paste0(
            "Small points: patients. Diamonds, bold: all patients pooled. Ticks: no skill\n",
            "Open circles, italics: same models trained on shuffled features (mean of 5 shuffles)\n",
            model_score_notes[[metric]]
        ))
    )
}, panel_grid$task, panel_grid$metric))
panel_cross_test <- plot_cross_test_heatmap(
    read_parquet(cross_test_path), "treatment", "all_patients", "mean_probability", base_size = base_size,
    title = "Treatment + dose models tested on every treatment"
) + labs(subtitle = paste0(
    "Black outline: the treatment + dose the model was trained to detect\n",
    model_score_notes[["mean_probability"]], ". ", model_no_skill_notes[["mean_probability"]]))

width <- 30
height <- 52
options(repr.plot.width = width, repr.plot.height = height)

tag_theme <- theme(plot.tag = element_text(face = "bold", size = base_size * 1.6))
tagged <- function(plot, tag) plot + labs(tag = tag)

row_binary_curves <- wrap_plots(
    tagged(binary_training_panels[[1]], "A"), tagged(binary_training_panels[[2]], "B"), nrow = 1
) & tag_theme
row_binary_metrics <- wrap_plots(
    tagged(binary_metric_panels[[1]], "C"), tagged(binary_metric_panels[[2]], "D"), nrow = 1
) & tag_theme
row_models_p_predicted <- wrap_plots(
    tagged(model_panels[[1]], "E"), tagged(model_panels[[2]], "F"), nrow = 1
) & tag_theme
row_models_mean_probability <- wrap_plots(
    tagged(model_panels[[3]], "G"), tagged(model_panels[[4]], "H"), nrow = 1
) & tag_theme
row_cross_test <- tagged(panel_cross_test, "I") + tag_theme

supplemental_figure <- wrap_plots(
    wrap_elements(row_binary_curves),
    wrap_elements(row_binary_metrics),
    wrap_elements(row_models_p_predicted),
    wrap_elements(row_models_mean_probability),
    wrap_elements(row_cross_test),
    ncol = 1,
    heights = c(1.3, 1, 1.2, 1.2, 1.5)
)

supplemental_figure <- supplemental_figure + plot_annotation(
    title = provenance_label(PROFILE_SET, family = MODEL_FAMILY),
    theme = theme(plot.title = element_text(size = base_size * 1.4, face = "bold"))
)
# taller than ggsave's default 50-inch safety limit
ggsave(
    supplemental_figure_path, plot = supplemental_figure,
    width = width, height = height, dpi = 600, limitsize = FALSE
)
# display inline in Jupyter only: Rscript would print this very large
# figure to a small default device, which patchwork refuses
if (isTRUE(getOption("jupyter.in_kernel"))) {
    supplemental_figure
}
