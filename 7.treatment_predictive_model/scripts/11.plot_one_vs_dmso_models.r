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

performance_path <- file.path(results_dir, "one_vs_dmso_performance.parquet")
cross_test_path <- file.path(results_dir, "one_vs_dmso_cross_test.parquet")
confusion_path <- file.path(results_dir, "one_vs_dmso_target_confusion.parquet")
output_pdf_path <- file.path(figures_dir, "one_vs_dmso_models.pdf")

base_size <- 18

performance_df <- read_parquet(performance_path)
cross_test_df <- read_parquet(cross_test_path)
trained_note <- "Black outline: treatments the model was trained on. Grey: too few cells"

# every page is drawn once per score (P(predicted as class), then mean P(class))
task_grid <- expand.grid(
    task = names(one_vs_dmso_task_labels), metric = names(model_score_labels), stringsAsFactors = FALSE
)
score_note <- function(metric) paste0(model_score_notes[[metric]], "\n", model_no_skill_notes[[metric]])

performance_plots <- unname(Map(function(task, metric) {
    (
        plot_model_performance(
            performance_df, task, metric, base_size = base_size,
            title = paste0(one_vs_dmso_task_labels[[task]], ": each model on its own class")
        )
        + labs(subtitle = paste0(
            "Small points: patients. Diamonds and numbers: all patients pooled. Ticks: no skill\n",
            model_score_notes[[metric]]
        ))
    )
}, task_grid$task, task_grid$metric))
performance_plots

patient_plots <- unname(Map(function(task, metric) {
    (
        plot_patient_model_heatmap(
            performance_df, task, "per_patient", metric, base_size = base_size,
            title = paste0(one_vs_dmso_task_labels[[task]], ": one set of models per patient")
        )
        + labs(subtitle = paste0("Grey: too few cells of that class for a model. ", score_note(metric)))
    )
}, task_grid$task, task_grid$metric))
patient_plots

heatmap_grid <- expand.grid(
    scope = rev(names(scope_labels)), task = names(one_vs_dmso_task_labels), metric = names(model_score_labels),
    stringsAsFactors = FALSE
)
cross_test_plots <- unname(Map(function(task, scope, metric) {
    (
        plot_cross_test_heatmap(
            cross_test_df, task, scope, metric, base_size = base_size,
            title = paste0(
                one_vs_dmso_task_labels[[task]], " tested on every treatment (",
                tolower(scope_labels[[scope]]), ")"
            )
        )
        + labs(subtitle = paste0("Test cells, patients pooled. ", trained_note, "\n", score_note(metric)))
    )
}, heatmap_grid$task, heatmap_grid$scope, heatmap_grid$metric))
cross_test_plots

relation_labels <- c(
    trained = "Trained\ntreatment", other_dose = "Other dose,\nsame drug",
    same_target = "Other drug,\nsame target", other = "Other\ntarget"
)
transfer_df <- cross_test_df %>%
    filter(
        Metadata_task == "treatment", Metadata_Biology_PatientTumor == "pooled",
        Metadata_relation %in% names(relation_labels), !is.na(p_predicted)
    ) %>%
    select(
        Metadata_model, Metadata_model_scope, Metadata_relation,
        score_p_predicted = p_predicted, score_mean_probability = mean_probability,
        no_skill_p_predicted = p_predicted_no_skill, no_skill_mean_probability = mean_probability_no_skill
    ) %>%
    tidyr::pivot_longer(
        -starts_with("Metadata_"), names_to = c(".value", "metric"), names_pattern = "(score|no_skill)_(.*)"
    ) %>%
    # one value per model and relation, so models with many tested drugs do not dominate
    group_by(metric, Metadata_model, Metadata_model_scope, Metadata_relation) %>%
    summarise(across(c(score, no_skill), mean), .groups = "drop") %>%
    mutate(
        relation_label = factor(unname(relation_labels[Metadata_relation]), levels = unname(relation_labels)),
        scope_label = relabel_scope(Metadata_model_scope),
        model_group = if_else(
            sub("_[^_]+$", "", Metadata_model) %in% meki_treatments, "MEK1/2 inhibitor models", "Other models"
        )
    )
transfer_median_df <- transfer_df %>%
    group_by(metric, relation_label, scope_label, model_group) %>%
    summarise(across(c(score, no_skill), median), .groups = "drop")
transfer_plots <- lapply(names(model_score_labels), function(score_name) {
    median_df <- filter(transfer_median_df, metric == score_name)
    (
        ggplot(
            filter(transfer_df, metric == score_name),
            aes(x = relation_label, y = score, colour = scope_label)
        )
        + geom_errorbar(
            data = median_df, aes(ymin = no_skill, ymax = no_skill),
            width = 0.6, linetype = "dashed", colour = "grey20", linewidth = 0.8
        )
        + geom_line(aes(group = Metadata_model), colour = "grey75")
        + geom_point(size = 3, alpha = 0.8)
        + geom_text(
            data = median_df, aes(y = 1.05, label = sprintf("%.2f", score)),
            colour = "black", fontface = "bold", size = base_size / 3.5
        )
        + scale_colour_manual(values = scope_palette, guide = "none")
        + scale_y_continuous(limits = c(0, 1.07), breaks = seq(0, 1, 0.25))
        + facet_grid(scope_label ~ model_group)
        + labs(
            x = "Tested on", y = paste0("Test ", model_score_labels[[score_name]]),
            title = "Transfer of the treatment + dose models",
            subtitle = paste0(
                "One line per model (mean over the tested treatments of each group)\n",
                "Numbers: median over models. Dashed: median no-skill level\n", model_score_notes[[score_name]]
            )
        )
        + theme_manuscript(base_size = base_size)
        + theme(strip.text = element_text(face = "bold"), plot.subtitle = element_text(size = base_size * 0.8))
    )
})
transfer_plots

confusion_df <- read_parquet(confusion_path)
confusion_plots <- lapply(rev(names(scope_labels)), function(scope) {
    (
        plot_target_confusion(
            confusion_df, scope, base_size = base_size,
            title = paste0("Target / MOA models: true vs. predicted target (", tolower(scope_labels[[scope]]), ")")
        )
        + labs(subtitle = paste0(
            "Test cells, patients pooled. Predicted: the target whose model gives the highest probability ",
            "(DMSO if none exceeds 0.5)\nRows add up to 1. Black outline: correct calls"
        ))
    )
})
confusion_plots

save_plots_pdf(
    lapply(
        c(performance_plots, patient_plots, cross_test_plots, transfer_plots, confusion_plots),
        add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY
    ),
    output_pdf_path,
    width = c(rep(16, 4), rep(c(20, 15), 2), rep(22, 8), rep(16, 4)),
    height = c(rep(c(11, 8), 2), rep(10, 4), rep(c(14, 14, 10, 10), 2), rep(11, 2), rep(12, 2))
)
