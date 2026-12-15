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

metrics_path <- file.path(results_dir, "scope_comparison_metrics.parquet")
tests_path <- file.path(results_dir, "scope_comparison_tests.parquet")
tuning_vs_test_path <- file.path(results_dir, "scope_comparison_tuning_vs_test.parquet")
output_pdf_path <- file.path(figures_dir, "scope_comparison.pdf")

base_size <- 18
task_labels <- c(
    cytotoxic = "Cytotoxic vs. DMSO",
    meki = "MEKi vs. DMSO",
    treatment = "Treatment + dose models (mean over models)",
    target = "Target models (mean over models)"
)

metrics_df <- read_parquet(metrics_path) %>%
    mutate(
        task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
        scope_label = relabel_scope(Metadata_model_scope),
        Metadata_split = factor(Metadata_split, levels = c("train", "test"))
    )
tests_df <- read_parquet(tests_path) %>%
    mutate(
        task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
        label = sprintf("Wilcoxon p = %.3g\nper patient better: %d / %d", wilcoxon_p, n_per_patient_better, n_patients)
    )
tuning_vs_test_df <- read_parquet(tuning_vs_test_path) %>%
    filter(!is.na(test_roc_auc)) %>%
    mutate(
        task_label = factor(unname(one_vs_dmso_task_labels[Metadata_task]), levels = unname(one_vs_dmso_task_labels)),
        scope_label = relabel_scope(Metadata_model_scope)
    )

patient_test_df <- metrics_df %>%
    filter(Metadata_split == "test", Metadata_Biology_PatientTumor != "pooled")

# rows with a score: each score belongs to the cytotoxic / MEKi models or to
# the one-vs-DMSO models
scored_rows <- function(df, metric) filter(df, !is.na(.data[[metric]]))

# the two scopes score the same cells, so they share one no-skill level (for
# P(predicted as class) the level differs slightly between scopes; the median is drawn)
no_skill_medians <- function(metric) {
    scored_rows(patient_test_df, metric) %>%
        group_by(task_label) %>%
        summarise(no_skill = median(.data[[paste0(metric, "_no_skill")]]), .groups = "drop")
}

paired_plots <- lapply(names(all_score_labels), function(metric) {
    (
        ggplot(scored_rows(patient_test_df, metric), aes(x = scope_label, y = .data[[metric]]))
        + geom_hline(data = no_skill_medians(metric), aes(yintercept = no_skill), linetype = "dashed")
        + geom_line(aes(group = Metadata_Biology_PatientTumor), colour = "grey60")
        + geom_point(size = 3)
        + geom_text(
            data = filter(tests_df, Metadata_metric == metric),
            aes(x = 1.5, y = Inf, label = label),
            vjust = 1.2,
            size = base_size / 5,
            inherit.aes = FALSE
        )
        + facet_wrap(~task_label, nrow = 1, labeller = label_wrap_gen(26))
        + scale_x_discrete(labels = scales::label_wrap(12))
        + scale_y_continuous(expand = expansion(mult = c(0.05, 0.3)))
        + labs(
            x = NULL,
            y = paste("Test", all_score_labels[[metric]]),
            title = "Same test cells, one line per patient (dashed = no skill, median over patients)"
        )
        + theme_manuscript(base_size = base_size)
    )
})
paired_plots

pooled_plots <- lapply(names(all_score_labels), function(metric) {
    (
        ggplot(
            metrics_df %>% filter(Metadata_Biology_PatientTumor == "pooled") %>% scored_rows(metric),
            aes(x = scope_label, y = .data[[metric]], fill = Metadata_split)
        )
        + geom_col(position = position_dodge(width = 0.8, preserve = "single"), width = 0.75)
        + geom_text(
            aes(label = sprintf("%.2f", .data[[metric]])),
            position = position_dodge(width = 0.8, preserve = "single"),
            vjust = -0.3,
            size = base_size / 5
        )
        + facet_wrap(~task_label, nrow = 1, labeller = label_wrap_gen(26))
        + scale_x_discrete(labels = scales::label_wrap(12))
        + scale_fill_manual(values = c(train = "grey70", test = "grey20"))
        + scale_y_continuous(limits = c(0, 1.08))
        + labs(
            x = NULL,
            y = all_score_labels[[metric]],
            fill = NULL,
            title = "All patients' cells pooled"
        )
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom")
    )
})
pooled_plots

tuning_plot <- (
    ggplot(tuning_vs_test_df, aes(x = cv_roc_auc, y = test_roc_auc, colour = scope_label))
    + geom_abline(slope = 1, intercept = 0, linetype = "dashed")
    + geom_point(size = 2, alpha = 0.6)
    + scale_colour_manual(values = scope_palette, guide = "none")
    + facet_grid(scope_label ~ task_label)
    + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
    + labs(
        x = "Random-cell CV ROC AUC (train cells)",
        y = paste0("Test ROC AUC (", test_unit_label, ")"),
        title = "One-vs-DMSO models: tuning vs. test (one point per model)"
    )
    + theme_manuscript(base_size = base_size)
    + theme(strip.text = element_text(face = "bold"))
)
tuning_plot

save_plots_pdf(
    lapply(c(paired_plots, pooled_plots, list(tuning_plot)), add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY),
    output_pdf_path,
    width = c(rep(14, 8), 12),
    height = c(rep(8, 8), 12)
)
