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

# profile (featurization) set and model family to plot - set
# TREATMENT_MODEL_PROFILE_SET / TREATMENT_MODEL_FAMILY to override; default to
# the MLPs of the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", "zedprofiler_sc_3D")
MODEL_FAMILY <- Sys.getenv("TREATMENT_MODEL_FAMILY", "mlp")
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- module_path(module_dir, "figures", PROFILE_SET, MODEL_FAMILY)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

metrics_path <- file.path(results_dir, "leave_one_patient_out_metrics.parquet")
tests_path <- file.path(results_dir, "leave_one_patient_out_tests.parquet")
output_pdf_path <- file.path(figures_dir, "leave_one_patient_out.pdf")

base_size <- 18
trained_on_labels <- c(
    leave_one_patient_out = "Other patients\n(never saw\nthis patient)", all_patients = "All patients",
    per_patient = "This patient\nonly"
)
trained_on_palette <- setNames(c("#B2182B", "#3B6FA0", "#E08214"), unname(trained_on_labels))
task_labels <- c(
    cytotoxic = "Cytotoxic vs. DMSO", meki = "MEKi vs. DMSO",
    target = "Target models", treatment = "Treatment + dose models"
)
scope_note <- "Same test cells of the same patient for all three kinds of models"
# the held-out patient still shaped the feature space (see step 5)
normalization_note <- paste(
    "The profiles were normalized, and their features selected, before this",
    "module and with every patient, so a held-out patient still shaped the",
    "feature space"
)
split_label <- "whole patients left out (\"never saw\" models); others: random 70/30 single-cell split"

add_labels <- function(df) {
    mutate(df, task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)))
}
metrics_df <- add_labels(read_parquet(metrics_path)) %>%
    mutate(trained_on = factor(
        unname(trained_on_labels[Metadata_model_scope]), levels = unname(trained_on_labels)
    ))
tests_df <- add_labels(read_parquet(tests_path))
tumor_df <- metrics_df %>%
    group_by(task_label, Metadata_task, trained_on, Metadata_Biology_PatientTumor) %>%
    summarise(across(all_of(c("roc_auc", names(all_score_labels))), mean), .groups = "drop")
tumor_colours <- patient_palette[sort(unique(tumor_df$Metadata_Biology_PatientTumor))]
names(tumor_colours) <- patient_label(names(tumor_colours))

plot_trained_on <- function(tasks, metric, y_lab, chance = NULL, title = NULL) {
    plot_df <- tumor_df %>%
        filter(Metadata_task %in% tasks, !is.na(.data[[metric]])) %>%
        mutate(score = .data[[metric]], patient_label = patient_label(Metadata_Biology_PatientTumor))
    median_df <- plot_df %>%
        group_by(task_label, trained_on) %>%
        summarise(score = median(score), .groups = "drop")
    note_df <- tests_df %>%
        filter(Metadata_task %in% tasks, Metadata_metric == metric, Metadata_compared_with == "all_patients") %>%
        mutate(note = sprintf(
            "Never saw vs. all patients:\nbetter in %d of %d tumors, p = %.2g",
            n_leave_one_patient_out_better, n_tumors, wilcoxon_p
        ))
    (
        ggplot(plot_df, aes(x = trained_on, y = score))
        + (if (!is.null(chance)) geom_hline(yintercept = chance, linetype = "dashed", colour = "grey30"))
        + geom_line(aes(group = patient_label, colour = patient_label), alpha = 0.6, linewidth = 0.8)
        + geom_point(aes(colour = patient_label), size = 2.5)
        + geom_crossbar(
            data = median_df, aes(ymin = score, ymax = score, fill = trained_on), width = 0.55, linewidth = 0.9,
            show.legend = FALSE
        )
        + geom_text(
            data = median_df, aes(y = 1.06, label = sprintf("%.2f", score)), fontface = "bold", size = base_size / 3.3
        )
        + geom_text(
            data = note_df, aes(x = 2, y = 1.17, label = note), size = base_size / 4.6, lineheight = 0.9
        )
        + scale_colour_manual(values = tumor_colours, name = NULL)
        + scale_y_continuous(limits = c(0, 1.22), breaks = seq(0, 1, 0.25))
        + facet_wrap(~task_label, nrow = 1)
        + labs(x = "Models trained on", y = y_lab, title = title)
        + theme_manuscript(base_size = base_size)
        + theme(
            strip.text = element_text(face = "bold"), axis.text.x = element_text(size = base_size * 0.75),
            panel.grid.major.x = element_blank(), plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}
overview_plot <- plot_trained_on(
    names(task_labels), "roc_auc", "Test ROC AUC", chance = 0.5,
    title = "Do the models work on a patient they never saw?"
) + labs(subtitle = paste0(
    scope_note, ". Lines: tumors (mean over the models of a task). Bars and numbers: median over tumors. Dashed: chance\n",
    normalization_note
))
binary_tasks <- names(binary_task_labels)
module_scores_plot <- wrap_plots(
    plot_trained_on(binary_tasks, "average_precision", "Test PR AUC"),
    plot_trained_on(binary_tasks, "f1", "Test F1"),
    plot_trained_on(names(one_vs_dmso_task_labels), "p_predicted", "Test P(predicted as class)"),
    plot_trained_on(names(one_vs_dmso_task_labels), "mean_probability", "Test Mean P(class)"),
    ncol = 2, guides = "collect"
) + plot_annotation(
    title = "The other test scores of the module", subtitle = paste0(
        scope_note, ". Lines: tumors. Bars and numbers: median over tumors\n",
        "The no-skill level of PR AUC and F1 depends on the share of treated cells, so it differs between patients\n",
        normalization_note
    ),
    theme = theme(
        plot.title = element_text(size = base_size * 1.2, face = "bold"),
        plot.subtitle = element_text(size = base_size * 0.85)
    )
)
overview_plot
module_scores_plot

unseen_df <- metrics_df %>%
    filter(Metadata_model_scope == "leave_one_patient_out") %>%
    mutate(patient_label = factor(
        patient_label(Metadata_Biology_PatientTumor), levels = rev(patient_label_levels(Metadata_Biology_PatientTumor))
    ))
plot_unseen_heatmap <- function(df, title) {
    model_means <- df %>%
        group_by(task_label, model_label) %>%
        summarise(roc_auc = mean(roc_auc), .groups = "drop") %>%
        mutate(patient_label = factor("Mean", levels = c("Mean", levels(df$patient_label))))
    plot_df <- bind_rows(
        mutate(df, patient_label = factor(patient_label, levels = c("Mean", levels(df$patient_label)))), model_means
    )
    # best models first
    model_order <- model_means %>% arrange(desc(roc_auc)) %>% pull(model_label) %>% as.character() %>% unique()
    (
        ggplot(plot_df, aes(x = factor(model_label, levels = model_order), y = patient_label, fill = roc_auc))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_text(
            aes(
                label = sub("^0", "", sprintf("%.2f", roc_auc)),
                colour = if_else(abs(roc_auc - 0.5) > 0.35, "white", "black"),
                fontface = if_else(patient_label == "Mean", "bold", "plain")
            ),
            size = base_size / 4.2
        )
        + geom_hline(yintercept = 1.5, linewidth = 1.2)
        # ROC AUC has a fixed chance level, so a diverging scale fits
        + scale_fill_gradient2(
            low = direction_palette[["down"]], mid = "white", high = direction_palette[["up"]], midpoint = 0.5,
            limits = c(0, 1), name = "Test\nROC AUC\n(0.5 =\nchance)\n",
            guide = guide_colourbar(barheight = unit(2.2, "in"))
        )
        + scale_colour_identity()
        + facet_grid(~task_label, scales = "free_x", space = "free_x")
        + labs(
            x = "Model (trained on the other patients)", y = "Patient the model never saw", title = title,
            subtitle = paste0("Blank: too few cells. Columns: best mean first\n", normalization_note)
        )
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            panel.grid = element_blank(), strip.text = element_text(face = "bold"), strip.clip = "off",
            plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}
control_names <- c(cytotoxic = "Cytotoxic", meki = "MEKi")
model_display <- function(task, model) {
    case_when(
        task == "treatment" ~ pretty_treatment_dose(model), task == "target" ~ pretty_target(model),
        TRUE ~ unname(control_names[task])
    )
}
target_heatmap <- plot_unseen_heatmap(
    unseen_df %>%
        filter(Metadata_task != "treatment") %>%
        mutate(
            model_label = model_display(Metadata_task, Metadata_model),
            task_label = factor(
                if_else(Metadata_task == "target", "Target models", "Controls"), levels = c("Controls", "Target models")
            )
        ),
    "Control and target models on a patient they never saw"
)
treatment_heatmap <- plot_unseen_heatmap(
    unseen_df %>%
        filter(Metadata_task == "treatment") %>%
        mutate(model_label = model_display(Metadata_task, Metadata_model)),
    "Treatment + dose models on a patient they never saw"
)
target_heatmap
treatment_heatmap

model_df <- metrics_df %>%
    mutate(model_label = model_display(Metadata_task, Metadata_model)) %>%
    # the tumor count labels the model, so it must not depend on the scope:
    # one differing count would split a model into two rows of the plot
    group_by(task_label, Metadata_task, model_label) %>%
    mutate(model_label = paste0(
        model_label, " (", n_distinct(Metadata_Biology_PatientTumor), ")"
    )) %>%
    group_by(task_label, Metadata_task, model_label, trained_on, Metadata_model_scope) %>%
    summarise(roc_auc = mean(roc_auc), .groups = "drop")
dependence_plot <- wrap_plots(lapply(c("target", "treatment"), function(task) {
    df <- filter(model_df, if (task == "target") Metadata_task != "treatment" else Metadata_task == "treatment")
    model_order <- df %>%
        filter(Metadata_model_scope == "leave_one_patient_out") %>%
        arrange(roc_auc) %>%
        pull(model_label)
    (
        ggplot(df, aes(x = roc_auc, y = factor(model_label, levels = model_order)))
        + geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey30")
        + geom_line(aes(group = model_label), colour = "grey70", linewidth = 1.1)
        + geom_point(aes(colour = trained_on), size = 4)
        + scale_colour_manual(values = trained_on_palette, name = "Trained on")
        + scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
        + labs(x = "Test ROC AUC (mean over tumors)", y = NULL, title = if (task == "target") {
            "Control and target models"
        } else {
            "Treatment + dose models"
        })
        + theme_manuscript(base_size = base_size)
        + theme(legend.key.height = unit(0.8, "in"))
    )
}), nrow = 1, guides = "collect") + plot_annotation(
    title = "How much does each model depend on having seen the patient?",
    subtitle = paste0(scope_note, ". Parentheses: tumors. Dashed: chance\n", normalization_note),
    theme = theme(
        plot.title = element_text(size = base_size * 1.2, face = "bold"),
        plot.subtitle = element_text(size = base_size * 0.85)
    )
)
dependence_plot

save_plots_pdf(
    lapply(
        list(overview_plot, module_scores_plot, target_heatmap, treatment_heatmap, dependence_plot),
        add_provenance, profile_set = PROFILE_SET, split_label = split_label, family = MODEL_FAMILY
    ),
    output_pdf_path,
    width = c(24, 26, 19, 24, 24), height = c(10, 18, 10, 11, 12)
)
