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

# profile (featurization) set to plot - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", "zedprofiler_sc_3D")
MODEL_FAMILY <- "elastic_net"
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- module_path(module_dir, "figures", PROFILE_SET, MODEL_FAMILY)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

importances_path <- file.path(results_dir, "feature_importances.parquet")
output_pdf_path <- file.path(figures_dir, "feature_importances.pdf")

base_size <- 18
TOP_N <- 25 # features shown for the cytotoxic and MEKi models
TOP_N_PER_MODEL <- 3 # features each one-vs-DMSO model adds to its heatmap

importances_df <- read_parquet(importances_path)
all_patients_df <- filter(importances_df, Metadata_model_scope == "all_patients")
feature_note <- if (any(importances_df$Metadata_is_embedding)) {
    "Features are embedding dimensions: only their compartment and channel can be interpreted"
} else {
    "Correlated features share their weight or stand in for each other"
}

options(repr.plot.width = 17, repr.plot.height = 13)

top_feature_plots <- lapply(names(binary_task_labels), function(task) {
    task_df <- filter(all_patients_df, Metadata_task == task)
    (
        plot_top_features(
            task_df, top_n = TOP_N, base_size = base_size,
            title = paste0(binary_task_labels[[task]], ": most important features (all patients)")
        )
        + labs(subtitle = sprintf(
            paste0(
                "Test PR AUC %.2f (no skill %.2f, shuffled features %.2f). %d of %d features selected\n",
                "Dashed: largest coefficient with shuffled features. %s"
            ),
            task_df$average_precision[1], task_df$average_precision_no_skill[1],
            task_df$average_precision_shuffled[1], task_df$n_selected[1], nrow(task_df), feature_note
        ))
    )
})
top_feature_plots

options(repr.plot.width = 18, repr.plot.height = 13)

patient_feature_plots <- lapply(names(binary_task_labels), function(task) {
    task_df <- filter(importances_df, Metadata_task == task)
    top_features <- task_df %>%
        filter(Metadata_model_scope == "all_patients", rank <= TOP_N) %>%
        arrange(desc(coefficient)) %>%
        pull(Metadata_feature)
    patients <- setdiff(unique(task_df$Metadata_Biology_PatientTumor), "pooled")
    task_df <- mutate(task_df, patient_label = factor(
        if_else(
            Metadata_Biology_PatientTumor == "pooled", "All patients",
            patient_label(Metadata_Biology_PatientTumor)
        ),
        levels = c("All patients", patient_label_levels(patients))
    ))
    (
        plot_importance_heatmap(
            task_df, top_features, "patient_label", "Model", base_size = base_size,
            title = paste0(binary_task_labels[[task]], ": the all-patient model's top features in each patient's model")
        )
        + labs(subtitle = paste0("White: feature not selected. ", feature_note))
    )
})
patient_feature_plots

options(repr.plot.width = 22, repr.plot.height = 20)

model_feature_pages <- lapply(c("target", "treatment"), function(task) {
    task_df <- all_patients_df %>%
        filter(Metadata_task == task) %>%
        mutate(model_label = factor(pretty_model(Metadata_model, task), levels = model_levels(Metadata_model, task)))
    # grouped by the model in which a feature is most important
    top_features <- task_df %>%
        filter(rank <= TOP_N_PER_MODEL) %>%
        group_by(Metadata_feature) %>%
        slice_max(importance, n = 1, with_ties = FALSE) %>%
        ungroup() %>%
        arrange(model_label, desc(importance)) %>%
        pull(Metadata_feature)
    plot <- (
        plot_importance_heatmap(
            task_df, top_features, "model_label", "Model (trained vs. DMSO)", base_size = base_size,
            title = paste0(
                one_vs_dmso_task_labels[[task]], " (all patients): top ", TOP_N_PER_MODEL, " features of each model"
            )
        )
        + labs(subtitle = paste0("White: feature not selected. ", feature_note))
    )
    list(plot = plot, height = 6 + 0.27 * length(top_features))
})
model_feature_plots <- lapply(model_feature_pages, `[[`, "plot")
model_feature_plots

options(repr.plot.width = 24, repr.plot.height = 22)

two_channels <- "Two channels"
share_levels <- list(
    Metadata_compartment = c(sc_compartment_palette, Nucleocentric = "#777777"),
    Metadata_channel = c(
        channel_palette[c("DNA", "ER", "AGP", "Mito", "NoChannel")],
        Brightfield = "#FDBF6F", setNames("#333333", two_channels)
    ),
    Metadata_feature_type = importance_type_palette
)
share_titles <- c(
    Metadata_compartment = "Compartment", Metadata_channel = "Channel", Metadata_feature_type = "Feature type"
)

grouped_df <- all_patients_df %>%
    mutate(
        Metadata_channel = if_else(grepl("-", Metadata_channel), two_channels, Metadata_channel),
        model_label = case_when(
            Metadata_task == "treatment" ~ pretty_treatment_dose(Metadata_model),
            Metadata_task == "target" ~ pretty_target(Metadata_model),
            TRUE ~ c(cytotoxic = "Cytotoxic", meki = "MEKi")[Metadata_task]
        ),
        task_group = factor(
            c(cytotoxic = "Controls", meki = "Controls", target = "Target", treatment = "Treatment + dose")[Metadata_task],
            levels = c(" ", "Controls", "Target", "Treatment + dose")
        )
    )
feature_df <- distinct(
    grouped_df, Metadata_feature, Metadata_compartment, Metadata_channel, Metadata_feature_type
)
treatment_order <- model_levels(filter(all_patients_df, Metadata_task == "treatment")$Metadata_model, "treatment")
label_order <- unique(c(
    "All features", "Cytotoxic", "MEKi", sort(unique(filter(grouped_df, Metadata_task == "target")$model_label)),
    treatment_order
))

share_plots <- lapply(names(share_levels), function(group_col) {
    share_df <- bind_rows(
        grouped_df %>%
            group_by(task_group, model_label, group = .data[[group_col]]) %>%
            summarise(weight = sum(importance), .groups = "drop"),
        feature_df %>%
            count(group = .data[[group_col]], name = "weight") %>%
            mutate(
                weight = as.numeric(weight), model_label = "All features",
                task_group = factor(" ", levels = levels(grouped_df$task_group))
            )
    ) %>%
        mutate(model_label = factor(model_label, levels = label_order))
    (
        ggplot(share_df, aes(x = model_label, y = weight, fill = group))
        + geom_col(position = position_fill(), width = 0.85)
        + scale_fill_manual(values = share_levels[[group_col]], name = share_titles[[group_col]])
        + scale_y_continuous(labels = scales::percent, expand = expansion(mult = 0))
        + facet_grid(~task_group, scales = "free_x", space = "free_x")
        + labs(x = NULL, y = "Share of total |coefficient|")
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(strip.text = element_text(face = "bold"), strip.clip = "off", panel.grid.major.x = element_blank())
    )
})
share_plot <- wrap_plots(share_plots, ncol = 1) + plot_annotation(
    title = "Where the elastic nets' weight lies (all-patient models)",
    theme = theme(plot.title = element_text(size = base_size * 1.2, face = "bold"))
)
share_plot

options(repr.plot.width = 18, repr.plot.height = 11)

kind_labels <- c(
    cytotoxic = "Cytotoxic (PR AUC)", meki = "MEKi (PR AUC)",
    treatment = "Treatment + dose\n(Mean P(class))", target = "Target (Mean P(class))"
)
model_df <- importances_df %>%
    distinct(
        Metadata_task, Metadata_model, Metadata_model_scope, Metadata_Biology_PatientTumor, n_selected,
        average_precision, average_precision_shuffled, mean_probability, mean_probability_shuffled
    ) %>%
    mutate(
        score = coalesce(average_precision, mean_probability),
        score_shuffled = coalesce(average_precision_shuffled, mean_probability_shuffled),
        beats_shuffled = score > score_shuffled,
        kind_label = factor(unname(kind_labels[Metadata_task]), levels = unname(kind_labels)),
        scope_label = relabel_scope(Metadata_model_scope)
    ) %>%
    filter(!is.na(score))
selected_plot <- (
    ggplot(model_df, aes(x = n_selected, y = score, colour = beats_shuffled))
    + geom_point(size = 2.5, alpha = 0.7)
    + scale_x_continuous(trans = scales::pseudo_log_trans(base = 10), breaks = c(0, 1, 3, 10, 30, 100, 300, 1000, 3000))
    + scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
    + scale_colour_manual(
        values = c(`TRUE` = model_family_palette[["Elastic net"]], `FALSE` = "grey55"), breaks = c(TRUE, FALSE),
        labels = c("Better than shuffled features", "Not better"), name = NULL
    )
    + facet_grid(scope_label ~ kind_label, labeller = labeller(scope_label = label_wrap_gen(16)))
    + labs(
        x = "Features with a nonzero coefficient", y = "Test score",
        title = "Elastic nets: number of selected features and test score"
    )
    + theme_manuscript(base_size = base_size)
    + theme(legend.position = "bottom", strip.text = element_text(face = "bold"))
)
selected_plot

save_plots_pdf(
    lapply(
        c(top_feature_plots, patient_feature_plots, model_feature_plots, list(share_plot, selected_plot)),
        add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY
    ),
    output_pdf_path,
    width = c(17, 17, 18, 18, 22, 24, 24, 18),
    height = c(13, 13, 13, 13, vapply(model_feature_pages, `[[`, numeric(1), "height"), 24, 11)
)
