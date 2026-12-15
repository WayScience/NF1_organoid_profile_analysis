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
# mark the sets plotted from a different split design than the rest
profile_set_labels <- comparison_profile_set_labels()
# colours by set ID, so a renamed or missing label cannot shift them
profile_set_palette <- profile_set_label_palette(profile_set_labels)

comparison_dir <- module_path(module_dir, "model_results", "featurization_comparison")
figures_dir <- module_path(module_dir, "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

binary_summary_path <- file.path(comparison_dir, "binary_summary.parquet")
performance_path <- file.path(comparison_dir, "one_vs_dmso_performance.parquet")
output_pdf_path <- file.path(figures_dir, "featurization_comparison.pdf")
summary_figure_path <- file.path(figures_dir, "featurization_comparison_summary_figure.pdf")

base_size <- 18

relabel_profile_set <- function(profile_set) {
    factor(unname(profile_set_labels[as.character(profile_set)]), levels = unname(profile_set_labels))
}

keep_profile_sets <- function(df) {
    df %>%
        filter(Metadata_profile_set %in% names(profile_set_labels)) %>%
        mutate(profile_label = relabel_profile_set(Metadata_profile_set))
}

binary_df <- read_parquet(binary_summary_path) %>%
    keep_profile_sets() %>%
    mutate(task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels)))
label_models <- function(df) {
    df %>%
        mutate(
            model_group = factor(
                unname(one_vs_dmso_task_labels[Metadata_task]), levels = unname(one_vs_dmso_task_labels)
            ),
            scope_label = relabel_scope(Metadata_model_scope)
        )
}
# each one-vs-DMSO model scored on all patients' test cells pooled
models_df <- read_parquet(performance_path) %>%
    filter(Metadata_Biology_PatientTumor == "pooled", !is.na(p_predicted)) %>%
    keep_profile_sets() %>%
    label_models()

# the same models refit on shuffled features (4.train_shuffled_models), pooled
# over patients: mean over shuffles
shuffled_df <- read_shuffled_metrics(module_dir, names(profile_set_labels)) %>%
    filter(Metadata_features == "shuffled", Metadata_Biology_PatientTumor == "pooled") %>%
    keep_profile_sets()
# the sets actually drawn, so a partial run shows in every caption
drawn_profile_sets <- unique(c(
    binary_df$Metadata_profile_set, models_df$Metadata_profile_set
))
shuffled_binary_df <- shuffled_df %>%
    filter(Metadata_model_type == "binary", Metadata_model_scope == "per_patient") %>%
    mutate(task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))) %>%
    group_by(profile_label, task_label) %>%
    summarise(across(all_of(names(score_labels)), mean), .groups = "drop")
# mean over shuffles per model, then the median over models (as for real models)
shuffled_models_df <- shuffled_df %>%
    filter(Metadata_model_type == "one_vs_dmso") %>%
    label_models() %>%
    group_by(profile_label, model_group, scope_label, Metadata_model) %>%
    summarise(across(all_of(names(model_score_labels)), mean), .groups = "drop_last") %>%
    summarise(across(all_of(names(model_score_labels)), median), .groups = "drop")
shuffled_note <- "Dashed: same models trained on shuffled features (mean of 5 shuffles)"

count(models_df, profile_label, model_group, scope_label)

options(repr.plot.width = 14, repr.plot.height = 7)

plot_binary_comparison <- function(metric) {
    metric_label <- score_labels[[metric]]
    test_df <- binary_df %>% filter(Metadata_split == "test")
    (
        ggplot(
            filter(test_df, Metadata_Biology_PatientTumor != "pooled"),
            aes(x = profile_label, y = .data[[metric]], fill = profile_label)
        )
        + geom_boxplot(outlier.shape = NA, alpha = 0.5, width = 0.6)
        + geom_point(
            aes(colour = profile_label),
            position = position_jitter(width = 0.12, seed = 0), size = 2.5, alpha = 0.8
        )
        + geom_point(
            data = filter(test_df, Metadata_Biology_PatientTumor == "pooled"),
            shape = 23, size = 6, fill = "black", colour = "white", stroke = 1
        )
        + geom_errorbar(
            data = shuffled_binary_df,
            aes(x = profile_label, ymin = .data[[metric]], ymax = .data[[metric]]),
            inherit.aes = FALSE, width = 0.9, linetype = "dashed", colour = "grey20", linewidth = 0.8
        )
        + geom_point(
            data = filter(test_df, Metadata_Biology_PatientTumor == "pooled"),
            aes(y = .data[[paste0(metric, "_no_skill")]]), shape = 4, size = 3, stroke = 1.2, colour = "black"
        )
        # absolute scores: pooled real score on top, shuffled score under its line
        + geom_text(
            data = filter(test_df, Metadata_Biology_PatientTumor == "pooled"),
            aes(y = 1.1, label = sprintf("%.2f", .data[[metric]])),
            size = base_size / 4, fontface = "bold"
        )
        + geom_text(
            data = shuffled_binary_df,
            aes(x = profile_label, y = .data[[metric]], label = sprintf("%.2f", .data[[metric]])),
            inherit.aes = FALSE, vjust = 1.5, size = base_size / 4, colour = "grey35", fontface = "italic"
        )
        + scale_fill_manual(values = profile_set_palette, guide = "none")
        + scale_colour_manual(values = profile_set_palette, guide = "none")
        + scale_y_continuous(limits = c(0, 1.12), breaks = seq(0, 1, 0.25), oob = scales::oob_keep)
        + facet_wrap(~task_label, labeller = label_wrap_gen(30))
        + labs(
            x = NULL, y = paste0("Test ", metric_label),
            title = paste0("Cytotoxic and MEKi models: test ", metric_label),
            subtitle = paste0(
                "Diamond and bold number: all patients pooled\n",
                shuffled_note, ", all patients pooled; score in italics\n",
                "Cross: no-skill level, all patients pooled"
            )
        )
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(strip.text = element_text(face = "bold"), plot.subtitle = element_text(size = base_size * 0.8))
    )
}

binary_plots <- lapply(setNames(nm = names(score_labels)), plot_binary_comparison)
binary_plots

options(repr.plot.width = 18, repr.plot.height = 12)

plot_model_comparison <- function(metric, no_skill, y_label, title, shuffled = NULL) {
    median_df <- models_df %>%
        group_by(profile_label, model_group, scope_label) %>%
        summarise(
            value = median(.data[[metric]], na.rm = TRUE),
            no_skill = median(.data[[no_skill]], na.rm = TRUE),
            .groups = "drop"
        )
    p <- (
        ggplot(models_df, aes(x = profile_label, y = .data[[metric]]))
        + geom_boxplot(aes(fill = profile_label), outlier.shape = NA, alpha = 0.5, width = 0.6)
        + geom_point(
            aes(colour = profile_label),
            position = position_jitter(width = 0.12, height = 0, seed = 0), size = 2, alpha = 0.8
        )
        + geom_point(
            data = median_df, aes(y = no_skill), shape = 4, size = 3, stroke = 1.2, colour = "black"
        )
        + geom_text(
            data = median_df, aes(y = 1.07, label = sprintf("%.2f", value)),
            size = base_size / 4, fontface = "bold"
        )
    )
    subtitle <- "Points: models, all patients pooled. Bold: median over models. Cross: median no-skill level"
    if (!is.null(shuffled)) {
        p <- (
            p
            + geom_errorbar(
                data = shuffled, aes(x = profile_label, ymin = .data[[metric]], ymax = .data[[metric]]),
                inherit.aes = FALSE, width = 0.9, linetype = "dashed", colour = "grey20", linewidth = 0.8
            )
            + geom_text(
                data = shuffled,
                aes(x = profile_label, y = .data[[metric]], label = sprintf("%.2f", .data[[metric]])),
                inherit.aes = FALSE, vjust = 1.5, size = base_size / 4, colour = "grey35", fontface = "italic"
            )
        )
        subtitle <- paste0(subtitle, "\n", shuffled_note, ", median over models in italics")
    }
    (
        p
        + scale_fill_manual(values = profile_set_palette, guide = "none")
        + scale_colour_manual(values = profile_set_palette, guide = "none")
        + scale_y_continuous(limits = c(0, 1.09), breaks = seq(0, 1, 0.25))
        + facet_grid(scope_label ~ model_group, labeller = labeller(scope_label = label_wrap_gen(16)))
        + labs(x = NULL, y = y_label, title = title, subtitle = subtitle)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            strip.text = element_text(face = "bold"), plot.subtitle = element_text(size = base_size * 0.8),
            # room for the long angled x labels that extend left of the panels
            plot.margin = margin(5.5, 5.5, 5.5, 45)
        )
    )
}

model_plots <- lapply(setNames(nm = names(model_score_labels)), function(metric) {
    plot_model_comparison(
        metric, paste0(metric, "_no_skill"),
        paste0("Test ", model_score_labels[[metric]], ", trained class"),
        paste0("One-vs-DMSO models on their own class. ", model_score_notes[[metric]]), shuffled_models_df
    )
})
model_specificity_plots <- lapply(setNames(nm = names(model_score_labels)), function(metric) {
    plot_model_comparison(
        paste0("mean_", metric, "_other"), paste0("mean_", metric, "_no_skill_other"),
        paste0("Mean test ", model_score_labels[[metric]], ",\ntreatments with another target"),
        "One-vs-DMSO models on treatments with another target (lower = more specific)"
    )
})
model_plots
model_specificity_plots

options(repr.plot.width = 13, repr.plot.height = 12)

plot_model_heatmap <- function(task, metric) {
    metric_label <- model_score_labels[[metric]]
    plot_df <- models_df %>%
        filter(Metadata_task == task, Metadata_model_scope == "all_patients") %>%
        mutate(
            model_label = pretty_model(Metadata_model, task),
            value = .data[[metric]], no_skill = .data[[paste0(metric, "_no_skill")]]
        )
    model_order <- plot_df %>%
        group_by(model_label) %>%
        summarise(mean_score = mean(value), .groups = "drop") %>%
        arrange(mean_score) %>%
        pull(model_label)
    plot_df$model_label <- factor(plot_df$model_label, levels = model_order)
    (
        ggplot(plot_df, aes(x = profile_label, y = model_label, fill = value))
        + geom_tile(colour = "white", linewidth = 0.5)
        + geom_text(
            aes(label = score_tile_label(value, no_skill), colour = score_text_colour(value)),
            size = base_size / 3.6, fontface = "bold"
        )
        + scale_fill_score(name = paste0("Test\n", metric_label, "\n"))
        + scale_colour_identity()
        + labs(
            x = NULL, y = NULL,
            title = paste0(one_vs_dmso_task_labels[[task]], ": test ", metric_label),
            subtitle = paste0(model_score_notes[[metric]], "\n", model_no_skill_notes[[metric]])
        )
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(panel.grid = element_blank(), plot.subtitle = element_text(size = base_size * 0.8))
    )
}

target_heatmaps <- lapply(setNames(nm = names(model_score_labels)), plot_model_heatmap, task = "target")
treatment_heatmaps <- lapply(setNames(nm = names(model_score_labels)), plot_model_heatmap, task = "treatment")
target_heatmaps
treatment_heatmaps

options(repr.plot.width = 14, repr.plot.height = 7)

if (!"cellprofiler_sc_2D" %in% names(profile_set_labels)) {
    stop("The 2D CellProfiler set is the reference of every pairing below")
}
two_d_label <- unname(profile_set_labels["cellprofiler_sc_2D"])
paired_panel_labels <- c(
    binary = "Cytotoxic and MEKi models (per patient)",
    one_vs_dmso = "One-vs-DMSO models (per model)"
)

# one row per matched unit x profile set, on the test split only
unit_scores_df <- bind_rows(
    binary_df %>%
        filter(Metadata_split == "test", Metadata_Biology_PatientTumor != "pooled") %>%
        transmute(
            panel = paired_panel_labels[["binary"]],
            group = as.character(task_label),
            unit = Metadata_Biology_PatientTumor,
            profile_label = as.character(profile_label),
            average_precision, f1
        ),
    models_df %>%
        filter(Metadata_model_scope == "all_patients") %>%
        transmute(
            panel = paired_panel_labels[["one_vs_dmso"]],
            group = as.character(model_group),
            unit = Metadata_model,
            profile_label = as.character(profile_label),
            p_predicted, mean_probability
        )
) %>%
    # each panel has its own scores: PR AUC / F1, or the one-vs-DMSO scores
    tidyr::pivot_longer(all_of(names(all_score_labels)), names_to = "metric", values_to = "value") %>%
    filter(!is.na(value))

# pair every 3D set's score with the 2D (max projection) score for the same
# unit; the other 2D projections are not 3D sets, so they are left out here
three_d_sets <- names(profile_set_labels)[
    startsWith(profile_set_families[names(profile_set_labels)], "3D")
]
three_d_labels <- unname(profile_set_labels[three_d_sets])
paired_2d_3d_df <- unit_scores_df %>%
    filter(profile_label %in% three_d_labels) %>%
    rename(profile_3d = profile_label, value_3d = value) %>%
    inner_join(
        unit_scores_df %>%
            filter(profile_label == two_d_label) %>%
            select(metric, panel, group, unit, value_2d = value),
        by = c("metric", "panel", "group", "unit")
    ) %>%
    filter(!is.na(value_2d), !is.na(value_3d)) %>%
    mutate(
        panel = factor(panel, levels = unname(paired_panel_labels)),
        profile_3d = factor(profile_3d, levels = three_d_labels)
    )

paired_stats_df <- paired_2d_3d_df %>%
    group_by(metric, panel, profile_3d) %>%
    summarise(
        n_units = n(),
        n_3d_better = sum(value_3d > value_2d),
        p_value = if (n() > 1) {
            suppressWarnings(wilcox.test(value_3d, value_2d, paired = TRUE)$p.value)
        } else {
            NA_real_
        },
        .groups = "drop"
    ) %>%
    group_by(metric, panel) %>%
    mutate(
        label = sprintf(
            "%s > 2D: %d/%d, p = %s",
            profile_3d, n_3d_better, n_units, formatC(p_value, format = "g", digits = 2)
        ),
        # stacked from the top left, which holds no points, in legend order
        label_y = 1 - 0.045 * (as.integer(droplevels(profile_3d)) - 1)
    ) %>%
    ungroup()
paired_stats_df

plot_paired_2d_3d <- function(score_name) (
    ggplot(filter(paired_2d_3d_df, metric == score_name), aes(x = value_2d, y = value_3d))
    + geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey40")
    + geom_point(aes(colour = profile_3d, shape = group), size = 3.5, alpha = 0.8)
    + geom_text(
        data = filter(paired_stats_df, metric == score_name),
        aes(x = 0, y = label_y, label = label, colour = profile_3d),
        hjust = 0, vjust = 1, size = base_size / 5, show.legend = FALSE
    )
    + scale_colour_manual(values = profile_set_palette, name = NULL)
    + scale_shape_manual(values = c(16, 17, 15, 18), name = NULL)
    + scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
    + scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
    + coord_equal()
    + facet_wrap(~panel)
    + labs(
        x = paste0(two_d_label, " (2D)"), y = "3D profile set",
        title = paste0("Paired test ", all_score_labels[[score_name]], ": 3D vs. 2D")
    )
    + guides(
        colour = guide_legend(ncol = 3),
        shape = guide_legend(nrow = 2, override.aes = list(colour = "grey30"))
    )
    + theme_manuscript(base_size = base_size)
    + theme(
        legend.position = "bottom", legend.box = "vertical",
        strip.text = element_text(face = "bold")
    )
)
# a score with no matched units yet (a profile set not rescored) has no page
paired_2d_3d_plots <- lapply(
    intersect(names(all_score_labels), unique(paired_2d_3d_df$metric)), plot_paired_2d_3d
)
paired_2d_3d_plots

save_plots_pdf(
    lapply(unname(c(
        binary_plots, model_plots, model_specificity_plots,
        target_heatmaps, treatment_heatmaps, paired_2d_3d_plots
    )), add_provenance, size = 11, profile_sets = drawn_profile_sets),
    output_pdf_path,
    width = c(rep(c(14, 18, 18, 13, 13), each = 2), rep(14, length(paired_2d_3d_plots))),
    height = c(rep(c(9, 12, 12, 9, 14), each = 2), rep(10.5, length(paired_2d_3d_plots)))
)

tag_theme <- theme(plot.tag = element_text(face = "bold", size = base_size * 1.6))
# two pages: PR AUC with P(predicted as class), then F1 with mean P(class)
summary_figures <- Map(function(metric, model_metric) wrap_plots(
    wrap_elements(wrap_plots(
        binary_plots[[metric]] + labs(tag = "A"), target_heatmaps[[model_metric]] + labs(tag = "B"),
        nrow = 1
    ) & tag_theme),
    wrap_elements(wrap_plots(
        model_plots[[model_metric]] + labs(tag = "C"), treatment_heatmaps[[model_metric]] + labs(tag = "D"),
        nrow = 1, widths = c(1.4, 1)
    ) & tag_theme),
    ncol = 1, heights = c(1, 1.4)
) + plot_annotation(
    title = provenance_label(),
    theme = theme(plot.title = element_text(size = base_size * 1.2, face = "bold"))
), names(score_labels), names(model_score_labels))
save_plots_pdf(unname(summary_figures), summary_figure_path, width = 28, height = 23)
