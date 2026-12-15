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

comparison_dir <- module_path(module_dir, "model_results", "profile_set_comparison")
figures_dir <- module_path(module_dir, "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

metrics_path <- file.path(comparison_dir, "model_metrics.parquet")
ranks_path <- file.path(comparison_dir, "profile_set_ranks.parquet")
friedman_path <- file.path(comparison_dir, "friedman_tests.parquet")
output_pdf_path <- file.path(figures_dir, "profile_set_model_comparison.pdf")

base_size <- 18
task_labels <- c(
    cytotoxic = "Cytotoxic vs. DMSO",
    meki = "MEKi vs. DMSO",
    treatment = "Treatment + dose models (mean over models)",
    target = "Target models (mean over models)"
)
# the tasks scored by each score
score_tasks <- function(metric) {
    if (metric %in% names(score_labels)) c("cytotoxic", "meki") else c("treatment", "target")
}
family_levels <- c("3D hand-engineered", "3D deep learning", "2D hand-engineered")

label_df <- function(df) {
    df %>%
        filter(Metadata_profile_set %in% names(profile_set_labels)) %>%
        mutate(
            profile_label = factor(
                unname(profile_set_labels[Metadata_profile_set]), levels = unname(profile_set_labels)
            ),
            family = factor(unname(profile_set_families[Metadata_profile_set]), levels = family_levels),
            task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
            scope_label = relabel_scope(Metadata_model_scope)
        )
}

test_df <- read_parquet(metrics_path) %>%
    filter(Metadata_split == "test") %>%
    label_df()
ranks_df <- read_parquet(ranks_path) %>% label_df()
# the sets actually drawn, so a partial run shows in every caption
drawn_profile_sets <- unique(test_df$Metadata_profile_set)
friedman_df <- read_parquet(friedman_path) %>%
    mutate(
        task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
        scope_label = relabel_scope(Metadata_model_scope)
    )
patient_df <- test_df %>% filter(Metadata_Biology_PatientTumor != "pooled")
pooled_df <- test_df %>% filter(Metadata_Biology_PatientTumor == "pooled")
friedman_df

facet_p_df <- friedman_df %>%
    transmute(
        Metadata_metric, task_label, scope_label,
        p_label = if_else(is.na(friedman_p), "", sprintf("Friedman p = %s", formatC(friedman_p, format = "g", digits = 2)))
    )

options(repr.plot.width = 26, repr.plot.height = 13)
plot_overview <- function(metric) (
    ggplot(filter(patient_df, Metadata_task %in% score_tasks(metric)), aes(x = profile_label, y = .data[[metric]]))
    + geom_boxplot(aes(fill = profile_label), outlier.shape = NA, alpha = 0.35, width = 0.65)
    + geom_point(
        aes(colour = profile_label),
        position = position_jitter(width = 0.15, height = 0, seed = 0), size = 1.8, alpha = 0.8
    )
    + geom_point(
        data = filter(pooled_df, Metadata_task %in% score_tasks(metric)),
        shape = 23, size = 4.5, fill = "black", colour = "white", stroke = 0.8
    )
    + geom_point(
        data = filter(pooled_df, Metadata_task %in% score_tasks(metric)),
        aes(y = .data[[paste0(metric, "_no_skill")]]), shape = 4, size = 3, stroke = 1.2
    )
    + geom_text(
        data = filter(facet_p_df, Metadata_metric == metric), aes(x = Inf, y = 0.05, label = p_label),
        hjust = 1.05, size = base_size / 4.5, inherit.aes = FALSE
    )
    + scale_fill_manual(values = profile_set_palette, guide = "none")
    + scale_colour_manual(values = profile_set_palette, guide = "none")
    + scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), oob = scales::oob_keep)
    + facet_grid(
        scope_label ~ task_label,
        labeller = labeller(scope_label = label_wrap_gen(14), task_label = label_wrap_gen(28))
    )
    + labs(
        x = NULL, y = paste("Test", all_score_labels[[metric]]),
        title = paste0("Every model on every profile set (", test_unit_label, ")"),
        subtitle = "Points: single patients; black diamond: all patients' test cells pooled; cross: no-skill level (pooled)"
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
    + theme(strip.text = element_text(face = "bold"), plot.margin = margin(5.5, 5.5, 5.5, 60))
)
overview_plots <- lapply(names(all_score_labels), plot_overview)
overview_plots

plot_patient_heatmap <- function(task, scope, metric) {
    plot_df <- test_df %>%
        filter(Metadata_task == task, Metadata_model_scope == scope) %>%
        mutate(
            value = .data[[metric]], no_skill = .data[[paste0(metric, "_no_skill")]],
            column_group = if_else(Metadata_Biology_PatientTumor == "pooled", "Pooled", "Patients"),
            column_group = factor(column_group, levels = c("Patients", "Pooled")),
            patient = if_else(
                Metadata_Biology_PatientTumor == "pooled", "All patients",
                as.character(patient_label(Metadata_Biology_PatientTumor))
            ),
            profile_label = factor(profile_label, levels = rev(levels(profile_label)))
        ) %>%
        tidyr::complete(profile_label, tidyr::nesting(column_group, patient))
    (
        ggplot(plot_df, aes(x = patient, y = profile_label, fill = value))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_text(
            aes(label = score_tile_label(value, no_skill), colour = score_text_colour(value)),
            size = base_size / 5.5
        )
        + scale_fill_score(name = paste("Test", gsub(" ", "\n", all_score_labels[[metric]])))
        + scale_colour_identity()
        + facet_grid(~column_group, scales = "free_x", space = "free_x")
        + labs(
            x = NULL, y = NULL,
            title = paste0(task_labels[[task]], " - ", scope_labels[[scope]]),
            subtitle = no_skill_note
        )
        + theme_manuscript(base_size = base_size * 0.8, x_text = "angled")
        + theme(
            panel.grid = element_blank(), strip.text = element_text(face = "bold"),
            plot.subtitle = element_text(size = base_size * 0.65)
        )
    )
}

options(repr.plot.width = 26, repr.plot.height = 15)
patient_heatmap_plots <- lapply(names(all_score_labels), function(metric) {
    wrap_plots(
        lapply(score_tasks(metric), function(task) {
            wrap_plots(
                plot_patient_heatmap(task, "per_patient", metric),
                plot_patient_heatmap(task, "all_patients", metric),
                nrow = 1
            )
        }),
        ncol = 1
    )
})
patient_heatmap_plots

mean_rank_df <- ranks_df %>%
    group_by(Metadata_metric, profile_label, task_label, scope_label) %>%
    summarise(mean_rank = mean(rank), .groups = "drop")
summary_df <- pooled_df %>%
    tidyr::pivot_longer(all_of(names(all_score_labels)), names_to = "Metadata_metric", values_to = "value") %>%
    filter(!is.na(value)) %>%
    left_join(mean_rank_df, by = c("Metadata_metric", "profile_label", "task_label", "scope_label")) %>%
    mutate(
        label = if_else(
            is.na(mean_rank), sprintf("%.2f", value),
            sprintf("%.2f\n(%.1f)", value, mean_rank)
        ),
        profile_label = factor(profile_label, levels = rev(levels(profile_label)))
    )

options(repr.plot.width = 18, repr.plot.height = 11)
plot_summary <- function(metric) (
    ggplot(
        filter(summary_df, Metadata_metric == metric),
        aes(x = scope_label, y = profile_label, fill = value)
    )
    + geom_tile(colour = "white", linewidth = 0.6)
    + geom_text(
        aes(label = label, colour = score_text_colour(value)),
        size = base_size / 4.5, lineheight = 0.85
    )
    + scale_fill_score(name = gsub(" ", "\n", all_score_labels[[metric]]))
    + scale_colour_identity()
    + facet_grid(family ~ task_label, scales = "free_y", space = "free_y",
        labeller = labeller(task_label = label_wrap_gen(18), family = label_wrap_gen(12)))
    + scale_x_discrete(labels = scales::label_wrap(12))
    + labs(
        x = NULL, y = NULL,
        title = "Pooled test score per profile set and model",
        subtitle = paste0(all_score_labels[[metric]], ". Parentheses: mean rank across patients (1 = best)")
    )
    + theme_manuscript(base_size = base_size)
    + theme(panel.grid = element_blank(), strip.text = element_text(face = "bold"))
)
summary_plots <- lapply(names(all_score_labels), plot_summary)
summary_plots

save_plots_pdf(
    lapply(
        c(overview_plots, patient_heatmap_plots, summary_plots), add_provenance,
        profile_sets = drawn_profile_sets
    ),
    output_pdf_path,
    # one width and height per page kind, in the order the pages are built
    width = rep(c(26, 26, 18), each = 4),
    height = rep(c(13, 15, 11), each = 4)
)
