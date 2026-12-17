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
profile_set_labels <- comparison_profile_set_labels()
# colours by set ID, so a renamed or missing label cannot shift them
profile_set_palette <- profile_set_label_palette(profile_set_labels)

figures_dir <- module_path(module_dir, "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)
output_pdf_path <- file.path(figures_dir, "shuffled_model_comparison.pdf")

base_size <- 18
shuffled_label <- "Shuffled features"
task_labels <- c(
    cytotoxic = "Cytotoxic vs. DMSO",
    meki = "MEKi vs. DMSO"
)

scores_df <- bind_rows(lapply(names(model_family_labels), function(family) {
    read_shuffled_metrics(module_dir, names(profile_set_labels), family)
})) %>%
    group_by(
        Metadata_model_family,
        Metadata_profile_set, Metadata_model_type, Metadata_task, Metadata_model, Metadata_model_scope,
        Metadata_Biology_PatientTumor, Metadata_features
    ) %>%
    summarise(across(all_of(names(all_score_labels)), mean), .groups = "drop") %>%
    tidyr::pivot_longer(all_of(names(all_score_labels)), names_to = "metric", values_to = "score") %>%
    filter(!is.na(score)) %>%
    mutate(
        profile_label = factor(
            unname(profile_set_labels[Metadata_profile_set]), levels = unname(profile_set_labels)
        ),
        scope_label = relabel_scope(Metadata_model_scope),
        # real models keep their profile set's colour; shuffled ones are grey
        fill_group = if_else(
            Metadata_features == "real", as.character(profile_label), shuffled_label
        ),
        Metadata_features = factor(Metadata_features, levels = c("real", "shuffled"))
    )
# the sets actually drawn, so a partial run shows in every caption
drawn_profile_sets <- unique(scores_df$Metadata_profile_set)
fill_palette <- c(profile_set_palette, setNames("grey60", shuffled_label))

plot_real_vs_shuffled <- function(points_df, pooled_df, label_data, facets, y_label, title, subtitle) {
    (
        ggplot(
            points_df,
            aes(x = profile_label, y = score, fill = fill_group, group = interaction(profile_label, Metadata_features))
        )
        + geom_boxplot(
            position = position_dodge(width = 0.8, preserve = "single"),
            outlier.shape = NA, alpha = 0.5, width = 0.7
        )
        + geom_point(
            aes(colour = fill_group),
            position = position_jitterdodge(jitter.width = 0.15, dodge.width = 0.8, seed = 0),
            size = 1.4, alpha = 0.7
        )
        + geom_point(
            data = pooled_df, position = position_dodge(width = 0.8),
            shape = 23, size = 3.5, fill = "black", colour = "white", stroke = 0.7
        )
        # absolute scores, above each box
        + geom_text(
            data = label_data,
            aes(
                y = 1.08, label = sprintf("%.2f", score),
                fontface = if_else(Metadata_features == "real", "bold", "italic")
            ),
            position = position_dodge(width = 0.8), size = base_size / 4.8, colour = "black"
        )
        + scale_fill_manual(values = fill_palette, breaks = shuffled_label, name = NULL)
        + scale_colour_manual(values = fill_palette, guide = "none")
        + scale_y_continuous(limits = c(0, 1.1), breaks = seq(0, 1, 0.25))
        + facets
        + labs(x = NULL, y = y_label, title = title, subtitle = subtitle)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            legend.position = "bottom", strip.text = element_text(face = "bold"),
            plot.subtitle = element_text(size = base_size * 0.8),
            # room for the long angled x labels that extend left of the panels
            plot.margin = margin(5.5, 5.5, 5.5, 35)
        )
    )
}

options(repr.plot.width = 18, repr.plot.height = 12)
control_df <- scores_df %>%
    filter(Metadata_model_type == "binary") %>%
    mutate(group_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)))
control_pooled_df <- filter(control_df, Metadata_Biology_PatientTumor == "pooled")
model_facets <- facet_grid(scope_label ~ group_label, labeller = labeller(scope_label = label_wrap_gen(16)))
# one page per model family and score
page_grid <- function(scores) {
    expand.grid(score_name = scores, family = unique(scores_df$Metadata_model_family), stringsAsFactors = FALSE) %>%
        arrange(match(family, names(model_family_labels)))
}
control_pages <- page_grid(names(score_labels))
control_plots <- unname(Map(function(score_name, family) plot_real_vs_shuffled(
    filter(control_df, Metadata_Biology_PatientTumor != "pooled", metric == score_name, Metadata_model_family == family),
    filter(control_pooled_df, metric == score_name, Metadata_model_family == family),
    filter(control_pooled_df, metric == score_name, Metadata_model_family == family),
    model_facets, paste("Test", score_labels[[score_name]]),
    paste0("Cytotoxic and MEKi models (", model_family_labels[[family]], "): real vs. shuffled features"),
    paste0(
        "Coloured: real features; grey: shuffled features (mean of 5 shuffles). Points: patients\n",
        "Diamonds and numbers: all patients pooled (bold: real; italic: shuffled)"
    )
), control_pages$score_name, control_pages$family))
control_plots

options(repr.plot.width = 14, repr.plot.height = 12)
pr_curve_df <- bind_rows(lapply(names(model_family_labels), function(family) {
    read_shuffled_metrics(
        module_dir, names(profile_set_labels), family, file_name = "shuffled_pr_curve_points.parquet"
    )
})) %>%
    mutate(
        profile_label = factor(
            unname(profile_set_labels[Metadata_profile_set]), levels = unname(profile_set_labels)
        ),
        scope_label = relabel_scope(Metadata_model_scope),
        group_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels))
    )
pr_label_df <- pr_curve_df %>%
    distinct(
        Metadata_model_family, Metadata_profile_set, scope_label, group_label,
        Metadata_features, Metadata_shuffle, average_precision, no_skill
    ) %>%
    group_by(
        Metadata_model_family, Metadata_profile_set, scope_label, group_label, Metadata_features
    ) %>%
    summarise(
        average_precision = mean(average_precision), no_skill = first(no_skill), n_curves = n(),
        .groups = "drop"
    ) %>%
    tidyr::pivot_wider(
        id_cols = c(Metadata_model_family, Metadata_profile_set, scope_label, group_label, no_skill),
        names_from = Metadata_features, values_from = c(average_precision, n_curves)
    ) %>%
    mutate(label = sprintf(
        "PR AUC, real: %.2f\nshuffled (mean of %d): %.2f\nno skill: %.2f",
        average_precision_real, n_curves_shuffled, average_precision_shuffled, no_skill
    ))

plot_pr_real_vs_shuffled <- function(curve_df, label_df, title) {
    (
        ggplot(curve_df, aes(x = recall, y = precision, group = Metadata_shuffle))
        + geom_hline(
            data = label_df, aes(yintercept = no_skill), linetype = "dashed", colour = "grey40"
        )
        + geom_line(
            data = filter(curve_df, Metadata_features == "shuffled"),
            colour = "grey60", linewidth = 0.6, alpha = 0.8
        )
        + geom_line(
            data = filter(curve_df, Metadata_features == "real"),
            aes(colour = profile_label), linewidth = 1.6
        )
        + geom_label(
            data = label_df, aes(x = 0.03, y = 0.03, label = label),
            hjust = 0, vjust = 0, size = base_size / 3.5, linewidth = 0, fill = "white",
            inherit.aes = FALSE
        )
        + scale_colour_manual(values = profile_set_palette, guide = "none")
        + facet_grid(
            scope_label ~ group_label, labeller = labeller(scope_label = label_wrap_gen(16))
        )
        + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
        + labs(
            x = "Recall", y = "Precision", title = title,
            subtitle = paste0(
                "Coloured: real features. Grey: same models refit on shuffled features ",
                "(one line per shuffle)\nAll patients' test cells pooled. ",
                "Dashed: no-skill precision (share of treated cells)"
            )
        )
        + theme_manuscript(base_size = base_size)
        + theme(
            strip.text = element_text(face = "bold"),
            plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}

pr_pages <- pr_curve_df %>%
    distinct(Metadata_model_family, Metadata_profile_set, profile_label) %>%
    arrange(match(Metadata_model_family, names(model_family_labels)), profile_label)
pr_plots <- unname(Map(function(family, profile_set, profile_label) plot_pr_real_vs_shuffled(
    filter(pr_curve_df, Metadata_model_family == family, Metadata_profile_set == profile_set),
    filter(pr_label_df, Metadata_model_family == family, Metadata_profile_set == profile_set),
    paste0(
        "Cytotoxic and MEKi models (", model_family_labels[[family]], ", ", profile_label,
        "): real vs. shuffled features"
    )
), pr_pages$Metadata_model_family, pr_pages$Metadata_profile_set, as.character(pr_pages$profile_label)))
pr_plots

options(repr.plot.width = 18, repr.plot.height = 12)
one_vs_dmso_df <- scores_df %>%
    filter(Metadata_model_type == "one_vs_dmso", Metadata_Biology_PatientTumor == "pooled") %>%
    mutate(group_label = factor(
        unname(one_vs_dmso_task_labels[Metadata_task]), levels = unname(one_vs_dmso_task_labels)
    ))
one_vs_dmso_median_df <- one_vs_dmso_df %>%
    group_by(Metadata_model_family, metric, profile_label, group_label, scope_label, Metadata_features, fill_group) %>%
    summarise(score = median(score), .groups = "drop")
one_vs_dmso_pages <- page_grid(names(model_score_labels))
one_vs_dmso_plots <- unname(Map(function(score_name, family) plot_real_vs_shuffled(
    filter(one_vs_dmso_df, metric == score_name, Metadata_model_family == family), one_vs_dmso_df[0, ],
    filter(one_vs_dmso_median_df, metric == score_name, Metadata_model_family == family),
    model_facets, paste("Test", model_score_labels[[score_name]]),
    paste0("One-vs-DMSO models (", model_family_labels[[family]], "): real vs. shuffled features"),
    paste0(
        "Coloured: real features; grey: shuffled features (mean of 5 shuffles). ",
        "Points: models, all patients pooled\n",
        "Numbers: median over models (bold: real; italic: shuffled)"
    )
), one_vs_dmso_pages$score_name, one_vs_dmso_pages$family))
one_vs_dmso_plots

save_plots_pdf(
    lapply(
        c(control_plots, pr_plots, one_vs_dmso_plots), add_provenance, size = 11,
        profile_sets = drawn_profile_sets
    ),
    output_pdf_path,
    width = 18,
    height = 12
)
