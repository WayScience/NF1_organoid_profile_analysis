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

comparison_dir <- module_path(module_dir, "model_results", "model_family_comparison")
figures_dir <- module_path(module_dir, "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)
scores_path <- file.path(comparison_dir, "model_scores.parquet")
tests_path <- file.path(comparison_dir, "family_tests.parquet")
output_pdf_path <- file.path(figures_dir, "model_family_comparison.pdf")

base_size <- 18
# the same set labels as the other figures that compare profile sets
profile_set_labels <- comparison_profile_set_labels()
task_labels <- c(
    cytotoxic = "Cytotoxic vs. DMSO", meki = "MEKi vs. DMSO",
    treatment = "Treatment + dose models", target = "Target models"
)

add_labels <- function(df) {
    df %>%
        mutate(
            profile_label = droplevels(factor(
                unname(profile_set_labels[Metadata_profile_set]), levels = unname(profile_set_labels)
            )),
            task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
            scope_label = relabel_scope(Metadata_model_scope)
        )
}
scores_df <- read_parquet(scores_path) %>%
    add_labels() %>%
    mutate(family_label = factor(
        unname(model_family_labels[Metadata_model_family]), levels = unname(model_family_labels)
    )) %>%
    # the no-skill levels are dropped here: this figure reads every score
    # against its shuffled-feature score instead, drawn beside it
    select(-ends_with("_no_skill")) %>%
    pivot_longer(all_of(names(all_score_labels)), names_to = "metric", values_to = "score") %>%
    filter(!is.na(score)) %>%
    # cytotoxic / MEKi models: one point per patient; one-vs-DMSO: one per model
    mutate(is_point = (Metadata_model_type == "binary") == (Metadata_Biology_PatientTumor != "pooled"))
# the sets actually drawn, so a partial run shows in every caption
drawn_profile_sets <- unique(scores_df$Metadata_profile_set)
tests_df <- add_labels(read_parquet(tests_path))

options(repr.plot.width = 18, repr.plot.height = 12)

overview_plots <- lapply(names(all_score_labels), function(score_name) {
    metric_df <- filter(scores_df, metric == score_name)
    point_df <- filter(metric_df, is_point, Metadata_features == "real")
    # pooled score of a binary model, or median over the one-vs-DMSO models
    centre_df <- metric_df %>%
        filter(Metadata_Biology_PatientTumor == "pooled") %>%
        group_by(profile_label, task_label, scope_label, family_label, Metadata_features) %>%
        summarise(score = median(score), .groups = "drop")
    dodge <- position_dodge(width = 0.8)
    (
        ggplot(point_df, aes(x = profile_label, y = score, colour = family_label, group = family_label))
        + geom_boxplot(aes(fill = family_label, group = interaction(profile_label, family_label)),
            position = dodge, outlier.shape = NA, alpha = 0.25, width = 0.7
        )
        + geom_point(
            position = position_jitterdodge(jitter.width = 0.15, dodge.width = 0.8, seed = 0), size = 1.5, alpha = 0.6
        )
        + geom_point(
            data = filter(centre_df, Metadata_features == "shuffled"), position = dodge,
            shape = 4, size = 3, stroke = 1.2, colour = "grey30"
        )
        + geom_point(
            data = filter(centre_df, Metadata_features == "real"), aes(fill = family_label),
            position = dodge, shape = 23, size = 4, colour = "black"
        )
        + geom_text(
            data = filter(centre_df, Metadata_features == "real"), aes(y = 1.06, label = sprintf("%.2f", score)),
            position = dodge, size = base_size / 4.5, fontface = "bold", show.legend = FALSE
        )
        + geom_text(
            data = filter(tests_df, Metadata_metric == score_name),
            aes(x = profile_label, y = 1.15, label = if_else(is.na(wilcoxon_p), "", sprintf("p = %.2g", wilcoxon_p))),
            inherit.aes = FALSE, size = base_size / 4.8
        )
        + scale_colour_manual(values = model_family_palette, name = NULL)
        + scale_fill_manual(values = model_family_palette, name = NULL)
        + scale_y_continuous(limits = c(0, 1.18), breaks = seq(0, 1, 0.25))
        + facet_grid(scope_label ~ task_label, labeller = labeller(scope_label = label_wrap_gen(16)))
        + labs(
            x = NULL, y = paste("Test", all_score_labels[[score_name]]),
            title = paste0("MLP vs. elastic net: ", all_score_labels[[score_name]]),
            subtitle = paste0(
                if (score_name %in% names(score_labels)) {
                    "Points: patients. Diamonds and numbers: all patients pooled. "
                } else {
                    "Points: models, all patients pooled. Diamonds and numbers: median over models. "
                },
                "Crosses: shuffled features\np: elastic net vs. MLP across patients (Wilcoxon, uncorrected)"
            )
        )
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            legend.position = "bottom", strip.text = element_text(face = "bold"),
            plot.subtitle = element_text(size = base_size * 0.8), plot.margin = margin(5.5, 5.5, 5.5, 35)
        )
    )
})
overview_plots

paired_plots <- lapply(names(all_score_labels), function(score_name) {
    paired_df <- scores_df %>%
        filter(metric == score_name, is_point, Metadata_features == "real") %>%
        select(
            profile_label, task_label, scope_label, Metadata_model, Metadata_Biology_PatientTumor,
            Metadata_model_family, score
        ) %>%
        pivot_wider(names_from = Metadata_model_family, values_from = score) %>%
        filter(!is.na(mlp), !is.na(elastic_net))
    (
        ggplot(paired_df, aes(x = mlp, y = elastic_net, colour = scope_label))
        + geom_abline(slope = 1, intercept = 0, linetype = "dashed")
        + geom_point(size = 2, alpha = 0.6)
        + scale_colour_manual(values = scope_palette, name = NULL)
        + facet_grid(task_label ~ profile_label, labeller = label_wrap_gen(18))
        + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
        + labs(
            x = paste0("MLP, test ", all_score_labels[[score_name]]),
            y = paste0("Elastic net, test ", all_score_labels[[score_name]]),
            title = paste0("The same model in both families: ", all_score_labels[[score_name]]),
            subtitle = if (score_name %in% names(score_labels)) {
                "One point per patient"
            } else {
                "One point per model, all patients pooled"
            }
        )
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom", strip.text = element_text(face = "bold"))
    )
})
paired_plots

shuffled_label <- "Shuffled features"
family_fills <- c(model_family_palette, setNames("grey65", shuffled_label))

# pooled score of a binary model, or mean over the one-vs-DMSO models
plot_set_summary <- function(set_df, set_tests_df) {
    bar_df <- set_df %>%
        filter(Metadata_Biology_PatientTumor == "pooled") %>%
        group_by(task_label, scope_label, metric, family_label, Metadata_features) %>%
        summarise(score = mean(score), .groups = "drop") %>%
        mutate(metric_label = factor(unname(all_score_labels[metric]), levels = unname(all_score_labels)))
    shuffled_df <- filter(bar_df, Metadata_features == "shuffled")
    bar_df <- filter(bar_df, Metadata_features == "real")
    note_df <- set_tests_df %>%
        mutate(
            metric_label = factor(unname(all_score_labels[Metadata_metric]), levels = unname(all_score_labels)),
            note = paste0(
                "elastic net better in\n", n_elastic_net_better, " of ", n_patients, " patients",
                if_else(is.na(wilcoxon_p), "", sprintf(", p = %.2g", wilcoxon_p))
            )
        )
    dodge <- position_dodge(width = 0.8)
    plot_row <- function(scores) {
        (
            ggplot(
                filter(bar_df, metric %in% scores),
                aes(x = metric_label, y = score, fill = family_label, group = family_label)
            )
            + geom_col(position = dodge, width = 0.75)
            + geom_errorbar(
                data = filter(shuffled_df, metric %in% scores), aes(ymin = score, ymax = score, linetype = shuffled_label),
                position = dodge, width = 0.75, linewidth = 1
            )
            + geom_text(
                aes(y = score + 0.04, label = sprintf("%.2f", score)), position = dodge,
                size = base_size / 3.6, fontface = "bold"
            )
            + geom_text(
                data = filter(note_df, Metadata_metric %in% scores), aes(x = metric_label, y = 1.14, label = note),
                inherit.aes = FALSE, size = base_size / 4.6, lineheight = 0.9
            )
            + scale_fill_manual(values = model_family_palette, name = NULL)
            + scale_linetype_manual(values = setNames("solid", shuffled_label), name = NULL)
            + scale_y_continuous(limits = c(0, 1.22), breaks = seq(0, 1, 0.25), expand = expansion(mult = c(0, 0.02)))
            + facet_grid(scope_label ~ task_label, labeller = labeller(scope_label = label_wrap_gen(16)))
            + labs(x = NULL, y = "Test score")
            + theme_manuscript(base_size = base_size)
            + theme(strip.text = element_text(face = "bold"), panel.grid.major.x = element_blank())
        )
    }
    wrap_plots(plot_row(names(score_labels)), plot_row(names(model_score_labels)), nrow = 1, guides = "collect") +
        plot_annotation(
            title = "MLP vs. elastic net: test scores",
            subtitle = paste0(
                "Cytotoxic and MEKi models: all patients' test cells pooled. ",
                "Treatment and target models: mean over the models, all patients pooled\n",
                "p: paired Wilcoxon test across patients, not corrected for multiple testing"
            ),
            theme = theme(
                plot.title = element_text(size = base_size * 1.2, face = "bold"),
                plot.subtitle = element_text(size = base_size * 0.85)
            )
        ) & theme(legend.position = "bottom")
}

plot_set_patients <- function(set_df) {
    patient_df <- set_df %>%
        filter(metric %in% names(score_labels), is_point, Metadata_features == "real") %>%
        mutate(
            metric_label = factor(unname(score_labels[metric]), levels = unname(score_labels)),
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor),
                levels = patient_label_levels(Metadata_Biology_PatientTumor)
            )
        )
    (
        ggplot(patient_df, aes(x = family_label, y = score, colour = patient_label, group = patient_label))
        + geom_line(linewidth = 0.9)
        + geom_point(size = 3)
        + scale_colour_manual(values = setNames(
            patient_palette[as.character(sort(unique(patient_df$Metadata_Biology_PatientTumor)))],
            patient_label(sort(unique(patient_df$Metadata_Biology_PatientTumor)))
        ), name = NULL)
        + scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
        + facet_grid(scope_label ~ task_label + metric_label, labeller = labeller(scope_label = label_wrap_gen(16)))
        + labs(x = NULL, y = "Test score", title = "Cytotoxic and MEKi models: both families in every patient")
        + theme_manuscript(base_size = base_size)
        + theme(strip.text = element_text(face = "bold"))
    )
}

plot_set_models <- function(set_df, task, score_name) {
    model_df <- set_df %>%
        filter(Metadata_task == task, metric == score_name, Metadata_Biology_PatientTumor == "pooled") %>%
        mutate(
            model_label = pretty_model(Metadata_model, task),
            group = if_else(Metadata_features == "real", as.character(family_label), shuffled_label)
        )
    real_df <- filter(model_df, Metadata_features == "real")
    model_order <- real_df %>%
        filter(Metadata_model_scope == "all_patients") %>%
        group_by(model_label) %>%
        summarise(score = max(score), .groups = "drop") %>%
        arrange(score) %>%
        pull(model_label)
    model_df$model_label <- factor(model_df$model_label, levels = model_order)
    real_df$model_label <- factor(real_df$model_label, levels = model_order)
    (
        ggplot(real_df, aes(x = score, y = model_label))
        + geom_line(aes(group = model_label), colour = "grey60", linewidth = 1.2)
        + geom_point(
            data = filter(model_df, Metadata_features == "shuffled"), aes(colour = family_label),
            shape = 4, size = 2.5, stroke = 1.1
        )
        + geom_point(aes(colour = family_label), size = 4.5)
        + scale_colour_manual(values = model_family_palette, name = NULL)
        + scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25))
        + facet_wrap(~scope_label)
        + labs(
            x = paste0("Test ", model_score_labels[[score_name]], ", trained class"), y = NULL,
            title = paste0(one_vs_dmso_task_labels[[task]], ": MLP vs. elastic net"),
            subtitle = paste0(
                "All patients' test cells pooled. Crosses: same model trained on shuffled features\n",
                model_score_notes[[score_name]]
            )
        )
        + theme_manuscript(base_size = base_size)
        + theme(
            legend.position = "bottom", strip.text = element_text(face = "bold"),
            plot.title.position = "plot", plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}

plot_set_roc_auc <- function(profile_set) {
    roc_df <- bind_rows(lapply(names(model_family_labels), function(family) {
        read_parquet(file.path(
            module_path(module_dir, "model_results", profile_set, family), "scope_comparison_tuning_vs_test.parquet"
        )) %>%
            mutate(family = family)
    })) %>%
        select(
            family, Metadata_task, Metadata_model, Metadata_model_scope, Metadata_Biology_PatientTumor, test_roc_auc
        ) %>%
        pivot_wider(names_from = family, values_from = test_roc_auc) %>%
        filter(!is.na(mlp), !is.na(elastic_net)) %>%
        mutate(
            task_label = factor(unname(task_labels[Metadata_task]), levels = unname(task_labels)),
            scope_label = relabel_scope(Metadata_model_scope)
        ) %>%
        droplevels()
    note_df <- roc_df %>%
        group_by(task_label, scope_label) %>%
        summarise(
            note = sprintf(
                "MLP better: %d of %d\nMedian: MLP %.2f, elastic net %.2f",
                sum(mlp > elastic_net), n(), median(mlp), median(elastic_net)
            ),
            .groups = "drop"
        )
    (
        ggplot(roc_df, aes(x = mlp, y = elastic_net))
        + geom_abline(slope = 1, intercept = 0, linetype = "dashed")
        + geom_point(aes(colour = scope_label), size = 2.2, alpha = 0.6)
        + geom_text(
            data = note_df, aes(x = 0.01, y = 0.99, label = note), hjust = 0, vjust = 1,
            size = base_size / 4, lineheight = 0.95
        )
        + scale_colour_manual(values = scope_palette, guide = "none")
        + facet_grid(scope_label ~ task_label)
        + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
        + labs(
            x = "MLP, test ROC AUC", y = "Elastic net, test ROC AUC",
            title = "One-vs-DMSO models: ROC AUC of the same model in both families",
            subtitle = "One point per model. Below the dashed line: the MLP is better"
        )
        + theme_manuscript(base_size = base_size)
        + theme(strip.text = element_text(face = "bold"))
    )
}

model_pages <- expand.grid(
    score_name = names(model_score_labels), task = c("target", "treatment"), stringsAsFactors = FALSE
)
for (profile_set in unique(scores_df$Metadata_profile_set)) {
    set_df <- filter(scores_df, Metadata_profile_set == profile_set)
    set_plots <- c(
        list(
            plot_set_summary(set_df, filter(tests_df, Metadata_profile_set == profile_set)),
            plot_set_patients(set_df)
        ),
        unname(Map(function(task, score_name) plot_set_models(set_df, task, score_name),
            model_pages$task, model_pages$score_name)),
        list(plot_set_roc_auc(profile_set))
    )
    set_figures_dir <- module_path(module_dir, "figures", profile_set)
    dir.create(set_figures_dir, recursive = TRUE, showWarnings = FALSE)
    save_plots_pdf(
        lapply(set_plots, add_provenance, profile_set = profile_set),
        file.path(set_figures_dir, "model_family_comparison.pdf"),
        width = c(24, 20, 17, 17, 17, 17, 14), height = c(12, 11, 10, 10, 14, 14, 14)
    )
}

n_sets <- length(unique(scores_df$Metadata_profile_set))
save_plots_pdf(
    lapply(
        c(overview_plots, paired_plots), add_provenance, size = 11,
        profile_sets = drawn_profile_sets
    ),
    output_pdf_path,
    width = c(rep(18, 4), rep(max(14, 8 + 3 * n_sets), 4)), height = 12
)
