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

sharing_path <- file.path(results_dir, "feature_sharing.parquet")
summary_path <- file.path(results_dir, "feature_sharing_summary.parquet")
output_pdf_path <- file.path(figures_dir, "feature_importance_sharing.pdf")

base_size <- 18
TOP_N_PER_GROUP <- 4 # features each treatment or patient adds to its heatmap
sharing_labels <- c(
    shared = "Shared by patients and treatments",
    treatment_specific = "Treatment-specific (shared by patients)",
    patient_specific = "Patient-specific (shared by treatments)",
    unique = "Unique to the patient x treatment"
)
sharing_palette <- setNames(c("#1B7837", "#3B6FA0", "#E08214", "grey75"), unname(sharing_labels))
relabel_sharing <- function(x) factor(unname(sharing_labels[x]), levels = unname(sharing_labels))
direction_fill <- function(name) {
    scale_fill_gradient2(
        low = direction_palette[["down"]], mid = "grey97", high = direction_palette[["up"]],
        limits = c(-1, 1), breaks = c(-1, -0.5, 0, 0.5, 1), labels = c("100%", "50%", "0", "50%", "100%"),
        na.value = "white", name = name, guide = guide_colourbar(barheight = unit(2.2, "in"))
    )
}

add_sharing_labels <- function(df) {
    df %>%
        mutate(
            sharing_label = relabel_sharing(Metadata_sharing),
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor), levels = patient_label_levels(Metadata_Biology_PatientTumor)
            )
        )
}
sharing_df <- add_sharing_labels(read_parquet(sharing_path))
summary_df <- add_sharing_labels(read_parquet(summary_path))
treatment_df <- sharing_df %>%
    filter(Metadata_task == "treatment") %>%
    mutate(model_label = factor(
        pretty_treatment_dose(Metadata_model), levels = model_levels(Metadata_model, "treatment")
    ))
treatment_summary_df <- summary_df %>%
    filter(Metadata_task == "treatment") %>%
    mutate(model_label = factor(
        pretty_treatment_dose(Metadata_model), levels = levels(treatment_df$model_label)
    ))

options(repr.plot.width = 22, repr.plot.height = 11)

plot_shares <- function(group_col, title) {
    share_df <- bind_rows(
        treatment_summary_df %>%
            group_by(group = as.character(.data[[group_col]]), sharing_label) %>%
            summarise(share = mean(share), .groups = "drop") %>%
            mutate(block = "Observed"),
        treatment_summary_df %>%
            group_by(sharing_label) %>%
            summarise(share = mean(share_expected), .groups = "drop") %>%
            mutate(group = "Random features", block = "Chance")
    ) %>%
        mutate(
            group = factor(group, levels = c(levels(treatment_summary_df[[group_col]]), "Random features")),
            block = factor(block, levels = c("Observed", "Chance"))
        )
    (
        ggplot(share_df, aes(x = group, y = share, fill = sharing_label))
        + geom_col(width = 0.85, position = position_stack(reverse = TRUE))
        + geom_text(
            aes(label = if_else(share >= 0.05, sprintf("%.0f", 100 * share), "")),
            position = position_stack(vjust = 0.5, reverse = TRUE), size = base_size / 4.2
        )
        + scale_fill_manual(values = sharing_palette, name = NULL, guide = guide_legend(nrow = 2))
        + scale_y_continuous(labels = scales::percent, expand = expansion(mult = 0))
        + facet_grid(~block, scales = "free_x", space = "free_x")
        + labs(x = NULL, y = "Share of the models' top 25 features", title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(strip.text = element_blank(), panel.grid.major.x = element_blank())
    )
}
overview_plot <- wrap_plots(
    plot_shares("patient_label", "Per patient (mean over treatments)"),
    plot_shares("model_label", "Per treatment (mean over patients)"),
    nrow = 1, widths = c(1, 1.6), guides = "collect"
) + plot_annotation(
    title = "Treatment models: are the important features shared or unique?",
    theme = theme(plot.title = element_text(size = base_size * 1.2, face = "bold"))
) & theme(legend.position = "bottom")
overview_plot

options(repr.plot.width = 24, repr.plot.height = 16)

combination_plot <- (
    ggplot(treatment_summary_df, aes(x = model_label, y = patient_label, fill = share))
    + geom_tile(colour = "white", linewidth = 0.4)
    + geom_text(
        aes(label = sprintf("%.0f", 100 * share), colour = score_text_colour(share)), size = base_size / 4.5
    )
    + scale_fill_score(
        name = "Share of\ntop 25\nfeatures\n", labels = scales::percent,
        guide = guide_colourbar(barheight = unit(2.2, "in"))
    )
    + scale_colour_identity()
    + scale_y_discrete(limits = rev)
    + facet_wrap(~sharing_label, ncol = 2)
    + labs(
        x = NULL, y = NULL, title = "Shared and unique features of every patient x treatment model",
        subtitle = "Percent of the model's top 25 features; the four panels add up to 100. Blank: no model"
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
    + theme(
        panel.grid = element_blank(), strip.text = element_text(face = "bold"),
        plot.subtitle = element_text(size = base_size * 0.8)
    )
)
combination_plot

# top features that recur along one axis (n_col other models), in every
# column of the other axis (x_col)
plot_recurring <- function(df, x_col, n_col, fill_name, title, subtitle) {
    plot_df <- df %>%
        mutate(
            share = sign(coefficient) * (.data[[n_col]] + 1) / (.data[[sub("^n_", "n_other_", n_col)]] + 1)
        ) %>%
        # stand-ins can match different models; keep the best-supported value
        group_by(Metadata_feature, column = .data[[x_col]]) %>%
        slice_max(abs(share), n = 1, with_ties = FALSE) %>%
        ungroup()
    top_features <- plot_df %>%
        group_by(column) %>%
        arrange(desc(abs(share)), rank) %>%
        slice_head(n = TOP_N_PER_GROUP) %>%
        ungroup() %>%
        arrange(column, desc(abs(share))) %>%
        pull(Metadata_feature) %>%
        unique()
    plot_df <- plot_df %>%
        filter(Metadata_feature %in% top_features) %>%
        mutate(feature_label = factor(pretty_feature(Metadata_feature), levels = rev(pretty_feature(top_features))))
    plot <- (
        ggplot(plot_df, aes(x = column, y = feature_label, fill = share))
        + geom_tile(colour = "grey92", linewidth = 0.3)
        + geom_text(
            aes(
                label = .data[[n_col]] + 1, colour = if_else(abs(share) > 0.6, "white", "black")
            ),
            size = base_size / 4.5
        )
        + direction_fill(fill_name)
        + scale_colour_identity()
        + scale_x_discrete(drop = FALSE)
        + labs(x = NULL, y = NULL, title = title, subtitle = subtitle)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            axis.text.y = element_text(size = base_size * 0.75), plot.title.position = "plot",
            plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
    list(plot = plot, height = 6 + 0.27 * length(top_features))
}
direction_note <- "Red: higher in treated cells than in DMSO cells. Blue: lower"

shared_page <- plot_recurring(
    filter(treatment_df, recurs_patients), "model_label", "n_patients", "Share of\nthe treated\npatients\n",
    "Features shared by patients, for each treatment",
    paste0(
        "Numbers: patients with the feature (or a strongly correlated one) in the model's top 25, same direction\n",
        direction_note, ". Blank: no more patients than expected by chance"
    )
)
patient_page <- plot_recurring(
    filter(treatment_df, Metadata_sharing == "patient_specific"), "patient_label", "n_treatments",
    "Share of\nthe patient's\ntreatments\n",
    "Patient-specific features: shared by a patient's treatments, not by other patients given the same treatment",
    paste0(
        "Numbers: the patient's treatments with the feature in the model's top 25, same direction. ", direction_note,
        "\nA patient's treatments are all compared with the same DMSO cells, ",
        "so these features can also reflect its controls"
    )
)
shared_page$plot
patient_page$plot

options(repr.plot.width = 34, repr.plot.height = 26)

plot_unique_grid <- function(df, x_col, title, subtitle, text_size = base_size / 5.5) {
    (
        ggplot(df, aes(x = .data[[x_col]], y = patient_label, fill = if_else(coefficient > 0, "up", "down")))
        + geom_tile(colour = "white", linewidth = 0.8, alpha = 0.35)
        + geom_text(aes(label = feature_text), size = text_size, lineheight = 0.9)
        + scale_fill_manual(
            values = direction_palette, breaks = c("up", "down"),
            labels = c("Higher in treated cells", "Lower in treated cells"), name = NULL
        )
        + scale_x_discrete(position = "top")
        + scale_y_discrete(limits = rev)
        + labs(x = NULL, y = NULL, title = title, subtitle = subtitle)
        + theme_manuscript(base_size = base_size)
        + theme(
            panel.grid = element_blank(), legend.position = "bottom", plot.title.position = "plot",
            plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}
# one part of the feature name per line
feature_lines <- function(feature) gsub("_", "\n", gsub("InformationMeasureOfCorrelation", "InfoMeasCorr", feature))

unique_df <- treatment_df %>%
    filter(Metadata_sharing == "unique") %>%
    group_by(Metadata_model, Metadata_Biology_PatientTumor) %>%
    slice_min(rank, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    mutate(feature_text = feature_lines(Metadata_feature))
# two rows of treatments, so that the feature names stay readable
treatment_names <- levels(droplevels(unique_df$model_label))
if (length(treatment_names) == 0) {
    stop("No treatment has a feature unique to one of its models")
}
halves <- split(
    treatment_names, ceiling(seq_along(treatment_names) / max(length(treatment_names) / 2, 1))
)
unique_plot <- wrap_plots(lapply(seq_along(halves), function(i) {
    plot_unique_grid(
        filter(unique_df, model_label %in% halves[[i]]), "model_label",
        title = if (i == 1) "Most important feature unique to each patient x treatment" else NULL,
        subtitle = if (i == 1) "Not in the top 25 of other patients or other treatments more often than by chance" else NULL
    )
}), ncol = 1, guides = "collect") & theme(legend.position = "bottom")
unique_plot

options(repr.plot.width = 18, repr.plot.height = 13)

control_pages <- lapply(names(binary_task_labels), function(task) {
    task_df <- filter(sharing_df, Metadata_task == task)
    shared_features <- task_df %>%
        filter(Metadata_sharing == "shared") %>%
        group_by(Metadata_feature) %>%
        summarise(n = max(n_patients) + 1, direction = sign(sum(sign(coefficient))), rank = min(rank)) %>%
        arrange(desc(direction), desc(n), rank)
    plot_df <- task_df %>%
        filter(Metadata_feature %in% shared_features$Metadata_feature) %>%
        mutate(
            feature_label = factor(
                pretty_feature(Metadata_feature), levels = rev(pretty_feature(shared_features$Metadata_feature))
            ),
            direction = if_else(coefficient > 0, "up", "down")
        )
    plot <- (
        ggplot(plot_df, aes(x = patient_label, y = feature_label, fill = direction))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_text(aes(label = rank), size = base_size / 4.5, colour = "white", fontface = "bold")
        + scale_fill_manual(
            values = direction_palette, breaks = c("up", "down"),
            labels = c("Higher in treated cells", "Lower in treated cells"), name = NULL
        )
        + scale_x_discrete(drop = FALSE)
        + labs(
            x = NULL, y = NULL, title = paste0(binary_task_labels[[task]], ": features shared by patients"),
            subtitle = paste0(
                "Numbers: rank of the feature in the patient's model. Blank: not in its top 25 ",
                "(a strongly correlated feature can be)"
            )
        )
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            axis.text.y = element_text(size = base_size * 0.75), legend.position = "bottom",
            plot.title.position = "plot", plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
    list(plot = plot, height = 6 + 0.27 * nrow(shared_features))
})
control_unique_df <- sharing_df %>%
    filter(Metadata_task != "treatment", Metadata_sharing == "unique") %>%
    group_by(Metadata_task, Metadata_Biology_PatientTumor) %>%
    slice_min(rank, n = 3, with_ties = FALSE) %>%
    arrange(rank, .by_group = TRUE) %>%
    mutate(place = paste0("#", row_number())) %>%
    ungroup() %>%
    mutate(
        feature_text = gsub("_", " ", Metadata_feature),
        task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))
    )
control_unique_plot <- plot_unique_grid(
    control_unique_df, "place", "Cytotoxic and MEKi models: most important features unique to each patient",
    "Not in the top 25 of other patients more often than by chance", text_size = base_size / 5
) + facet_wrap(~task_label) + theme(strip.text = element_text(face = "bold"), strip.placement = "outside")
lapply(control_pages, `[[`, "plot")
control_unique_plot

all_plots <- c(
    list(overview_plot, combination_plot, shared_page$plot, patient_page$plot, unique_plot),
    lapply(control_pages, `[[`, "plot"), list(control_unique_plot)
)
save_plots_pdf(
    lapply(all_plots, add_provenance, profile_set = PROFILE_SET, family = MODEL_FAMILY), output_pdf_path,
    width = c(24, 26, 22, 20, 36, 18, 18, 32),
    height = c(12, 17, shared_page$height, patient_page$height, 26, vapply(control_pages, `[[`, numeric(1), "height"), 11)
)
