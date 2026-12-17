# Shared ggplot builders for the 7.treatment_predictive_model plots.
#
# The per-model diagnostic notebooks (6, 8, 10, 12, 15) and the assembled figures
# (17 = main Figure 5, 18 = supplemental) all draw their panels with these
# functions, so a panel looks identical wherever it appears and the assembled
# figures are rebuilt from the saved parquet results rather than from
# pre-rendered images.
#
# Requires ggplot2, dplyr, and tidyr to be loaded, and utils/r_plot_themes.r
# (theme_manuscript, tumor_type_palette, custom_treatment_order) and
# utils/r_plot_funcs.r (tumor_type_lookup_for) to be sourced first. The
# functions that label a patient axis read the tumor types from the profiles,
# so the sourcing script must also define root_dir.

split_labels <- c(train = "Train", test = "Test")
split_palette <- c(Train = "#3B6FA0", Test = "#E08214")
cv_score_palette <- c(train = "#3B6FA0", cv = "#E08214")

# Every model is trained on one random 70/30 single-cell split (stratified by
# patient + treatment + dose; no wells or organoids held out) - see
# 0.generate_data_splits. Keep in sync with
# utils/src/treatment_model_utils/profile_sets.py
split_design_label <- "random 70/30 single-cell split (wells seen in training)"
test_unit_label <- "random held-out cells"
cv_score_labels <- c(train = "Train", cv = "Random-cell CV")

module_path <- function(module_dir, kind, ...) {
    #' An output folder (or file) of the module.
    file.path(module_dir, kind, ...)
}

# Profile (featurization) sets - keep in sync with
# utils/src/treatment_model_utils/profile_sets.py
profile_set_labels <- c(
    zedprofiler_sc_3D = "3D ZEDProfiler",
    zedprofiler_sc_3D_z_lt25 = "3D ZEDProfiler (z < 25)",
    zedprofiler_sc_3D_z_ge25 = "3D ZEDProfiler (z >= 25)",
    zedprofiler_sc_3D_norm = "3D ZEDProfiler (no feature selection)",
    sammed_sc_3D = "3D SAM-Med3D",
    morphem_nucleocentric_3D = "3D MorphEm",
    sammed_nucleocentric_3D = "3D SAM-Med3D (nucleocentric)",
    cellprofiler_sc_2D = "2D CellProfiler",
    cellprofiler_sc_2D_middle_slice = "2D CellProfiler (middle slice)",
    cellprofiler_sc_2D_middle_n_slice = "2D CellProfiler (middle n slices)"
)
# keyed by profile set ID; use profile_set_label_palette() to key it by label
profile_set_palette <- setNames(
    c(
        "#1B9E77", "#66A61E", "#A6761D", "#D95F02", "#7570B3", "#E7298A",
        "#1F78B4", "#E6AB02", "#B8860B", "#FFD92F"
    ),
    names(profile_set_labels)
)

profile_set_label_palette <- function(labels = profile_set_labels) {
    #' The palette keyed by display label, looked up by set ID, never by position.
    unknown <- setdiff(names(labels), names(profile_set_palette))
    if (length(unknown) > 0) {
        stop("No colour for profile set(s): ", paste(unknown, collapse = ", "))
    }
    setNames(unname(profile_set_palette[names(labels)]), unname(labels))
}
# featurization family of each profile set, for grouping comparisons
profile_set_families <- c(
    zedprofiler_sc_3D = "3D hand-engineered",
    zedprofiler_sc_3D_z_lt25 = "3D hand-engineered",
    zedprofiler_sc_3D_z_ge25 = "3D hand-engineered",
    zedprofiler_sc_3D_norm = "3D hand-engineered",
    sammed_sc_3D = "3D deep learning",
    morphem_nucleocentric_3D = "3D deep learning",
    sammed_nucleocentric_3D = "3D deep learning",
    cellprofiler_sc_2D = "2D hand-engineered",
    cellprofiler_sc_2D_middle_slice = "2D hand-engineered",
    cellprofiler_sc_2D_middle_n_slice = "2D hand-engineered"
)

# profile file each set is built from - all single-cell, none aggregated
profile_source_labels <- c(
    zedprofiler_sc_3D = "sc_norm_fs",
    zedprofiler_sc_3D_z_lt25 = "sc_norm_fs (z < 25)",
    zedprofiler_sc_3D_z_ge25 = "sc_norm_fs (z >= 25)",
    zedprofiler_sc_3D_norm = "sc_norm (no feature selection)",
    sammed_sc_3D = "sammed_sc_norm_fs",
    morphem_nucleocentric_3D = "nucleocentric_morphem_norm_fs",
    sammed_nucleocentric_3D = "sammed_nucleocentric_norm_fs",
    cellprofiler_sc_2D = "2D max_projection sc_fs",
    cellprofiler_sc_2D_middle_slice = "2D middle_slice sc_fs",
    cellprofiler_sc_2D_middle_n_slice = "2D middle_n_slice sc_fs"
)

# Model families - keep in sync with MODEL_FAMILIES in
# utils/src/treatment_model_utils/profile_sets.py
model_family_labels <- c(mlp = "MLP", elastic_net = "Elastic net")
model_family_palette <- c("MLP" = "#5E3C99", "Elastic net" = "#E66101")

comparison_profile_set_labels <- function() {
    #' profile_set_labels for figures comparing profile sets (all share one design).
    profile_set_labels
}

provenance_label <- function(profile_set = NULL, split_label = NULL, family = NULL,
                             profile_sets = NULL) {
    #' Which profiles, model family and split design a figure was made from.
    #' Leave profile_set / family NULL for figures that compare several, and
    #' give profile_sets (the set IDs drawn) so a partial run is visible.
    profiles <- if (is.null(profile_set)) {
        sprintf(
            "single-cell normalized profiles of %s profile set(s)",
            if (is.null(profile_sets)) "each" else as.character(length(profile_sets))
        )
    } else {
        paste("single-cell", profile_source_labels[[profile_set]])
    }
    if (is.null(split_label)) {
        split_label <- split_design_label
    }
    label <- sprintf("Profiles: %s (not aggregated)  |  Split: %s", profiles, split_label)
    if (is.null(family)) label else paste0("Models: ", model_family_labels[[family]], "  |  ", label)
}

add_provenance <- function(plot, profile_set = NULL, size = 14, split_label = NULL, family = NULL,
                           profile_sets = NULL) {
    #' Stamp provenance_label() on a ggplot or patchwork figure as its caption.
    caption <- provenance_label(profile_set, split_label, family, profile_sets)
    caption_theme <- theme(plot.caption = element_text(size = size, face = "bold", hjust = 1))
    if (inherits(plot, "patchwork")) {
        # wrap first, so the figure keeps its own title and annotation theme
        patchwork::wrap_plots(patchwork::wrap_elements(plot)) +
            patchwork::plot_annotation(caption = caption, theme = caption_theme)
    } else {
        plot + labs(caption = caption) + caption_theme
    }
}

binary_task_labels <- c(
    cytotoxic = "Cytotoxic (Staurosporine + Digoxin) vs. DMSO",
    meki = "MEKi vs. DMSO"
)

# Sequential white -> dark purple confusion-matrix scale. Zero cells stay
# white, so the diagonal and the real confusions stand out, and the
# per-cell text flips to white on the dark end so it stays legible.
confusion_high_colour <- "#3F007D"
confusion_text_flip <- 0.5

patient_label <- function(patient) {
    #' allow_missing: a pooled series ("pooled", "all_patients") has no tumor
    #' type, and the callers replace its label with "Pooled" / "All patients".
    patient <- as.character(patient)
    tumor_types <- tumor_type_lookup_for(patient, root_dir, allow_missing = TRUE)
    paste0(patient, " (", unname(tumor_types[patient]), ")")
}

patient_label_levels <- function(patients) {
    #' Patient labels ordered by tumor type (tumor_type_palette order), then
    #' by patient id - the ordering used by every patient axis in the module.
    patients <- unique(as.character(patients))
    tumor_types <- unname(tumor_type_lookup_for(patients, root_dir, allow_missing = TRUE)[patients])
    patient_label(patients[order(match(tumor_types, names(tumor_type_palette)), patients)])
}

treatment_levels <- function(treatments) {
    #' custom_treatment_order first, then any treatment it does not list.
    treatments <- unique(as.character(treatments))
    c(intersect(custom_treatment_order, treatments), sort(setdiff(treatments, custom_treatment_order)))
}

pretty_treatment_dose <- function(label) {
    #' "Trametinib_10.0" -> "Trametinib 10 µM". DMSO (dosed in %, not µM)
    #' is shown as just "DMSO".
    label <- as.character(label)
    treatment <- sub("_[^_]+$", "", label)
    dose <- suppressWarnings(as.numeric(sub("^.*_", "", label)))
    ifelse(
        treatment == "DMSO", "DMSO",
        paste0(treatment, " ", format(dose, drop0trailing = TRUE, trim = TRUE), " µM")
    )
}

treatment_dose_levels <- function(labels) {
    #' Treatment+dose class labels ordered by custom_treatment_order, then dose.
    labels <- unique(as.character(labels))
    treatment <- sub("_[^_]+$", "", labels)
    dose <- suppressWarnings(as.numeric(sub("^.*_", "", labels)))
    labels[order(match(treatment, treatment_levels(treatment)), dose)]
}

target_short_names <- c(
    "histamine H1 receptor antagonist" = "H1 antagonist",
    "receptor tyrosine kinase inhibitor" = "RTK inhibitor",
    "tyrosine kinase inhibitor" = "TK inhibitor",
    "PI3K and HDAC inhibitor" = "PI3K/HDAC inhibitor"
)

pretty_target <- function(target) {
    #' Shorter display names for the longest target/MOA classes.
    target <- as.character(target)
    ifelse(target %in% names(target_short_names), target_short_names[target], target)
}

target_levels <- function(targets) {
    #' Target/MOA classes, Control first, then alphabetical.
    targets <- unique(as.character(targets))
    c(intersect("Control", targets), sort(setdiff(targets, "Control")))
}

relabel_split <- function(split) {
    factor(unname(split_labels[as.character(split)]), levels = unname(split_labels))
}

# ----------------------------------------------------------------------
# Data splits
# ----------------------------------------------------------------------
plot_split_counts <- function(split_counts_df, base_size = 18, title = "Train / validation / test split") {
    #' Stacked horizontal bars of cells per patient in each split.
    plot_df <- split_counts_df %>%
        group_by(Metadata_Biology_PatientTumor, Metadata_split) %>%
        summarise(n_cells = sum(n_cells), .groups = "drop") %>%
        mutate(
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor),
                levels = rev(patient_label_levels(Metadata_Biology_PatientTumor))
            ),
            Metadata_split = factor(relabel_split(Metadata_split), levels = rev(unname(split_labels)))
        )
    (
        ggplot(plot_df, aes(x = n_cells, y = patient_label, fill = Metadata_split))
        + geom_col(width = 0.75)
        + scale_fill_manual(values = split_palette, breaks = unname(split_labels), name = NULL)
        + scale_x_continuous(expand = expansion(mult = c(0, 0.03)), labels = scales::comma)
        + labs(x = "Single cells", y = NULL, title = title)
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom", panel.grid.major.y = element_blank())
    )
}

# ----------------------------------------------------------------------
# Training curves
# ----------------------------------------------------------------------
plot_hparam_search <- function(trials_df, title, facet_col = NULL, base_size = 16, y_lab = "Score") {
    #' Hyperparameter search: each setting's mean train and CV score against
    #' its regularization strength (weight decay of an MLP, alpha of an
    #' elastic net), with the chosen setting circled. Pruned Optuna trials
    #' (stopped early) have no score and are dropped. A train - CV gap that
    #' widens at weak regularization is overfitting.
    strength <- if ("alpha" %in% names(trials_df)) "alpha" else "weight_decay"
    strength_label <- c(alpha = "Penalty strength (alpha)", weight_decay = "Weight decay")[[strength]]
    trials_df <- filter(trials_df, state == "COMPLETE")
    plot_df <- bind_rows(
        trials_df %>% mutate(split = "train", score = mean_train_score),
        trials_df %>% mutate(split = "cv", score = mean_cv_score)
    )
    p <- (
        ggplot(plot_df, aes(x = .data[[strength]], y = score, colour = split))
        + geom_point(size = 1.8, alpha = 0.7)
        + geom_point(
            data = filter(plot_df, is_best, split == "cv"),
            shape = 21, size = 4, stroke = 1.2, fill = NA, colour = "black"
        )
        + scale_x_log10(labels = scales::label_log())
        + scale_colour_manual(values = cv_score_palette, labels = cv_score_labels, name = NULL)
        + labs(x = strength_label, y = y_lab, title = title)
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom")
    )
    if (!is.null(facet_col)) {
        p <- p + facet_wrap(vars(.data[[facet_col]]))
    }
    p
}

# ----------------------------------------------------------------------
# Confusion matrices
# ----------------------------------------------------------------------
build_confusion_df <- function(predictions_df, class_levels = NULL) {
    #' Row-normalized confusion counts per split from per-cell predictions
    #' (columns Metadata_split, Metadata_true_label, Metadata_predicted_label).
    if (is.null(class_levels)) {
        class_levels <- sort(unique(c(
            predictions_df$Metadata_true_label, predictions_df$Metadata_predicted_label
        )))
    }
    predictions_df %>%
        mutate(across(c(Metadata_true_label, Metadata_predicted_label), as.character)) %>%
        count(Metadata_split, Metadata_true_label, Metadata_predicted_label, name = "n") %>%
        tidyr::complete(
            Metadata_split,
            Metadata_true_label = class_levels,
            Metadata_predicted_label = class_levels,
            fill = list(n = 0)
        ) %>%
        group_by(Metadata_split, Metadata_true_label) %>%
        mutate(fraction = if (sum(n) > 0) n / sum(n) else NA_real_) %>%
        ungroup() %>%
        mutate(
            Metadata_true_label = factor(Metadata_true_label, levels = class_levels),
            Metadata_predicted_label = factor(Metadata_predicted_label, levels = class_levels),
            Metadata_split = relabel_split(Metadata_split)
        )
}

plot_confusion_matrix <- function(
    confusion_df,
    title,
    base_size = 20,
    label_size = 6,
    min_label_percent = 1,
    x_lab = "Predicted label",
    y_lab = "True label"
) {
    #' Row-normalized confusion matrix, one facet per split.
    #'
    #' Cell text is the row percentage (blank below min_label_percent to keep
    #' the matrix readable); it is white on dark cells and black on light ones.
    #' label_size is in ggplot text units (mm).
    plot_df <- confusion_df %>%
        mutate(
            percent = 100 * fraction,
            cell_label = if_else(!is.na(percent) & round(percent) >= min_label_percent, sprintf("%.0f", percent), ""),
            label_colour = if_else(!is.na(fraction) & fraction > confusion_text_flip, "white", "black")
        )
    (
        ggplot(plot_df, aes(x = Metadata_predicted_label, y = Metadata_true_label, fill = fraction))
        + geom_tile(colour = "grey85", linewidth = 0.3)
        + geom_text(aes(label = cell_label, colour = label_colour), size = label_size, fontface = "bold")
        + scale_fill_gradient(
            low = "white", high = confusion_high_colour, limits = c(0, 1),
            labels = scales::percent, na.value = "grey90", name = "Row %",
            guide = guide_colourbar(barheight = unit(2.2, "in"), barwidth = unit(0.35, "in"))
        )
        + scale_colour_identity()
        + scale_y_discrete(limits = rev)
        + facet_wrap(~Metadata_split)
        + coord_equal()
        + labs(x = x_lab, y = y_lab, title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            panel.grid = element_blank(),
            strip.text = element_text(size = base_size * 1.1, face = "bold")
        )
    )
}

# ----------------------------------------------------------------------
# Reported scores
# ----------------------------------------------------------------------
# PR AUC (average precision) and F1 of the treated class at P >= 0.5. Their
# no-skill level depends on the fraction of treated cells, so it is saved next
# to each score (<score>_no_skill; utils/src/treatment_model_utils/scoring.py).
score_labels <- c(average_precision = "PR AUC", f1 = "F1")
# The treatment and target one-vs-DMSO models are many binary models, so they
# are scored as a group and by their own probability instead
# (10.evaluate_one_vs_dmso_models; utils/src/treatment_model_utils/one_vs_dmso.py):
# p_predicted is the share of a class's cells that the task's models together
# call that class; mean_probability is the model's mean probability of its class.
model_score_labels <- c(p_predicted = "P(predicted as class)", mean_probability = "Mean P(class)")
all_score_labels <- c(score_labels, model_score_labels)
model_score_notes <- c(
    p_predicted = paste(
        "P(predicted as class): share of the cells that all models of the task together call",
        "the model's class (highest probability, above 0.5; otherwise DMSO)"
    ),
    mean_probability = "Mean P(class): the model's own mean probability of its class"
)
model_no_skill_notes <- c(
    p_predicted = "Parentheses: no higher than a random call at the same rate",
    mean_probability = "Parentheses: no higher than on DMSO cells"
)
no_skill_note <- "Parentheses: no better than the no-skill level"

score_tile_label <- function(value, no_skill) {
    #' Heatmap tile text: ".85", or "(.18)" for a score at or below no skill.
    text <- sub("^0", "", sprintf("%.2f", value))
    case_when(
        is.na(value) ~ "",
        value <= no_skill ~ paste0("(", text, ")"),
        TRUE ~ text
    )
}

scale_fill_score <- function(name, ...) {
    #' Sequential 0-1 fill shared by every score heatmap. Not diverging: no
    #' score has a fixed chance level to centre a diverging scale on.
    scale_fill_viridis_c(
        option = "magma", direction = -1, limits = c(0, 1), breaks = seq(0, 1, 0.25),
        na.value = "grey85", name = name, ...
    )
}

score_text_colour <- function(value) if_else(!is.na(value) & value > 0.5, "white", "black")

# ----------------------------------------------------------------------
# Binary (cytotoxic / MEKi vs. DMSO) classifiers
# ----------------------------------------------------------------------
plot_binary_pr_curves <- function(
    pr_curve_df, base_size = 18, title = NULL, facet_cols = NULL, legend_rows = NULL
) {
    #' Per-patient (thin, coloured by tumor type) and pooled (thick, black)
    #' precision-recall curves, one facet per binary task. Pass a single
    #' split's rows.
    plot_df <- pr_curve_df %>%
        mutate(
            is_pooled = series == "pooled",
            colour_key = if_else(
                is_pooled, "Pooled",
                unname(tumor_type_lookup_for(series, root_dir, allow_missing = TRUE)[series])
            ),
            task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))
        )
    pooled_ap_df <- plot_df %>%
        filter(is_pooled) %>%
        distinct(task_label, average_precision) %>%
        mutate(label = sprintf("Pooled PR AUC = %.2f", average_precision))
    (
        ggplot(plot_df, aes(x = recall, y = precision, group = series, colour = colour_key))
        + geom_line(data = filter(plot_df, !is_pooled), linewidth = 0.7, alpha = 0.7)
        + geom_line(data = filter(plot_df, is_pooled), linewidth = 1.8)
        + geom_text(
            data = pooled_ap_df, aes(x = 0.03, y = 0.04, label = label),
            hjust = 0, vjust = 0, size = base_size / 3, inherit.aes = FALSE
        )
        + scale_colour_manual(
            values = c(tumor_type_palette, Pooled = "black"),
            breaks = c(names(tumor_type_palette), "Pooled"), name = NULL
        )
        + facet_wrap(~task_label, ncol = facet_cols, labeller = label_wrap_gen(28))
        + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
        + guides(colour = guide_legend(nrow = legend_rows))
        + labs(x = "Recall", y = "Precision", title = title)
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom", strip.text = element_text(face = "bold"))
    )
}

plot_binary_patient_metrics <- function(summary_df, metric = "average_precision", base_size = 16) {
    #' Per-patient train vs. test score (a name of score_labels), faceted by
    #' binary task. Black ticks: no-skill level of the same cells.
    metric_label <- score_labels[[metric]]
    plot_df <- summary_df %>%
        filter(Metadata_Biology_PatientTumor != "pooled") %>%
        mutate(
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor),
                levels = rev(patient_label_levels(Metadata_Biology_PatientTumor))
            ),
            Metadata_split = factor(relabel_split(Metadata_split), levels = c("Test", "Train")),
            task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))
        )
    (
        ggplot(plot_df, aes(x = .data[[metric]], y = patient_label, fill = Metadata_split))
        + geom_col(position = position_dodge(width = 0.8), width = 0.7)
        + geom_point(
            aes(x = .data[[paste0(metric, "_no_skill")]]), position = position_dodge(width = 0.8),
            shape = "|", size = base_size / 4, show.legend = FALSE
        )
        + scale_fill_manual(values = split_palette, breaks = c("Train", "Test"), name = NULL)
        + scale_x_continuous(limits = c(0, 1), oob = scales::oob_keep, expand = expansion(mult = c(0, 0.02)))
        + facet_wrap(~task_label, labeller = label_wrap_gen(28))
        + labs(x = metric_label, y = NULL, title = paste0("Per-patient ", metric_label, " (tick: no skill)"))
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom")
    )
}

control_treatments <- c("DMSO", "Digoxin", "Staurosporine")
# the MEK1/2 inhibitors of the binary `meki` task (1.train_binary_mlp_models)
meki_treatments <- c("Binimetinib", "Mirdametinib", "Selumetinib", "Trametinib")
treatment_group_levels <- c("Controls", "MEKi", "Other treatments")

add_treatment_dose_columns <- function(df) {
    #' Adds Metadata_treatment_dose (e.g. "Trametinib 10 µM"; ordered with
    #' the controls DMSO, Digoxin, Staurosporine first, then
    #' custom_treatment_order, then dose) and Metadata_treatment_group
    #' (Controls / MEKi / Other treatments).
    treatment <- as.character(df$Metadata_Experiment_Treatment)
    dose <- df$Metadata_Experiment_Dose
    raw_label <- paste0(treatment, "_", dose)
    treatment_order <- c(control_treatments, setdiff(treatment_levels(treatment), control_treatments))
    level_df <- unique(data.frame(raw_label = raw_label, treatment = treatment, dose = dose))
    level_df <- level_df[order(match(level_df$treatment, treatment_order), level_df$dose), ]
    df$Metadata_treatment_dose <- factor(
        pretty_treatment_dose(raw_label), levels = unique(pretty_treatment_dose(level_df$raw_label))
    )
    df$Metadata_treatment_group <- factor(
        case_when(
            treatment %in% control_treatments ~ "Controls",
            treatment %in% meki_treatments ~ "MEKi",
            TRUE ~ "Other treatments"
        ),
        levels = treatment_group_levels
    )
    df
}

plot_binary_inference_heatmap <- function(summary_df, base_size = 16, title = NULL) {
    #' Patient x treatment+dose heatmap of the mean predicted positive-class
    #' probability. One row of panels per binary task; columns are split into
    #' three blocks: controls (DMSO, Digoxin, Staurosporine), MEK1/2
    #' inhibitors, and all other treatments.
    plot_df <- add_treatment_dose_columns(summary_df) %>%
        mutate(
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor),
                levels = rev(patient_label_levels(Metadata_Biology_PatientTumor))
            ),
            task_label = factor(unname(binary_task_labels[Metadata_task]), levels = unname(binary_task_labels))
        ) %>%
        tidyr::complete(
            task_label, patient_label,
            tidyr::nesting(Metadata_treatment_group, Metadata_treatment_dose)
        )
    (
        ggplot(
            plot_df,
            aes(x = Metadata_treatment_dose, y = patient_label, fill = Metadata_predicted_probability_mean)
        )
        + geom_tile(colour = "white", linewidth = 0.4)
        + scale_fill_distiller(
            palette = "RdBu", direction = -1, limits = c(0, 1), na.value = "grey85",
            name = "Mean P(positive\nclass)\n",
            guide = guide_colourbar(barheight = unit(2.5, "in"))
        )
        + facet_grid(
            task_label ~ Metadata_treatment_group,
            scales = "free_x", space = "free_x",
            labeller = labeller(task_label = label_wrap_gen(22))
        )
        + labs(x = NULL, y = NULL, title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            panel.grid = element_blank(),
            panel.spacing.x = unit(0.4, "in"),
            panel.spacing.y = unit(0.25, "in"),
            strip.text = element_text(face = "bold")
        )
    )
}

plot_binary_probability_scatter <- function(summary_df, base_size = 16, title = NULL) {
    #' Mean P(cytotoxic-like) vs. mean P(MEKi-like) per treatment+dose,
    #' faceted by tumor type. Small faded points are single patients; large
    #' labeled points are the tumor-type mean of those patients.
    patient_df <- add_treatment_dose_columns(summary_df) %>%
        select(
            Metadata_task, Metadata_Biology_PatientTumor, Metadata_Experiment_Treatment,
            Metadata_Experiment_Dose, Metadata_treatment_dose, Metadata_predicted_probability_mean
        ) %>%
        tidyr::pivot_wider(names_from = Metadata_task, values_from = Metadata_predicted_probability_mean) %>%
        filter(!is.na(cytotoxic), !is.na(meki)) %>%
        mutate(
            Metadata_Biology_TumorType = factor(
                unname(tumor_type_lookup_for(Metadata_Biology_PatientTumor, root_dir)[Metadata_Biology_PatientTumor]),
                levels = names(tumor_type_palette)
            ),
            dose_label = factor(
                if_else(Metadata_Experiment_Treatment == "DMSO", "Vehicle",
                    paste0(format(Metadata_Experiment_Dose, drop0trailing = TRUE, trim = TRUE), " µM")),
                levels = c("Vehicle", "1 µM", "10 µM")
            )
        )
    tumor_type_df <- patient_df %>%
        group_by(Metadata_Biology_TumorType, Metadata_Experiment_Treatment, Metadata_treatment_dose, dose_label) %>%
        summarise(cytotoxic = mean(cytotoxic), meki = mean(meki), n_patients = n(), .groups = "drop") %>%
        mutate(Metadata_Biology_TumorType = droplevels(Metadata_Biology_TumorType))
    tumor_type_counts <- patient_df %>%
        distinct(Metadata_Biology_TumorType, Metadata_Biology_PatientTumor) %>%
        count(Metadata_Biology_TumorType)
    facet_labels <- setNames(
        paste0(tumor_type_counts$Metadata_Biology_TumorType, " (n = ", tumor_type_counts$n, " patients)"),
        tumor_type_counts$Metadata_Biology_TumorType
    )
    (
        ggplot(patient_df, aes(x = cytotoxic, y = meki, colour = Metadata_Experiment_Treatment))
        + geom_hline(yintercept = 0.5, linetype = "dashed", colour = "grey60")
        + geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey60")
        + geom_point(aes(shape = dose_label), size = 2, alpha = 0.3)
        + geom_point(data = tumor_type_df, aes(shape = dose_label), size = 6, stroke = 1.2)
        + ggrepel::geom_text_repel(
            data = tumor_type_df, aes(label = Metadata_treatment_dose),
            size = base_size / 4.5, max.overlaps = Inf, min.segment.length = 0,
            seed = 0, show.legend = FALSE
        )
        + scale_colour_manual(values = custom_treatment_palette, guide = "none")
        + scale_shape_manual(values = c(Vehicle = 15, "1 µM" = 16, "10 µM" = 17), name = "Dose")
        + facet_wrap(
            ~Metadata_Biology_TumorType, nrow = 1, drop = TRUE,
            labeller = labeller(Metadata_Biology_TumorType = facet_labels)
        )
        + coord_equal(xlim = c(0, 1), ylim = c(0, 1))
        + labs(
            x = "Mean P(cytotoxic-like)", y = "Mean P(MEKi-like)", title = title
        )
        + theme_manuscript(base_size = base_size)
        + theme(legend.position = "bottom", strip.text = element_text(face = "bold"))
    )
}

# ----------------------------------------------------------------------
# One-vs-DMSO models (one per treatment + dose, one per target)
# ----------------------------------------------------------------------
one_vs_dmso_task_labels <- c(treatment = "Treatment + dose models", target = "Target / MOA models")
scope_labels <- c(per_patient = "One model per patient", all_patients = "One model, all patients")
scope_palette <- setNames(c("#E08214", "#3B6FA0"), unname(scope_labels))

relabel_scope <- function(scope) {
    factor(unname(scope_labels[as.character(scope)]), levels = unname(scope_labels))
}

pretty_model <- function(model, task) {
    #' Display name of a one-vs-DMSO model's positive class.
    if (task == "treatment") pretty_treatment_dose(model) else pretty_target(model)
}

model_levels <- function(models, task) {
    #' Display names of the models, in the order of the tested treatments
    #' (treatment models) or of target_levels() (target models).
    if (task == "target") {
        return(pretty_target(target_levels(models)))
    }
    models <- unique(as.character(models))
    level_df <- data.frame(
        Metadata_Experiment_Treatment = sub("_[^_]+$", "", models),
        Metadata_Experiment_Dose = as.numeric(sub("^.*_", "", models))
    )
    ordered_labels <- levels(add_treatment_dose_columns(level_df)$Metadata_treatment_dose)
    intersect(ordered_labels, pretty_treatment_dose(models))
}

plot_cross_test_heatmap <- function(
    cross_test_df, task, scope, metric = "p_predicted",
    patient = "pooled", base_size = 16, label_size = base_size / 4.5, title = NULL
) {
    #' Every model (rows) tested on every treatment (columns), from
    #' 10.evaluate_one_vs_dmso_models: a name of model_score_labels on the
    #' tested treatment's cells. With p_predicted, a row is how often each
    #' treatment is called the model's class. Black outlines mark the
    #' treatments a model was trained on. Grey: too few shared cells for a
    #' score. Parentheses: at or below the no-skill level.
    plot_df <- cross_test_df %>%
        filter(
            Metadata_task == task, Metadata_model_scope == scope,
            Metadata_Biology_PatientTumor == patient
        ) %>%
        add_treatment_dose_columns() %>%
        mutate(
            value = .data[[metric]],
            no_skill = .data[[paste0(metric, "_no_skill")]],
            model_label = factor(
                pretty_model(Metadata_model, task), levels = rev(model_levels(Metadata_model, task))
            )
        )
    # treatments a model could not be tested on are drawn as empty tiles
    tile_df <- tidyr::complete(
        plot_df, model_label, tidyr::nesting(Metadata_treatment_group, Metadata_treatment_dose)
    )
    (
        ggplot(tile_df, aes(x = Metadata_treatment_dose, y = model_label, fill = value))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_tile(
            data = filter(plot_df, Metadata_relation == "trained"),
            fill = NA, colour = "black", linewidth = 1, width = 0.94, height = 0.94
        )
        + geom_text(
            aes(label = score_tile_label(value, no_skill), colour = score_text_colour(value)),
            size = label_size
        )
        + scale_fill_score(
            name = paste0(gsub(" ", "\n", model_score_labels[[metric]]), ",\ntested\ntreatment\n"),
            guide = guide_colourbar(barheight = unit(2.2, "in"))
        )
        + scale_colour_identity()
        + facet_grid(~Metadata_treatment_group, scales = "free_x", space = "free_x")
        + labs(x = "Tested treatment", y = "Model (trained vs. DMSO)", title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            panel.grid = element_blank(), plot.subtitle = element_text(size = base_size * 0.8),
            # the two-column "Controls" strip is narrower than its label
            strip.text = element_text(face = "bold"), strip.clip = "off",
            panel.spacing.x = unit(0.25, "in")
        )
    )
}

plot_target_confusion <- function(
    confusion_df, scope = "all_patients", base_size = 16, label_size = base_size / 4.5, title = NULL
) {
    #' True target (rows) against the target the target models together predict for
    #' each test cell (columns), from 10.evaluate_one_vs_dmso_models. Rows add
    #' up to 1; the diagonal (black outline) is each target's
    #' P(predicted as class). Same fill scale as the other score heatmaps.
    class_levels <- c("DMSO", model_levels(setdiff(confusion_df$Metadata_true, "DMSO"), "target"))
    plot_df <- confusion_df %>%
        filter(Metadata_model_scope == scope) %>%
        mutate(
            true_label = factor(pretty_target(Metadata_true), levels = class_levels),
            called_label = factor(pretty_target(Metadata_called), levels = class_levels)
        ) %>%
        arrange(true_label) %>%
        mutate(row_label = paste0(true_label, " (n = ", n_true_cells, ")")) %>%
        mutate(row_label = factor(row_label, levels = rev(unique(row_label))))
    (
        ggplot(plot_df, aes(x = called_label, y = row_label, fill = fraction))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_tile(
            data = filter(plot_df, Metadata_true == Metadata_called),
            fill = NA, colour = "black", linewidth = 1, width = 0.94, height = 0.94
        )
        + geom_text(
            aes(label = sub("^0", "", sprintf("%.2f", fraction)), colour = score_text_colour(fraction)),
            size = label_size
        )
        + scale_fill_score(
            name = "Share of\nthe true\ntarget's\ncells\n", guide = guide_colourbar(barheight = unit(2.2, "in"))
        )
        + scale_colour_identity()
        + labs(x = "Predicted", y = "True label", title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(panel.grid = element_blank(), plot.subtitle = element_text(size = base_size * 0.8))
    )
}

# per-patient model gaps (one_vs_dmso_per_patient_coverage.parquet), as tile text
coverage_gap_labels <- c(no_cells = "n/a", too_few_cells = "<n")
coverage_gap_note <- paste0(
    "n/a: the patient has no cells of the target (not given, or none left)\n",
    "<n: too few cells to train or test a model"
)

plot_patient_model_heatmap <- function(
    performance_df, task, scope, metric = "p_predicted",
    base_size = 16, label_size = base_size / 4.5, title = NULL,
    coverage_df = NULL, min_patients = 3
) {
    #' Each model's test score (a name of model_score_labels) on its own
    #' class, per patient. Grey: no score. Parentheses: at or below the
    #' no-skill level. coverage_df (optional, per-patient scope only): rows of
    #' one_vs_dmso_per_patient_coverage.parquet. With it, models whose class
    #' fewer than min_patients patients have cells of are dropped, and every
    #' grey tile is labelled with its reason (coverage_gap_labels).
    plot_df <- performance_df %>%
        filter(
            Metadata_task == task, Metadata_model_scope == scope,
            Metadata_Biology_PatientTumor != "pooled"
        ) %>%
        mutate(Metadata_model = as.character(Metadata_model))
    use_coverage <- !is.null(coverage_df) && scope == "per_patient"
    if (use_coverage) {
        coverage_df <- coverage_df %>%
            filter(Metadata_task == task, Metadata_model_scope == scope) %>%
            mutate(Metadata_model = as.character(Metadata_model))
        kept_models <- coverage_df %>%
            filter(Metadata_coverage != "no_cells") %>%
            count(Metadata_model) %>%
            filter(n >= min_patients) %>%
            pull(Metadata_model)
        # every patient x model of the kept models, scored or not
        plot_df <- plot_df %>%
            filter(Metadata_model %in% kept_models) %>%
            select(-any_of("Metadata_coverage")) %>%
            full_join(
                coverage_df %>%
                    filter(Metadata_model %in% kept_models) %>%
                    select(Metadata_model, Metadata_Biology_PatientTumor, Metadata_coverage),
                by = c("Metadata_model", "Metadata_Biology_PatientTumor")
            )
    }
    plot_df <- plot_df %>%
        mutate(
            value = .data[[metric]],
            no_skill = .data[[paste0(metric, "_no_skill")]],
            model_label = factor(
                pretty_model(Metadata_model, task), levels = model_levels(Metadata_model, task)
            ),
            patient_label = factor(
                patient_label(Metadata_Biology_PatientTumor),
                levels = rev(patient_label_levels(Metadata_Biology_PatientTumor))
            )
        ) %>%
        tidyr::complete(model_label, patient_label)
    plot_df$tile_label <- score_tile_label(plot_df$value, plot_df$no_skill)
    if (use_coverage) {
        # trained but unscored (too few test cells) counts as too few cells
        gap <- dplyr::coalesce(plot_df$Metadata_coverage, "too_few_cells")
        gap[gap == "trained"] <- "too_few_cells"
        plot_df$tile_label <- if_else(
            is.na(plot_df$value), unname(coverage_gap_labels[gap]), plot_df$tile_label
        )
    }
    (
        ggplot(plot_df, aes(x = model_label, y = patient_label, fill = value))
        + geom_tile(colour = "white", linewidth = 0.4)
        + geom_text(
            aes(label = tile_label, colour = score_text_colour(value)),
            size = label_size
        )
        + scale_fill_score(
            name = paste0(gsub(" ", "\n", model_score_labels[[metric]]), ",\ntrained\nclass\n"),
            guide = guide_colourbar(barheight = unit(2.2, "in"))
        )
        + scale_colour_identity()
        + labs(x = NULL, y = NULL, title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(panel.grid = element_blank(), plot.subtitle = element_text(size = base_size * 0.8))
    )
}

plot_model_performance <- function(
    performance_df, task, metric = "p_predicted", shuffled_df = NULL, base_size = 16, title = NULL
) {
    #' Each model's test score (a name of model_score_labels) on its own
    #' class, for both scopes: small points
    #' are patients, diamonds are all patients pooled, and ticks are the
    #' no-skill level of the pooled cells. Models are ordered by
    #' the pooled score of the all-patient model. shuffled_df (optional): rows
    #' of shuffled_model_metrics.parquet, drawn as open circles.
    plot_df <- performance_df %>%
        filter(Metadata_task == task, !is.na(.data[[metric]])) %>%
        mutate(
            value = .data[[metric]],
            no_skill = .data[[paste0(metric, "_no_skill")]],
            model_label = pretty_model(Metadata_model, task),
            scope_label = relabel_scope(Metadata_model_scope)
        )
    pooled_df <- filter(plot_df, Metadata_Biology_PatientTumor == "pooled")
    model_order <- pooled_df %>%
        filter(Metadata_model_scope == "all_patients") %>%
        arrange(value) %>%
        pull(model_label)
    plot_df$model_label <- factor(plot_df$model_label, levels = model_order)
    pooled_df$model_label <- factor(pooled_df$model_label, levels = model_order)
    p <- (
        ggplot(
            filter(plot_df, Metadata_Biology_PatientTumor != "pooled"),
            aes(x = value, y = model_label, colour = scope_label)
        )
        + geom_point(data = pooled_df, aes(x = no_skill), shape = "|", size = 5, colour = "grey30")
        + geom_point(
            position = position_jitter(width = 0, height = 0.12, seed = 0), size = 1.6, alpha = 0.5
        )
        + geom_point(data = pooled_df, aes(fill = scope_label), shape = 23, size = 4, colour = "black")
        + geom_text(
            data = pooled_df, aes(x = 1.07, label = sprintf("%.2f", value)),
            size = base_size / 4.2, colour = "black", fontface = "bold"
        )
    )
    if (!is.null(shuffled_df)) {
        shuffled_pooled_df <- shuffled_df %>%
            filter(
                Metadata_model_type == "one_vs_dmso", Metadata_task == task,
                Metadata_features == "shuffled", Metadata_Biology_PatientTumor == "pooled"
            ) %>%
            group_by(Metadata_model, Metadata_model_scope) %>%
            summarise(value = mean(.data[[metric]]), .groups = "drop") %>%
            mutate(
                model_label = factor(pretty_model(Metadata_model, task), levels = model_order),
                scope_label = relabel_scope(Metadata_model_scope)
            )
        p <- (
            p
            + geom_point(data = shuffled_pooled_df, shape = 21, size = 3, colour = "grey20", fill = "white")
            + geom_text(
                data = shuffled_pooled_df, aes(x = 1.19, label = sprintf("%.2f", value)),
                size = base_size / 4.2, colour = "grey35", fontface = "italic"
            )
        )
    }
    (
        p
        + scale_colour_manual(values = scope_palette, guide = "none")
        + scale_fill_manual(values = scope_palette, guide = "none")
        + scale_x_continuous(
            limits = c(0, if (is.null(shuffled_df)) 1.12 else 1.24), breaks = seq(0, 1, 0.25)
        )
        + facet_wrap(~scope_label)
        + labs(x = paste0("Test ", model_score_labels[[metric]], ", trained class"), y = NULL, title = title)
        + theme_manuscript(base_size = base_size)
        + theme(strip.text = element_text(face = "bold"), plot.subtitle = element_text(size = base_size * 0.8))
    )
}

# ----------------------------------------------------------------------
# Single-cell image crops (target vs. DMSO models)
# ----------------------------------------------------------------------
channel_colours <- c(DNA = "#00A6D6", ER = "#00A651", AGP = "#CC00CC", Mito = "#D7191C")

plot_moa_crops <- function(crops_df, base_size = 16, title = NULL, scalebar_um = 10) {
    #' Montage of correct and incorrect single-cell predictions, from the long
    #' pixel table written by 22.extract_moa_single_cell_crops (one row per
    #' pixel; the colour column is already composited): one column per true
    #' target/MOA class, ordered from the most to the least accurate class
    #' (left to right), correct examples above incorrect ones. Every crop has
    #' its own scale bar. A missing example is left as an empty cell.
    class_df <- crops_df %>%
        distinct(Metadata_true_label, Metadata_class_called_treated) %>%
        arrange(desc(Metadata_class_called_treated)) %>%
        # the share this target's own model calls treated, with no other model
        # competing for the cell: not the diagonal of the confusion matrix
        mutate(class_label = sprintf(
            "%s\n%.0f%% called treated",
            pretty_target(Metadata_true_label), 100 * Metadata_class_called_treated
        ))
    row_df <- crops_df %>%
        distinct(Metadata_outcome, Metadata_example_number) %>%
        arrange(Metadata_outcome, Metadata_example_number) %>%
        mutate(row_key = paste(Metadata_outcome, Metadata_example_number))
    row_names <- setNames(
        c(correct = "Correct", incorrect = "Incorrect")[row_df$Metadata_outcome], row_df$row_key
    )
    plot_df <- crops_df %>%
        mutate(
            class_label = factor(
                class_df$class_label[match(Metadata_true_label, class_df$Metadata_true_label)],
                levels = class_df$class_label
            ),
            row_key = factor(paste(Metadata_outcome, Metadata_example_number), levels = row_df$row_key)
        )
    crop_size <- max(plot_df$x) + 1
    text_df <- plot_df %>%
        filter(x == 0, y == 0) %>%
        mutate(
            source_label = paste0(
                pretty_treatment_dose(paste0(Metadata_Experiment_Treatment, "_", Metadata_Experiment_Dose)),
                "\n", Metadata_Biology_PatientTumor
            ),
            predicted_label = if_else(
                Metadata_outcome == "incorrect",
                paste0("Predicted:\n", pretty_target(Metadata_predicted_label)), ""
            )
        )
    scalebar_df <- text_df %>%
        mutate(
            x = 0.95 * crop_size - scalebar_um / Metadata_Microscopy_XResolutionUm,
            xend = 0.95 * crop_size,
            y = 0.95 * crop_size
        )
    # invisible points that only exist to draw the stain colour legend
    legend_df <- text_df %>%
        slice(rep(1, length(channel_colours))) %>%
        mutate(channel = factor(names(channel_colours), levels = names(channel_colours)), x = 0, y = 0)
    # a wider gap separates the correct rows from the incorrect rows
    row_gaps <- if_else(diff(as.integer(factor(row_df$Metadata_outcome))) == 0, 0.08, 0.4)
    (
        ggplot(plot_df, aes(x = x, y = y))
        + geom_raster(aes(fill = colour))
        + geom_point(data = legend_df, aes(colour = channel), alpha = 0)
        + geom_text(
            data = text_df, aes(x = 0.03 * crop_size, y = 0.03 * crop_size, label = source_label),
            colour = "white", hjust = 0, vjust = 1, lineheight = 0.9, size = base_size / 4.5
        )
        + geom_label(
            data = filter(text_df, predicted_label != ""),
            aes(x = 0.03 * crop_size, y = 0.97 * crop_size, label = predicted_label),
            colour = "black", fill = "#FFD92F", hjust = 0, vjust = 0, fontface = "bold",
            lineheight = 0.9, size = base_size / 5
        )
        + geom_segment(
            data = scalebar_df, aes(xend = xend, yend = y), colour = "white", linewidth = 1.5
        )
        + geom_text(
            data = scalebar_df, aes(x = (x + xend) / 2, y = y, label = paste0(scalebar_um, " µm")),
            colour = "white", vjust = -0.5, size = base_size / 5
        )
        + scale_fill_identity()
        + scale_colour_manual(values = channel_colours, name = "Stain")
        + scale_x_continuous(expand = c(0, 0))
        + scale_y_reverse(expand = c(0, 0))
        + facet_grid(row_key ~ class_label, labeller = labeller(row_key = row_names))
        + coord_equal()
        + labs(title = title)
        + theme_manuscript(base_size = base_size)
        + theme(
            axis.title = element_blank(), axis.text = element_blank(), axis.ticks = element_blank(),
            panel.grid = element_blank(), panel.border = element_blank(),
            panel.background = element_rect(fill = "grey95", colour = NA),
            panel.spacing.x = unit(0.08, "in"), panel.spacing.y = unit(row_gaps, "in"),
            strip.text = element_text(face = "bold", size = base_size * 0.85),
            legend.position = "bottom"
        )
        + guides(colour = guide_legend(override.aes = list(alpha = 1, size = 7, shape = 15)))
    )
}

read_shuffled_metrics <- function(
    module_dir, profile_sets, family = "mlp", file_name = "shuffled_model_metrics.parquet"
) {
    #' Test scores of every real model of a family and its shuffled-feature
    #' versions (14.evaluate_shuffled_models), for the given profile sets.
    #' Pass file_name = "shuffled_pr_curve_points.parquet" for the cytotoxic
    #' and MEKi models' precision-recall curves. Sets that have not been run
    #' yet are reported and left out.
    paths <- setNames(
        file.path(module_path(module_dir, "model_results"), profile_sets, family, file_name),
        profile_sets
    )
    missing <- profile_sets[!file.exists(paths)]
    if (length(missing) > 0) {
        message("No scored ", model_family_labels[[family]], " models yet for: ", paste(missing, collapse = ", "))
    }
    dplyr::bind_rows(lapply(unname(paths[file.exists(paths)]), arrow::read_parquet))
}

# ----------------------------------------------------------------------
# Elastic net feature importances
# ----------------------------------------------------------------------
# colours of the 3D and 2D feature types (2D names are mapped onto the 3D
# ones in utils/src/treatment_model_utils/feature_names.py)
importance_type_palette <- c(
    feature_type_palette,
    RadialDistribution = feature_type_palette_2D[["RadialDistribution"]],
    Children = "#999999", SAMMed3D = "#4D4D4D", CHAMMI75 = "#4D4D4D"
)

pretty_feature <- function(feature) {
    #' Feature name with spaces, so it wraps and reads as words.
    gsub("_", " ", as.character(feature))
}

plot_top_features <- function(importances_df, top_n = 25, base_size = 16, title = NULL) {
    #' Coefficients of one model's most important features, coloured by
    #' feature type. Open circles: the coefficients' sign did not hold in
    #' every CV fold. Dashed lines: the mean largest |coefficient| of the same
    #' model refit on shuffled features.
    top_df <- importances_df %>%
        filter(!is.na(rank), rank <= top_n) %>%
        mutate(
            feature_label = reorder(pretty_feature(Metadata_feature), coefficient),
            stable = fold_agreement == 1
        )
    noise <- unique(top_df$shuffled_max_importance)
    (
        ggplot(top_df, aes(x = coefficient, y = feature_label, colour = Metadata_feature_type))
        + geom_vline(xintercept = 0, colour = "grey40")
        + geom_vline(xintercept = c(-noise, noise), linetype = "dashed", colour = "grey50")
        + geom_segment(aes(xend = 0, yend = feature_label), linewidth = 1)
        + geom_point(aes(shape = stable), size = 4, fill = "white", stroke = 1.3)
        + scale_shape_manual(
            values = c(`TRUE` = 19, `FALSE` = 21), breaks = c(TRUE, FALSE), drop = FALSE,
            labels = c("Same sign in every CV fold", "Not in every fold"), name = NULL
        )
        + scale_colour_manual(values = importance_type_palette, name = NULL)
        + labs(x = "Coefficient (log-odds of treated per SD)", y = NULL, title = title)
        + theme_manuscript(base_size = base_size)
        + theme(
            legend.position = "bottom", legend.box = "vertical",
            plot.title.position = "plot", plot.subtitle = element_text(size = base_size * 0.8)
        )
    )
}

plot_importance_heatmap <- function(importances_df, features, x_col, x_lab, base_size = 16, title = NULL) {
    #' Coefficients of a list of features (rows, in the given order) in many
    #' models (columns, the factor x_col), relative to the largest
    #' |coefficient| of each model: weakly penalized models have much larger
    #' coefficients and would hide the others. White: not selected.
    plot_df <- importances_df %>%
        group_by(.data[[x_col]]) %>%
        mutate(coefficient = coefficient / max(importance)) %>%
        ungroup() %>%
        filter(Metadata_feature %in% features) %>%
        mutate(
            feature_label = factor(pretty_feature(Metadata_feature), levels = rev(pretty_feature(features))),
            coefficient = if_else(is.nan(coefficient) | coefficient == 0, NA_real_, coefficient)
        )
    (
        ggplot(plot_df, aes(x = .data[[x_col]], y = feature_label, fill = coefficient))
        + geom_tile(colour = "grey92", linewidth = 0.3)
        + scale_fill_gradient2(
            low = direction_palette[["down"]], mid = "grey97", high = direction_palette[["up"]],
            limits = c(-1, 1), na.value = "white", name = "Coefficient\n/ largest of\nthe model\n",
            guide = guide_colourbar(barheight = unit(2.2, "in"))
        )
        + labs(x = x_lab, y = NULL, title = title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(
            panel.grid = element_blank(), axis.text.y = element_text(size = base_size * 0.75),
            plot.title.position = "plot", plot.subtitle = element_text(size = base_size * 0.8),
            strip.text = element_text(face = "bold")
        )
    )
}
