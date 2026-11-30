# Assembled figure 4.5: 3D profiling sanity checks and MEKi linear models.
# Panels (row 1: A-H; row 2: I-K; below: L above M):
#   A-C. Cell, organoid, and cells-per-organoid counts per well
#   D.   Organoid z-depth (z slices spanned) per tumor type, every organoid
#   E-H. Organoid and single-cell volume and surface area
#        A-C and E-H compare DMSO, pooled MEKi (all four MEK inhibitors, both
#        doses), and staurosporine wells within each tumor type
#        (violin + boxplot + jittered wells), with statistical tests
#   I-J. Single-cell linear models (4.linear_modeling step 3): per patient
#        and feature, treatment + count covariates + cell position and
#        z-depth, fit on every single cell of DMSO and one
#        treatment group; for the pooled "All MEKi" group, each MEKi drug x
#        dose, and staurosporine 10 uM as the positive control
#   K.   Single-cell features where DMSO, MEKi, and staurosporine diverge most
#        (calculate_feature_divergence.py): each group's KS distance from DMSO
#        and its single-cell model treatment coefficient, per patient
#        (violins over patients, per feature and group)
#   L.   Per-cell distributions of the starred features of K, by tumor type and
#        treatment (each MEK drug x dose; violin + boxplot + jittered cells);
#        the example cells of M are highlighted at their own jittered point
#   M.   Example cells (DMSO, MEKi, staurosporine) of every tumor type on the
#        features of L, below L with the same feature rows and tumor type
#        columns (crops from select_example_cells.py)
# All panels are rebuilt from the source parquets with ggplot2 and composed
# with patchwork, reusing the shared manuscript theme and palettes.
#
# Statistics (all two-sided, Benjamini-Hochberg adjusted within a panel):
#   - A-H: one value per well (counts per well FOV, or the well median of a
#     per-object shape measurement), so millions of objects do not make every
#     test significant. Wilcoxon rank-sum of MEKi and of staurosporine vs DMSO
#     per tumor type (brackets; not D), Kruskal-Wallis across tumor types on DMSO wells (see the markdown legends; all wells for D),
#     and pairwise Wilcoxon between tumor types on DMSO wells (saved only; all wells for D).
#   - I-K: from the step-3 models (OLS t-test of the treatment term on the
#     single cells; BH per group over patients and features).
#   - L: one value per well (the well median of the feature over all of its
#     cells). Wilcoxon rank-sum of each group vs DMSO and of each MEK drug x
#     dose vs staurosporine, per tumor type and feature (stars).
# Every test is saved to results/figure_4_statistics.parquet.

packages <- c("ggplot2", "patchwork", "dplyr", "tidyr", "arrow", "RColorBrewer", "ggrastr", "magick")
for (pkg in packages) {
    suppressPackageStartupMessages(
        suppressWarnings(
            library(pkg, character.only = TRUE)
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
source(file.path(root_dir, "utils", "r_plot_themes.r"))
source(file.path(root_dir, "utils", "r_plot_funcs.r"))

# --- paths (all relative to the git root) --------------------------------
organoid_cell_counts_path <- file.path(root_dir, "1.EDA", "results", "cell_counts", "organoid_cell_counts.parquet")
profiles_3d_dir <- file.path(root_dir, "data", "profiles_3D")
lm_results_dir <- file.path(root_dir, "4.linear_modeling", "results", "linear_modeling")
# step-3 single-cell models, fit per patient on every single cell: the MEKi
# groups vs DMSO, and every treatment vs DMSO (staurosporine positive control)
sc_mek_model_path <- file.path(lm_results_dir, "sc_norm_technical_model_mek_groups.parquet")
sc_treatment_model_path <- file.path(lm_results_dir, "sc_norm_technical_model.parquet")
# per-patient and summarized MEKi / staurosporine vs DMSO divergence of the
# single-cell features (K-M), from calculate_feature_divergence.py
patient_divergence_path <- file.path(root_dir, "figures", "assembled_figure_4.5", "results", "feature_divergence_per_patient.parquet")
divergence_path <- file.path(root_dir, "figures", "assembled_figure_4.5", "results", "feature_divergence.parquet")
# single-cell profile (input of the single-cell models), for the per-cell values in L
sc_profile_path <- file.path(
    root_dir, "data", "profiles_3D", "all_patients", "0.normalized_profiles", "sc_norm_norm_profile.parquet"
)

# example cell crops and their selection, from select_example_cells.py
example_cells_dir <- file.path(root_dir, "figures", "assembled_figure_4.5", "data", "example_cells")
example_cells_path <- file.path(root_dir, "figures", "assembled_figure_4.5", "results", "example_cells.parquet")

output_dir <- file.path(root_dir, "figures", "assembled_figure_4.5", "figures")
stats_dir <- file.path(root_dir, "figures", "assembled_figure_4.5", "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(stats_dir, recursive = TRUE, showWarnings = FALSE)
assembled_figure_path <- file.path(output_dir, "assembled_figure.png")
stats_path <- file.path(stats_dir, "figure_4_statistics.parquet")

# NF0037_T1_CQ1 is a re-imaged QC replicate, excluded from every panel below.
excluded_patient <- "NF0037_T1_CQ1"
# text sizes in points, for a 34 inch wide page; theme text derives from
# base_size, in-plot labels from these
base_size <- 28
LABEL_SIZE <- 20
FDR_MAX <- 0.05
JITTER_SEED <- 0
DODGE_WIDTH <- 0.8
mek_drug_order <- c("Binimetinib", "Mirdametinib", "Trametinib", "Selumetinib")
# A-C and E-H treatment groups: every MEK inhibitor well (any drug or dose) is pooled
# into "MEKi"; each non-DMSO group is tested against DMSO
treatment_levels <- c("DMSO", "MEKi", "Staurosporine")
a_g_treatments <- c("DMSO", "Staurosporine", mek_drug_order)
treatment_palette <- c(
    DMSO = custom_treatment_palette[["DMSO"]],
    MEKi = custom_treatment_palette[["Trametinib"]],
    Staurosporine = custom_treatment_palette[["Staurosporine"]]
)
treatment_group <- function(treatment) {
    factor(if_else(treatment %in% mek_drug_order, "MEKi", treatment), levels = treatment_levels)
}
# x offset of each treatment group within a dodged tumor-type slot
group_offsets <- setNames(
    (seq_along(treatment_levels) - (length(treatment_levels) + 1) / 2) * DODGE_WIDTH / length(treatment_levels),
    treatment_levels
)
tumor_type_levels <- names(tumor_type_palette)

# ======================================================================
# Shared statistics and plotting helpers
# ======================================================================
p_stars <- function(p) {
    dplyr::case_when(
        is.na(p) ~ "n/a",
        p < 0.001 ~ "***",
        p < 0.01 ~ "**",
        p < 0.05 ~ "*",
        TRUE ~ "ns"
    )
}

wilcox_p <- function(a, b) {
    # two-sided Wilcoxon rank-sum p-value, NA when a group is empty
    if (length(a) == 0 || length(b) == 0) {
        return(NA_real_)
    }
    suppressWarnings(wilcox.test(a, b, exact = FALSE)$p.value)
}

all_stats <- list()

test_wells <- function(well_df, y_col, panel) {
    # Each non-DMSO group vs DMSO per tumor type, plus tumor-type tests on DMSO
    # wells. Saves every test to all_stats and returns the brackets.
    comparison_groups <- setdiff(treatment_levels, "DMSO")
    treatment_tests <- bind_rows(lapply(seq_along(comparison_groups), function(level) {
        group <- comparison_groups[[level]]
        well_df %>%
            group_by(Metadata_Biology_TumorType) %>%
            summarise(
                n_a = sum(treatment == "DMSO"),
                n_b = sum(treatment == group),
                p_value = wilcox_p(
                    .data[[y_col]][treatment == "DMSO"],
                    .data[[y_col]][treatment == group]
                ),
                y_max = max(.data[[y_col]], na.rm = TRUE),
                .groups = "drop"
            ) %>%
            mutate(group_a = "DMSO", group_b = group, bracket_level = level)
    })) %>%
        mutate(
            test = paste0("Wilcoxon rank-sum: DMSO vs ", group_b),
            # BH across every treatment comparison of the panel
            p_adj_bh = p.adjust(p_value, method = "BH"),
            label = p_stars(p_adj_bh)
        )

    dmso <- well_df %>% filter(treatment == "DMSO")
    kw_p <- kruskal.test(dmso[[y_col]], droplevels(dmso$Metadata_Biology_TumorType))$p.value
    tumor_pairs <- combn(levels(droplevels(dmso$Metadata_Biology_TumorType)), 2, simplify = FALSE)
    tumor_tests <- bind_rows(lapply(tumor_pairs, function(pair) {
        a <- dmso[[y_col]][dmso$Metadata_Biology_TumorType == pair[1]]
        b <- dmso[[y_col]][dmso$Metadata_Biology_TumorType == pair[2]]
        tibble(group_a = pair[1], group_b = pair[2], n_a = length(a), n_b = length(b), p_value = wilcox_p(a, b))
    })) %>%
        mutate(
            test = "Wilcoxon rank-sum between tumor types (DMSO wells)",
            p_adj_bh = p.adjust(p_value, method = "BH")
        )
    kw_row <- tibble(
        test = "Kruskal-Wallis across tumor types (DMSO wells)",
        group_a = "all tumor types", group_b = NA_character_,
        n_a = nrow(dmso), n_b = NA_integer_, p_value = kw_p, p_adj_bh = kw_p
    )
    all_stats[[panel]] <<- bind_rows(
        treatment_tests %>%
            mutate(Metadata_Biology_TumorType = as.character(Metadata_Biology_TumorType)) %>%
            select(test, Metadata_Biology_TumorType, group_a, group_b, n_a, n_b, p_value, p_adj_bh),
        tumor_tests,
        kw_row
    ) %>%
        mutate(panel = panel, unit = "well", value = y_col)

    list(
        brackets = treatment_tests %>%
            mutate(x = as.numeric(factor(Metadata_Biology_TumorType, levels = tumor_type_levels)))
    )
}

treatment_violin <- function(
    violin_df, well_df, y_col, title, tests, log_y = FALSE
) {
    # x = tumor type, DMSO, MEKi and staurosporine side by side. Violins and
    # boxes show violin_df (every object, or every well for counts); jittered
    # points are the wells that the tests use. Each bracket runs from DMSO to
    # the group it is tested against, stacked one level per comparison.
    brackets <- tests$brackets %>%
        filter(!is.na(p_value)) %>%
        mutate(
            x_start = x + group_offsets[group_a],
            x_end = x + group_offsets[group_b],
            x_mid = (x_start + x_end) / 2
        )
    y_range <- range(well_df[[y_col]], violin_df[[y_col]], na.rm = TRUE)
    top <- y_range[2]
    if (log_y) {
        brackets <- brackets %>% mutate(y = top * 5^bracket_level, y_text = y * 1.9)
    } else {
        step <- diff(y_range) * 0.11
        brackets <- brackets %>% mutate(y = top + step * (1.6 * bracket_level - 0.6), y_text = y + 0.55 * step)
    }
    p <- (
        ggplot(
            violin_df,
            aes(x = Metadata_Biology_TumorType, y = .data[[y_col]], fill = treatment)
        )
        + geom_violin(
            position = position_dodge(width = DODGE_WIDTH), alpha = 0.5, trim = TRUE,
            scale = "width", linewidth = 0.3
        )
        + geom_boxplot(
            position = position_dodge(width = DODGE_WIDTH), width = 0.15,
            outlier.shape = NA, alpha = 0.9, linewidth = 0.3
        )
        + rasterise(
            geom_point(
                data = well_df,
                aes(x = Metadata_Biology_TumorType, y = .data[[y_col]], group = treatment),
                position = position_jitterdodge(
                    jitter.width = 0.15, dodge.width = DODGE_WIDTH, seed = JITTER_SEED
                ),
                size = 1.2, alpha = 0.6, colour = "black", inherit.aes = FALSE
            ),
            dpi = 300
        )
        + geom_segment(
            data = brackets,
            aes(x = x_start, xend = x_end, y = y, yend = y),
            inherit.aes = FALSE, linewidth = 0.3
        )
        + geom_text(
            data = brackets,
            aes(x = x_mid, y = y_text, label = label),
            inherit.aes = FALSE, size = LABEL_SIZE / .pt
        )
        + scale_x_discrete(drop = FALSE)
        + scale_fill_manual(values = treatment_palette, name = NULL)
        # the title says what the y axis measures, which saves its width
        + labs(title = title, x = "Tumor type", y = NULL)
        + theme_manuscript(base_size = base_size, x_text = "angled")
    )
    if (log_y) p <- p + scale_y_log10(labels = scales::label_log())
    p
}

tumor_type_factor <- function(patient) {
    factor(unname(tumor_type_lookup[patient]), levels = tumor_type_levels)
}

# ======================================================================
# Section 1 (A-C): cell, organoid, and cells-per-organoid counts per well
# ======================================================================
patients_3d <- setdiff(
    list.dirs(profiles_3d_dir, recursive = FALSE, full.names = FALSE),
    c("all_patients", excluded_patient)
)

# Objects per well FOV from the normalized (post-QC) profiles, the profiles
# 1.EDA/7.generate_cell_counts counts. A well's FOV count is every FOV with
# a single-cell or organoid object in that well.
count_metadata_cols <- c("Metadata_Experiment_Treatment", "Metadata_Experiment_Well", "Metadata_Experiment_WellFOV")
read_count_metadata <- function(patient, profile) {
    f <- file.path(profiles_3d_dir, patient, "5.normalized_profiles", paste0(profile, "_norm.parquet"))
    if (!file.exists(f)) {
        return(NULL)
    }
    arrow::read_parquet(f, col_select = all_of(count_metadata_cols)) %>%
        filter(Metadata_Experiment_Treatment %in% a_g_treatments) %>%
        mutate(Metadata_Biology_PatientTumor = patient, profile = profile)
}
count_objects_df <- bind_rows(lapply(patients_3d, function(patient) {
    bind_rows(read_count_metadata(patient, "sc"), read_count_metadata(patient, "organoid"))
}))
well_cols <- c("Metadata_Biology_PatientTumor", "Metadata_Experiment_Treatment", "Metadata_Experiment_Well")
well_fov_df <- count_objects_df %>%
    group_by(across(all_of(well_cols))) %>%
    summarise(n_fovs = n_distinct(Metadata_Experiment_WellFOV), .groups = "drop")
well_counts_df <- count_objects_df %>%
    count(across(all_of(c(well_cols, "profile"))), name = "n_objects") %>%
    # a well with organoids but no single cells (or vice versa) counts as zero
    complete(nesting(!!!syms(well_cols)), profile, fill = list(n_objects = 0L)) %>%
    left_join(well_fov_df, by = well_cols) %>%
    mutate(objects_per_fov = n_objects / n_fovs) %>%
    select(-n_objects, -n_fovs) %>%
    pivot_wider(names_from = profile, values_from = objects_per_fov, names_prefix = "per_fov_") %>%
    mutate(
        treatment = treatment_group(Metadata_Experiment_Treatment),
        Metadata_Biology_TumorType = tumor_type_factor(Metadata_Biology_PatientTumor)
    )

organoid_cell_counts_df <- arrow::read_parquet(organoid_cell_counts_path) %>%
    filter(
        Metadata_Biology_PatientTumor != excluded_patient,
        Metadata_Experiment_Treatment %in% a_g_treatments,
        # wells with no organoids have no cells-per-organoid value
        is.finite(mean_cells_per_organoid)
    ) %>%
    mutate(
        treatment = treatment_group(Metadata_Experiment_Treatment),
        Metadata_Biology_TumorType = tumor_type_factor(Metadata_Biology_PatientTumor)
    )

count_panel <- function(df, y_col, title, panel) {
    tests <- test_wells(df, y_col, panel)
    treatment_violin(df, df, y_col, title, tests)
}

panel_sc_counts <- count_panel(
    well_counts_df, "per_fov_sc", "Cells per\nwell FOV", "A"
)
panel_organoid_counts <- count_panel(
    well_counts_df, "per_fov_organoid", "Organoids\nper well FOV", "B"
)
panel_cells_per_organoid <- count_panel(
    organoid_cell_counts_df, "mean_cells_per_organoid", "Mean cells\nper organoid", "C"
)

# ======================================================================
# Section 1b (D): organoid z-depth by tumor type
# ======================================================================
# z-depth of an organoid: the z extent of its bounding box (max z - min z),
# in um, as cell_z_depth in 4.linear_modeling step 3. Violins and boxes show
# every QC'd organoid of every treatment; points and the tests use one value
# per well (the well median), so the number of organoids does not drive the
# p-values.
z_depth_cols <- c(
    "Metadata_Experiment_Well", "Metadata_Location_Organoid_MinZ",
    "Metadata_Location_Organoid_MaxZ", "Metadata_Microscopy_ZResolutionUm"
)
organoid_z_depth_df <- bind_rows(lapply(patients_3d, function(patient) {
    f <- file.path(profiles_3d_dir, patient, "4.qc_profiles", "organoid_flagged_outliers.parquet")
    if (!file.exists(f)) {
        return(NULL)
    }
    arrow::read_parquet(f, col_select = all_of(z_depth_cols)) %>%
        mutate(Metadata_Biology_PatientTumor = patient)
})) %>%
    mutate(
        z_depth_um = (Metadata_Location_Organoid_MaxZ - Metadata_Location_Organoid_MinZ) *
            Metadata_Microscopy_ZResolutionUm,
        Metadata_Biology_TumorType = tumor_type_factor(Metadata_Biology_PatientTumor)
    ) %>%
    filter(is.finite(z_depth_um))
stopifnot(!anyNA(organoid_z_depth_df$Metadata_Biology_TumorType))
z_depth_well_df <- organoid_z_depth_df %>%
    group_by(Metadata_Biology_PatientTumor, Metadata_Biology_TumorType, Metadata_Experiment_Well) %>%
    summarise(z_depth_um = median(z_depth_um), .groups = "drop")
# mean z-depth of every organoid per tumor type (the violin's data), drawn as a
# dotted line across each violin
z_depth_mean_df <- organoid_z_depth_df %>%
    group_by(Metadata_Biology_TumorType) %>%
    summarise(z_depth_um = mean(z_depth_um), .groups = "drop")

# Kruskal-Wallis across tumor types and pairwise Wilcoxon between tumor types
# (saved only), on the well medians
z_depth_kw_p <- kruskal.test(
    z_depth_well_df$z_depth_um, droplevels(z_depth_well_df$Metadata_Biology_TumorType)
)$p.value
z_depth_pairs <- combn(levels(droplevels(z_depth_well_df$Metadata_Biology_TumorType)), 2, simplify = FALSE)
all_stats[["D"]] <- bind_rows(
    bind_rows(lapply(z_depth_pairs, function(pair) {
        a <- z_depth_well_df$z_depth_um[z_depth_well_df$Metadata_Biology_TumorType == pair[1]]
        b <- z_depth_well_df$z_depth_um[z_depth_well_df$Metadata_Biology_TumorType == pair[2]]
        tibble(group_a = pair[1], group_b = pair[2], n_a = length(a), n_b = length(b), p_value = wilcox_p(a, b))
    })) %>%
        mutate(
            test = "Wilcoxon rank-sum between tumor types (all wells)",
            p_adj_bh = p.adjust(p_value, method = "BH")
        ),
    tibble(
        test = "Kruskal-Wallis across tumor types (all wells)",
        group_a = "all tumor types", group_b = NA_character_,
        n_a = nrow(z_depth_well_df), n_b = NA_integer_, p_value = z_depth_kw_p, p_adj_bh = z_depth_kw_p
    )
) %>%
    mutate(panel = "D", unit = "well", value = "z_depth_um")

panel_organoid_z_depth <- (
    ggplot(
        organoid_z_depth_df,
        aes(x = Metadata_Biology_TumorType, y = z_depth_um, fill = Metadata_Biology_TumorType)
    )
    + geom_violin(alpha = 0.5, trim = TRUE, scale = "width", linewidth = 0.3)
    + geom_boxplot(width = 0.15, outlier.shape = NA, alpha = 0.9, linewidth = 0.3)
    + geom_errorbar(
        data = z_depth_mean_df,
        aes(x = Metadata_Biology_TumorType, ymin = z_depth_um, ymax = z_depth_um),
        width = 0.9, linetype = "dotted", linewidth = 0.6, colour = "black", inherit.aes = FALSE
    )
    + rasterise(
        geom_point(
            data = z_depth_well_df,
            position = position_jitter(width = 0.15, height = 0, seed = JITTER_SEED),
            size = 1.2, alpha = 0.6, colour = "black"
        ),
        dpi = 300
    )
    + scale_x_discrete(drop = FALSE)
    + scale_fill_manual(values = tumor_type_palette, guide = "none")
    + labs(
        title = "Organoid\nz-depth (\u00b5m)",
        x = "Tumor type", y = NULL
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
)

# ======================================================================
# Section 2 (E-H): volume and surface area
# (3D organoid and single-cell QC profiles)
# ======================================================================
# Read one 3D shape measurement (volume + surface area) across every patient
# for DMSO, MEKi, and staurosporine wells, tagging each row with its tumor type from
# the patient directory via tumor_type_lookup (rather than the per-row
# tumor-type column, a few of whose QC rows carry a missing value).
load_3d_shape <- function(qc_file, volume_col, surface_area_col) {
    bind_rows(lapply(patients_3d, function(patient) {
        f <- file.path(profiles_3d_dir, patient, "4.qc_profiles", qc_file)
        if (!file.exists(f)) {
            return(NULL)
        }
        arrow::read_parquet(
            f,
            col_select = all_of(c("Metadata_Experiment_Treatment", "Metadata_Experiment_Well", volume_col, surface_area_col))
        ) %>%
            filter(Metadata_Experiment_Treatment %in% a_g_treatments) %>%
            mutate(Metadata_Biology_PatientTumor = patient)
    })) %>%
        mutate(
            treatment = treatment_group(Metadata_Experiment_Treatment),
            Metadata_Biology_TumorType = tumor_type_factor(Metadata_Biology_PatientTumor)
        )
}

well_medians <- function(df, y_col) {
    df %>%
        group_by(Metadata_Biology_PatientTumor, Metadata_Biology_TumorType, treatment, Metadata_Experiment_Well) %>%
        summarise("{y_col}" := median(.data[[y_col]], na.rm = TRUE), .groups = "drop")
}

shape_panel <- function(df, y_col, title, panel) {
    # objects with a missing or zero measurement cannot sit on the log axis
    df <- df %>% filter(is.finite(.data[[y_col]]), .data[[y_col]] > 0)
    wells <- well_medians(df, y_col)
    tests <- test_wells(wells, y_col, panel)
    treatment_violin(df, wells, y_col, title, tests, log_y = TRUE)
}

organoid_shape_df <- load_3d_shape(
    "organoid_flagged_outliers.parquet",
    "Organoid_NoChannel_VolumeSizeShape_Volume",
    "Organoid_NoChannel_VolumeSizeShape_SurfaceArea"
)
sc_shape_df <- load_3d_shape(
    "sc_flagged_outliers.parquet",
    "Cell_NoChannel_VolumeSizeShape_Volume",
    "Cell_NoChannel_VolumeSizeShape_SurfaceArea"
)

panel_organoid_volume <- shape_panel(
    organoid_shape_df, "Organoid_NoChannel_VolumeSizeShape_Volume",
    "Organoid volume\n(voxels, log\u2081\u2080)", "E"
)
panel_organoid_surface_area <- shape_panel(
    organoid_shape_df, "Organoid_NoChannel_VolumeSizeShape_SurfaceArea",
    "Organoid surface\narea (log\u2081\u2080)", "F"
)
panel_sc_volume <- shape_panel(
    sc_shape_df, "Cell_NoChannel_VolumeSizeShape_Volume",
    "Cell volume\n(voxels, log\u2081\u2080)", "G"
)
panel_sc_surface_area <- shape_panel(
    sc_shape_df, "Cell_NoChannel_VolumeSizeShape_SurfaceArea",
    "Cell surface\narea (log\u2081\u2080)", "H"
)

# ======================================================================
# Section 3 (I-K): single-cell linear models for the MEKi groups
# ======================================================================
# 4.linear_modeling/3.linear_modeling_technical_vars fits, per patient and
# feature, y ~ treatment + cell count + organoid count + cells per organoid +
# cell x / y / z position + cell z-depth on every single cell of the patient,
# for each MEKi group vs DMSO (pooled "All MEKi", and each MEK drug x
# dose), with BH FDR per term x group over patients and features. The
# staurosporine 10 uM vs DMSO positive control comes from the per-treatment
# step-3 output, with FDR rerun on its fits only (the same family definition,
# as in 4.linear_modeling/12.plot_mek_group_linear_models). Treatment term only.
TREATMENT_TERM <- "Metadata_Experiment_Treatment"
POOLED_MEK_GROUP <- "All MEKi"
STAUROSPORINE_TREATMENT <- "Staurosporine_10uM"
STAUROSPORINE_GROUP <- "Staurosporine 10 uM"
# J: a feature counts for a group when it is significant in at least this
# many patients
MIN_RECURRENT_PATIENTS <- 3
mek_group_levels <- c(
    POOLED_MEK_GROUP,
    unlist(lapply(mek_drug_order, function(drug) paste0(drug, " ", c("1 uM", "10 uM")))),
    STAUROSPORINE_GROUP
)
# fill colour per group: pooled MEKi black, each drug its treatment colour,
# staurosporine its treatment colour
group_palette <- c(
    setNames("black", POOLED_MEK_GROUP),
    setNames(
        rep(custom_treatment_palette[mek_drug_order], each = 2),
        unlist(lapply(mek_drug_order, function(drug) paste0(drug, " ", c("1 uM", "10 uM"))))
    ),
    setNames(custom_treatment_palette[["Staurosporine"]], STAUROSPORINE_GROUP),
    DMSO = custom_treatment_palette[["DMSO"]]
)

lm_cols <- c("term", "Metadata_Biology_PatientTumor", "feature", "Feature_type", "coefficient", "pvalue")
mek_lm_df <- arrow::read_parquet(
    sc_mek_model_path, col_select = all_of(c(lm_cols, "mek_group", "pvalue_fdr"))
) %>%
    filter(term == TREATMENT_TERM)
staurosporine_lm_df <- arrow::read_parquet(
    sc_treatment_model_path, col_select = all_of(c(lm_cols, "Metadata_Experiment_Treatment"))
) %>%
    filter(term == TREATMENT_TERM, Metadata_Experiment_Treatment == STAUROSPORINE_TREATMENT) %>%
    # p.adjust leaves out the NaN p-values of degenerate fits, as step 3 does
    mutate(pvalue_fdr = p.adjust(pvalue, method = "BH"), mek_group = STAUROSPORINE_GROUP) %>%
    select(-Metadata_Experiment_Treatment)
stopifnot(nrow(mek_lm_df) > 0, nrow(staurosporine_lm_df) > 0)
sc_lm_df <- bind_rows(mek_lm_df, staurosporine_lm_df) %>%
    filter(Metadata_Biology_PatientTumor != excluded_patient) %>%
    mutate(
        mek_group = factor(mek_group, levels = mek_group_levels),
        feature_category = coalesce(Feature_type, "Other"),
        significant = !is.na(pvalue_fdr) & pvalue_fdr < FDR_MAX
    )
stopifnot(!anyNA(sc_lm_df$mek_group))

# --- I: features unique to each group ------------------------------------
# a feature belongs to a group when it is significant (FDR < FDR_MAX) in at
# least MIN_RECURRENT_PATIENTS patients (the same rule as K); a feature is
# unique to a group when it belongs to that group and to no other group
# (pooled "All MEKi", each MEK drug x dose, and staurosporine). All MEKi first
group_features_df <- sc_lm_df %>%
    filter(significant) %>%
    count(mek_group, feature, name = "n_patients") %>%
    filter(n_patients >= MIN_RECURRENT_PATIENTS) %>%
    distinct(mek_group, feature)
# last bar: features in All MEKi and staurosporine and no other group
SHARED_GROUP <- "All MEKi + Staurosporine"
unique_bar_levels <- c(mek_group_levels, SHARED_GROUP)
shared_pair_features <- group_features_df %>%
    group_by(feature) %>%
    filter(n() == 2, all(c(POOLED_MEK_GROUP, STAUROSPORINE_GROUP) %in% mek_group)) %>%
    ungroup() %>%
    distinct(feature)
unique_feature_df <- group_features_df %>%
    add_count(feature, name = "n_groups") %>%
    filter(n_groups == 1) %>%
    count(mek_group, name = "n_unique", .drop = FALSE) %>%
    # every group gets a bar slot, also one with no unique features
    complete(
        mek_group = factor(mek_group_levels, levels = mek_group_levels),
        fill = list(n_unique = 0L)
    ) %>%
    mutate(mek_group = as.character(mek_group)) %>%
    bind_rows(tibble(mek_group = SHARED_GROUP, n_unique = nrow(shared_pair_features))) %>%
    mutate(mek_group = factor(mek_group, levels = unique_bar_levels))
stopifnot(!anyNA(unique_feature_df$mek_group), nrow(unique_feature_df) == length(unique_bar_levels))

panel_unique_features <- (
    ggplot(unique_feature_df, aes(x = mek_group, y = n_unique, fill = mek_group))
    + geom_col(width = 0.75, show.legend = FALSE)
    + geom_text(aes(label = n_unique), vjust = -0.4, size = LABEL_SIZE / .pt)
    + scale_fill_manual(values = c(group_palette, setNames("grey40", SHARED_GROUP)))
    + scale_y_continuous(expand = expansion(mult = c(0, 0.12)))
    + labs(
        title = "Unique features",
        x = NULL, y = "Unique features"
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
    + theme(axis.text.x = element_text(size = base_size - 6))
)

# --- J: composite per feature category -----------------------------------
# per-patient fits: share of the category's patient x feature fits that are
# significant, signed by direction (higher minus lower than DMSO); degenerate
# fits (no p-value) are left out
composite_df <- sc_lm_df %>%
    filter(!is.na(pvalue)) %>%
    group_by(feature_category, mek_group) %>%
    summarise(
        pct_up = 100 * sum(significant & coefficient > 0) / n(),
        pct_down = 100 * sum(significant & coefficient < 0) / n(),
        .groups = "drop"
    ) %>%
    mutate(
        pct_significant = pct_up + pct_down,
        net_pct = pct_up - pct_down,
        label = sprintf("%.0f", pct_significant)
    )
# keep the colour scale symmetric and non-degenerate when nothing is significant
composite_limit <- max(abs(composite_df$net_pct), 1)
panel_composite <- (
    ggplot(composite_df, aes(x = mek_group, y = feature_category, fill = net_pct))
    + geom_tile(color = "white", linewidth = 0.5)
    + geom_text(aes(label = label), size = (LABEL_SIZE - 1) / .pt)
    + scale_fill_gradient2(
        low = coefficient_diverging_colours[1], mid = coefficient_diverging_colours[2],
        high = coefficient_diverging_colours[3], limits = c(-composite_limit, composite_limit),
        name = "% higher -\n% lower than DMSO"
    )
    + labs(
        title = "Feature categories",
        x = NULL, y = NULL
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
    + theme(
        panel.grid = element_blank(), legend.position = "bottom",
        legend.title = element_text(size = base_size - 4), legend.title.position = "top",
        legend.key.width = grid::unit(0.8, "in"), axis.text.x = element_text(size = base_size - 6),
        axis.text.y = element_text(size = base_size - 5)
    )
)

# --- K: distance from DMSO and model coefficient of the diverging features --
# features from calculate_feature_divergence.py, ranked by the median (across
# patients) of the smallest of the three pairwise Kolmogorov-Smirnov distances
# between the DMSO, MEKi, and staurosporine cells, which is high only when all
# three groups are apart; one feature per family; the features of L and M
# (FOCUS_FEATURES of calculate_feature_divergence) first. Left: each group's signed KS
# distance from DMSO, per patient. Right: the single-cell model treatment
# coefficient (All MEKi or staurosporine 10 uM vs DMSO), per patient. The first
# EXAMPLE_TOP_N features are shown in L and M (in bold)
divergence_df <- arrow::read_parquet(divergence_path)
patient_divergence_df <- arrow::read_parquet(patient_divergence_path) %>%
    filter(patient != excluded_patient)
wrap_feature <- function(feature, width = 30) {
    # words longer than a line are split before capitals and after hyphens
    split_word <- function(word) {
        if (nchar(word) < width) {
            return(word)
        }
        parts <- strsplit(gsub("([a-z0-9])([A-Z])", "\\1 \\2", gsub("-", "- ", word)), " ")[[1]]
        Reduce(function(lines, part) {
            joined <- paste0(lines[length(lines)], part)
            if (length(lines) > 0 && nchar(joined) < width) {
                c(lines[-length(lines)], joined)
            } else {
                c(lines, part)
            }
        }, parts, character(0))
    }
    vapply(gsub("_", " ", feature), function(s) {
        words <- unlist(lapply(strsplit(s, " ")[[1]], split_word))
        paste(strwrap(paste(words, collapse = " "), width = width), collapse = "\n")
    }, "")
}
divergence_top_df <- divergence_df %>%
    filter(shown_in_k) %>%
    arrange(k_order)
example_feature_order <- divergence_df %>%
    filter(shown_in_l_m) %>%
    arrange(k_order) %>%
    pull(feature)
stopifnot(nrow(divergence_top_df) > 0, length(example_feature_order) > 0)
# y labels, top-ranked feature at the top; the L / M features are in bold
divergence_labels <- setNames(
    wrap_feature(divergence_top_df$feature, width = 43),
    divergence_top_df$feature
)
# font face of each y label, in the axis order (bottom to top)
k_label_face <- rev(if_else(divergence_top_df$shown_in_l_m, "bold", "plain"))
k_group_levels <- c("MEKi", "Staurosporine")
k_palette <- treatment_palette[k_group_levels]
k_dodge <- position_dodge(width = 0.6)
k_distance_df <- patient_divergence_df %>%
    filter(feature %in% divergence_top_df$feature) %>%
    select(patient, feature, MEKi = ks_meki, Staurosporine = ks_staurosporine) %>%
    pivot_longer(all_of(k_group_levels), names_to = "group", values_to = "value") %>%
    filter(!is.na(value))
k_coefficient_df <- sc_lm_df %>%
    filter(
        feature %in% divergence_top_df$feature,
        mek_group %in% c(POOLED_MEK_GROUP, STAUROSPORINE_GROUP),
        !is.na(coefficient)
    ) %>%
    transmute(
        patient = Metadata_Biology_PatientTumor, feature, value = coefficient,
        group = if_else(mek_group == POOLED_MEK_GROUP, "MEKi", "Staurosporine"),
        patient_fit = factor(if_else(significant, paste0("FDR < ", FDR_MAX), "n.s."), levels = c(paste0("FDR < ", FDR_MAX), "n.s."))
    )
k_factors <- function(df) {
    mutate(
        df,
        group = factor(group, levels = k_group_levels),
        feature_label = factor(divergence_labels[feature], levels = rev(divergence_labels))
    )
}
k_distance_df <- k_factors(k_distance_df)
k_coefficient_df <- k_factors(k_coefficient_df)
k_median <- function(df) {
    df %>%
        group_by(feature_label, group) %>%
        summarise(value = median(value), .groups = "drop")
}
# coefficient axis: the 98th percentile of |coefficient|, so a few extreme
# patient fits do not squeeze the rest (they are drawn at the edge)
k_coefficient_limit <- max(quantile(abs(k_coefficient_df$value), 0.98), 0.1)
k_coefficient_df <- mutate(k_coefficient_df, value = pmax(pmin(value, k_coefficient_limit), -k_coefficient_limit))
k_layers <- function(points_df, point_aes) {
    list(
        geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.3),
        # one violin per feature x group over the patients (needs >= 2 patients)
        geom_violin(
            data = points_df, aes(fill = group, group = interaction(feature_label, group)),
            orientation = "y", position = k_dodge, width = 0.55, scale = "width",
            alpha = 0.3, linewidth = 0.25, trim = TRUE
        ),
        geom_point(data = points_df, mapping = point_aes, size = 2.4, alpha = 0.6, position = k_dodge),
        geom_point(
            data = k_median(points_df), aes(fill = group),
            shape = 23, size = 5.5, colour = "black", position = k_dodge
        ),
        scale_colour_manual(values = k_palette, name = NULL, drop = FALSE),
        scale_fill_manual(values = k_palette, name = NULL, drop = FALSE),
        theme_manuscript(base_size = base_size),
        theme(legend.position = "bottom")
    )
}
panel_k_distance <- (
    ggplot(k_distance_df, aes(x = value, y = feature_label, colour = group, group = group))
    + k_layers(k_distance_df, aes())
    + labs(
        title = "Most divergent features",
        x = "Signed KS distance\nfrom DMSO", y = NULL, tag = "K"
    )
    + scale_y_discrete(drop = FALSE)
    + theme(
        axis.text.y = element_text(size = base_size - 7, lineheight = 0.9, face = k_label_face),
        axis.text.x = element_text(size = base_size - 6)
    )
)
panel_k_coefficient <- (
    ggplot(k_coefficient_df, aes(x = value, y = feature_label, colour = group, group = group))
    + k_layers(k_coefficient_df, aes(shape = patient_fit))
    + scale_shape_manual(values = setNames(c(16, 1), levels(k_coefficient_df$patient_fit)), name = "Patient fit")
    + scale_y_discrete(drop = FALSE)
    + labs(
        title = " ",
        x = "Treatment\ncoefficient", y = NULL
    )
    + theme(
        axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        axis.text.x = element_text(size = base_size - 6)
    )
)
panel_divergence <- (
    (panel_k_distance | panel_k_coefficient)
    + plot_layout(guides = "collect")
    & theme(
        legend.position = "bottom", legend.box = "vertical",
        legend.key.spacing.x = grid::unit(0.3, "in")
    )
)

# --- L: single-cell distributions of the diverging features, by tumor type --
# every single cell of DMSO, each MEK drug x dose, and staurosporine 10 uM
# wells, for the starred features of K, per tumor type (columns). Cells outside
# each feature's L_QUANTILE_LIMITS are not drawn so the tails do not flatten
# the violins. The tests use one value per well (the well median over all of
# its cells, before the trim), as in A-H: per tumor type and feature, Wilcoxon
# rank-sum of each group vs DMSO wells and of each MEK drug x dose vs
# staurosporine wells, BH over every L test
L_QUANTILE_LIMITS <- c(0.05, 0.95)
# half-width of the horizontal jitter of the cells, in x-axis units
L_JITTER_WIDTH <- 0.3
EXAMPLE_CELL_FILL <- "#FFD92F"
# label of the circles that mark the example cells of M in L
EXAMPLE_CELL_LABEL <- "Example cell in M"
# axis text of L and M (facet strips included), so both read at the same size
LM_TICK_SIZE <- base_size - 4
LM_AXIS_TITLE_SIZE <- base_size + 6
LM_STRIP_X_SIZE <- base_size + 6
LM_STRIP_Y_SIZE <- base_size - 5
L_X_TICK_SIZE <- base_size - 6
# DMSO, each MEK drug x dose (the labels and colours of I and J), staurosporine
l_group_levels <- c("DMSO", setdiff(mek_group_levels, POOLED_MEK_GROUP))
sc_long_df <- arrow::read_parquet(
    sc_profile_path,
    col_select = all_of(c(
        "Metadata_Biology_PatientTumor", "Metadata_Experiment_Treatment",
        "Metadata_Experiment_Dose", "Metadata_Experiment_Unit", "Metadata_Experiment_Well",
        "Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID", example_feature_order
    ))
) %>%
    filter(
        Metadata_Biology_PatientTumor != excluded_patient,
        Metadata_Experiment_Treatment %in% a_g_treatments
    ) %>%
    mutate(
        group = if_else(
            Metadata_Experiment_Treatment == "DMSO", "DMSO",
            paste(Metadata_Experiment_Treatment, sprintf("%g", Metadata_Experiment_Dose), Metadata_Experiment_Unit)
        ),
        Metadata_Biology_TumorType = tumor_type_factor(Metadata_Biology_PatientTumor)
    ) %>%
    filter(group %in% l_group_levels) %>%
    mutate(group = factor(group, levels = l_group_levels)) %>%
    pivot_longer(all_of(example_feature_order), names_to = "feature", values_to = "value") %>%
    filter(!is.na(value))
# each cell's x position, set once for every cell, so an example cell of M is
# highlighted exactly on its own jittered point
set.seed(JITTER_SEED)
sc_long_df$x_jitter <- as.integer(sc_long_df$group) +
    runif(nrow(sc_long_df), -L_JITTER_WIDTH, L_JITTER_WIDTH)
sc_values_df <- sc_long_df %>%
    group_by(feature) %>%
    filter(between(
        value, quantile(value, L_QUANTILE_LIMITS[[1]]), quantile(value, L_QUANTILE_LIMITS[[2]])
    )) %>%
    ungroup() %>%
    mutate(feature_label = factor(wrap_feature(feature, width = 22), levels = wrap_feature(example_feature_order, width = 22)))
stopifnot(
    !anyNA(sc_values_df$group), all(l_group_levels %in% sc_values_df$group),
    !anyNA(sc_values_df$Metadata_Biology_TumorType)
)

l_well_df <- sc_long_df %>%
    group_by(Metadata_Biology_PatientTumor, Metadata_Biology_TumorType, Metadata_Experiment_Well, group, feature) %>%
    summarise(value = median(value), .groups = "drop")
# DMSO: every other group is tested against it; staurosporine: each MEK drug x dose
l_tests_df <- bind_rows(lapply(c("DMSO", STAUROSPORINE_GROUP), function(reference) {
    l_well_df %>%
        group_by(feature, Metadata_Biology_TumorType) %>%
        group_modify(function(df, key) {
            others <- setdiff(l_group_levels, c("DMSO", reference))
            ref_values <- df$value[df$group == reference]
            tibble(
                group_b = others,
                n_a = length(ref_values),
                n_b = vapply(others, function(g) sum(df$group == g), integer(1)),
                p_value = vapply(others, function(g) wilcox_p(ref_values, df$value[df$group == g]), numeric(1))
            )
        }) %>%
        ungroup() %>%
        mutate(group_a = reference)
})) %>%
    mutate(p_adj_bh = p.adjust(p_value, method = "BH"), label = p_stars(p_adj_bh))
all_stats[["L"]] <- l_tests_df %>%
    transmute(
        test = paste0("Wilcoxon rank-sum: ", group_a, " vs ", group_b),
        Metadata_Biology_TumorType = as.character(Metadata_Biology_TumorType),
        group_a, group_b, n_a, n_b, p_value, p_adj_bh,
        panel = "L", unit = "well", value = feature
    )
# the example cells of M (select_example_cells.py), highlighted on their own
# jittered point in the violin of their treatment group, matched by patient,
# field of view, and object ID. A highlighted cell can sit outside the drawn
# 5th-95th percentile
example_cells_df <- arrow::read_parquet(example_cells_path)
example_groups <- c("DMSO", "MEKi", "Staurosporine")
l_example_df <- example_cells_df %>%
    filter(feature %in% example_feature_order) %>%
    transmute(
        Metadata_Biology_PatientTumor = patient, Metadata_Experiment_WellFOV = well_fov,
        Metadata_Object_ObjectID = as.numeric(object_id), feature
    ) %>%
    inner_join(
        sc_long_df %>% mutate(Metadata_Object_ObjectID = as.numeric(Metadata_Object_ObjectID)),
        by = c("Metadata_Biology_PatientTumor", "Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID", "feature")
    ) %>%
    mutate(feature_label = factor(wrap_feature(feature, width = 22), levels = levels(sc_values_df$feature_label)))
if (nrow(l_example_df) < sum(example_cells_df$feature %in% example_feature_order)) {
    warning("some example cells of M are not in the single-cell profile and are not marked in L")
}

# dots: the cells within the percentile limits, extended per feature to the
# farthest example cell, so every example cell sits among its neighbours
l_range_df <- sc_values_df %>%
    group_by(feature) %>%
    summarise(low = min(value), high = max(value), .groups = "drop") %>%
    left_join(
        l_example_df %>%
            group_by(feature) %>%
            summarise(example_low = min(value), example_high = max(value), .groups = "drop"),
        by = "feature"
    ) %>%
    mutate(
        low = pmin(low, example_low, na.rm = TRUE),
        high = pmax(high, example_high, na.rm = TRUE)
    )
l_dots_df <- sc_long_df %>%
    inner_join(l_range_df %>% select(feature, low, high), by = "feature") %>%
    filter(between(value, low, high)) %>%
    mutate(feature_label = factor(wrap_feature(feature, width = 22), levels = levels(sc_values_df$feature_label)))

# star rows above the violins of each feature row: lower vs DMSO, upper vs
# staurosporine
l_star_df <- l_tests_df %>%
    filter(!is.na(p_value)) %>%
    left_join(
        l_range_df %>% transmute(feature, top = high, span = high - low),
        by = "feature"
    ) %>%
    mutate(
        y = top + span * if_else(group_a == "DMSO", 0.1, 0.3),
        group = factor(group_b, levels = l_group_levels),
        feature_label = factor(wrap_feature(feature, width = 22), levels = levels(sc_values_df$feature_label)),
        Metadata_Biology_TumorType = factor(as.character(Metadata_Biology_TumorType), levels = tumor_type_levels)
    )

panel_feature_values <- (
    ggplot(sc_values_df, aes(x = group, y = value, fill = group))
    + geom_violin(scale = "width", alpha = 0.6, linewidth = 0.25)
    + rasterise(
        geom_point(
            data = l_dots_df, aes(x = x_jitter, y = value), inherit.aes = FALSE,
            shape = 16, size = 0.4, alpha = 0.2, colour = "black"
        ),
        dpi = 300
    )
    + geom_boxplot(width = 0.25, outlier.shape = NA, fill = NA, linewidth = 0.35)
    + geom_text(
        data = l_star_df, aes(x = group, y = y, label = label, colour = group_a),
        inherit.aes = FALSE, size = (LABEL_SIZE - 2) / .pt, show.legend = FALSE
    )
    + scale_colour_manual(values = setNames(c("black", custom_treatment_palette[["Staurosporine"]]), c("DMSO", STAUROSPORINE_GROUP)))
    + geom_point(
        data = l_example_df, aes(x = x_jitter, y = value, shape = EXAMPLE_CELL_LABEL),
        inherit.aes = FALSE, size = 5.5, stroke = 1.4, fill = EXAMPLE_CELL_FILL, colour = "black"
    )
    + guides(shape = guide_legend(override.aes = list(fill = EXAMPLE_CELL_FILL, size = 8)))
    + facet_grid(feature_label ~ Metadata_Biology_TumorType, scales = "free_y")
    + scale_y_continuous(expand = expansion(mult = c(0.05, 0.12)))
    + scale_fill_manual(values = group_palette[l_group_levels], guide = "none")
    + scale_shape_manual(values = setNames(21, EXAMPLE_CELL_LABEL), name = NULL)
    + labs(
        title = "Feature values",
        x = NULL, y = "Normalized feature value"
    )
    + theme_manuscript(base_size = base_size, x_text = "angled")
    + theme(
        axis.text.x = element_text(size = L_X_TICK_SIZE),
        axis.text.y = element_text(size = LM_TICK_SIZE),
        axis.title.y = element_text(size = LM_AXIS_TITLE_SIZE),
        legend.key.spacing.x = grid::unit(0.4, "in"),
        strip.text.y = element_text(size = LM_STRIP_Y_SIZE, angle = 0),
        strip.text.x = element_text(size = LM_STRIP_X_SIZE),
        legend.position = "bottom"
    )
)

# ======================================================================
# Section 4 (M): example cells for the most differential MEKi features
# ======================================================================
# Crops and their selection come from select_example_cells.py: for the
# starred features of K (the same features as L), cells near the median of one
# patient per tumor type, picked by eye or automatically (also marked in L). M
# is laid out like L, features in rows and tumor types in columns, with the
# DMSO, MEKi, and staurosporine crops side by side. The crops follow the
# single-cell crop style of AGENTS.md, each with its scale bar (drawn with
# microfilm); the text and stain legend are drawn here. The figure legend of M is in the markdown cell above.
# example_cells_df and example_groups are read in L
stopifnot(
    all(example_groups %in% example_cells_df$group),
    length(unique(example_cells_df$scale_bar_um)) == 1,
    # rerun select_example_cells.py when K's features change
    setequal(unique(example_cells_df$feature), example_feature_order),
    all(as.character(tumor_type_factor(example_cells_df$patient)) == example_cells_df$tumor_type)
)

# stain colours of the crops (CHANNEL_RGB in select_example_cells.py)
stain_colours <- c(
    DNA = rgb(0, 0.65, 0.84), ER = rgb(0, 0.65, 0.32),
    AGP = rgb(0.8, 0, 0.8), Mito = rgb(0.84, 0.1, 0.11)
)
example_stains <- intersect(
    names(stain_colours),
    unlist(strsplit(example_cells_df$channels_shown, "+", fixed = TRUE))
)
# gap between the crops of a tumor type, in crop sides
M_TILE_GAP <- 0.03
M_TEXT_SIZE <- 14
m_tiles_df <- example_cells_df %>%
    arrange(
        match(feature, example_feature_order), match(tumor_type, tumor_type_levels),
        match(group, example_groups)
    ) %>%
    mutate(
        feature_label = factor(wrap_feature(feature, width = 22), levels = levels(sc_values_df$feature_label)),
        Metadata_Biology_TumorType = factor(tumor_type, levels = tumor_type_levels),
        xmin = (match(group, example_groups) - 1) * (1 + M_TILE_GAP),
        xmax = xmin + 1
    )
crop_images <- setNames(
    lapply(m_tiles_df$crop_file, function(crop_file) {
        as.raster(magick::image_read(file.path(example_cells_dir, crop_file)))
    }),
    m_tiles_df$crop_file
)

# one crop per row, spanning xmin to xmax of its panel and kept square whatever
# the panel's size, with its text (the scale bar is part of the crop image)
GeomCropTile <- ggproto(
    "GeomCropTile", Geom,
    required_aes = c("xmin", "xmax", "crop_file", "annotation"),
    draw_key = draw_key_blank,
    draw_panel = function(data, panel_params, coord, images, text_size) {
        data <- coord$transform(data, panel_params)
        tiles <- lapply(seq_len(nrow(data)), function(i) {
            content <- grid::gList(
                grid::rasterGrob(images[[data$crop_file[[i]]]], width = 1, height = 1, interpolate = FALSE),
                # treatment and dose, then sample ID, top left
                grid::textGrob(
                    data$annotation[[i]],
                    x = 0.03, y = 0.97, just = c("left", "top"),
                    gp = grid::gpar(col = "white", fontsize = text_size, lineheight = 0.9)
                )
            )
            # the largest square that fits the crop's slot of the panel
            square <- grid::gTree(
                children = content,
                vp = grid::viewport(width = unit(1, "snpc"), height = unit(1, "snpc"))
            )
            grid::gTree(
                children = grid::gList(square),
                vp = grid::viewport(
                    x = data$xmin[[i]], width = data$xmax[[i]] - data$xmin[[i]],
                    just = "left"
                )
            )
        })
        grid::gTree(children = do.call(grid::gList, tiles))
    }
)

message(sprintf(
    "M: %d of %d crops picked by eye",
    sum(example_cells_df$selected_by %in% c("use", "good")), nrow(example_cells_df)
))

# the same facets as L, so patchwork lines the tumor type columns up under L's
stain_legend_df <- data.frame(stain = factor(example_stains, levels = example_stains))
panel_examples <- (
    ggplot(m_tiles_df)
    + layer(
        geom = GeomCropTile, stat = "identity", position = "identity",
        mapping = aes(xmin = xmin, xmax = xmax, crop_file = crop_file, annotation = annotation),
        params = list(images = crop_images, text_size = M_TEXT_SIZE)
    )
    # invisible points that carry the stain colour legend
    + geom_point(data = stain_legend_df, aes(x = 0.5, y = 0.5, colour = stain), alpha = 0)
    + facet_grid(feature_label ~ Metadata_Biology_TumorType, drop = FALSE)
    + scale_x_continuous(
        limits = c(0, length(example_groups) * (1 + M_TILE_GAP) - M_TILE_GAP),
        breaks = (seq_along(example_groups) - 1) * (1 + M_TILE_GAP) + 0.5,
        labels = example_groups, expand = c(0, 0)
    )
    + scale_y_continuous(limits = c(0, 1), expand = c(0, 0))
    + scale_colour_manual(values = stain_colours[example_stains], name = "Stain")
    + guides(colour = guide_legend(override.aes = list(alpha = 1, shape = 15, size = 12)))
    + labs(
        title = "Example cells",
        x = NULL, y = NULL
    )
    + theme_manuscript(base_size = base_size)
    + theme(
        panel.grid = element_blank(), panel.border = element_blank(),
        panel.background = element_blank(), panel.spacing.y = unit(2, "pt"),
        legend.key.spacing.x = grid::unit(0.4, "in"),
        axis.ticks = element_blank(), axis.text.y = element_blank(),
        axis.text.x = element_text(size = LM_TICK_SIZE - 1, angle = 0, hjust = 0.5, vjust = 1),
        strip.text.y = element_text(size = LM_STRIP_Y_SIZE, angle = 0),
        strip.text.x = element_text(size = LM_STRIP_X_SIZE),
        legend.position = "bottom"
    )
)

# ======================================================================
# Save the statistics
# ======================================================================
stats_df <- bind_rows(all_stats) %>%
    select(panel, test, value, unit, Metadata_Biology_TumorType, group_a, group_b, n_a, n_b, p_value, p_adj_bh) %>%
    mutate(significance = p_stars(p_adj_bh))
arrow::write_parquet(stats_df, stats_path)

# ======================================================================
# Assemble with patchwork
# ======================================================================
# a wide, near-square page; heights in inches
width <- 34
ROW_A_H_IN <- 9
ROW_I_K_IN <- 13
L_HEIGHT_IN <- 13.5
# side of a crop of M (also the height of its feature rows), from the width left
# beside the axis and strip text, and the height of all of M
M_ROW_HEIGHT_IN <- (width - 4.8) / 12.3
M_HEIGHT_IN <- length(example_feature_order) * M_ROW_HEIGHT_IN + 2.6
height <- ROW_A_H_IN + ROW_I_K_IN + L_HEIGHT_IN + M_HEIGHT_IN
options(repr.plot.width = width, repr.plot.height = height)

# Each row is composed on its own and then wrapped with wrap_elements() before
# stacking, so panels are aligned only within their row and each row fills the
# width evenly. Panel tags are therefore set per panel.
#   row 1 (A-H) = counts per well, organoid z-depth, volume / surface area
#   row 2 (I-K) = single-cell model: features unique to each group, feature-category
#                 composite, features where the groups diverge most
#   row 3 (L-M) = selected feature values, tumor type x feature (L), above
#                 the example cell crops in the same rows and columns (M)
tag_theme <- theme(plot.tag = element_text(face = "bold", size = 44))

row_counts_shape <- (
    wrap_plots(
        panel_sc_counts + labs(tag = "A"),
        panel_organoid_counts + labs(tag = "B"),
        panel_cells_per_organoid + labs(tag = "C"),
        panel_organoid_z_depth + labs(tag = "D"),
        panel_organoid_volume + labs(tag = "E"),
        panel_organoid_surface_area + labs(tag = "F"),
        panel_sc_volume + labs(tag = "G"),
        panel_sc_surface_area + labs(tag = "H"),
        nrow = 1, guides = "collect"
    )
    & tag_theme
    # the narrow panels of this row: smaller axis text, legend below
    & theme(
        axis.text = element_text(size = base_size - 5),
        axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5),
        axis.title = element_text(size = base_size - 2),
        plot.title.position = "plot",
        # clear of the panel tag
        plot.title = element_text(size = base_size, face = "bold", margin = margin(l = 40, b = 8)),
        legend.position = "bottom", legend.key.spacing.x = grid::unit(0.4, "in")
    )
)
# each of I-K is wrapped on its own, so its panel fills the row's height
# whatever the labels and legends of its neighbours take
row_lm <- wrap_plots(
    wrap_elements(panel_unique_features + labs(tag = "I") + tag_theme),
    wrap_elements(panel_composite + labs(tag = "J") + tag_theme),
    wrap_elements(panel_divergence & tag_theme),
    nrow = 1, widths = c(0.85, 1.05, 2)
)
panel_values <- panel_feature_values + labs(tag = "L") + tag_theme
panel_m <- panel_examples + labs(tag = "M") + tag_theme
# L above M in one patchwork, so their tumor type columns line up; M's panels
# get the height of their square crops
column_values_examples <- wrap_plots(
    panel_values,
    panel_m,
    ncol = 1,
    heights = grid::unit.c(
        grid::unit(1, "null"),
        grid::unit(length(example_feature_order) * M_ROW_HEIGHT_IN, "in")
    )
)

final_plot <- wrap_plots(
    wrap_elements(row_counts_shape),
    wrap_elements(row_lm),
    wrap_elements(column_values_examples),
    ncol = 1,
    heights = c(ROW_A_H_IN, ROW_I_K_IN, L_HEIGHT_IN + M_HEIGHT_IN)
)

ggsave(assembled_figure_path, plot = final_plot, width = width, height = height, dpi = 300)
final_plot
