# Figure 4: baseline (DMSO) comparison of the tumor types and tumor samples.
# Panels:
#   A, B, C. Cells per field of view (FOV) in DMSO wells
#   D, E, F. Number of neighbors (touching cells) of DMSO cells
#   G, H, I. Cell volume of DMSO cells (log scale)
#   J, K, L. Nuclear volume of DMSO cells
#   M. Typical DMSO cells per tumor type: 3D views of the whole field of view and of
#      the cell (render_baseline_cells.py, which also draws the scale bars)
# The three plots of every measure are: by tumor type, by tumor sample, and the cNF vs
# the pNF of the patient with both.
# The patient with both a cNF and a pNF sample (found from the patient IDs) is
# marked in every plot.
#
# Cells:
#   - Counts use the normalized single-cell profiles, as 1.EDA step 7.
#   - Volumes and neighbors use the cells that pass every QC flag. With the debris QC these
#     are (nearly) the normalized cells. NF0018_T6 still has the older QC without the
#     debris flags: its normalized profile also keeps cells without a parent organoid,
#     whose nuclei were not checked for size. The tests are repeated on the normalized
#     cells as a sensitivity analysis (saved only).
#
# Statistics: the replicate is the tumor sample (the median of its well values),
# because wells of one tumor are not independent. Kruskal-Wallis across tumor types, and
# exact two-sided Wilcoxon rank-sum of cNF vs pNF (bracket), in A, D, G, and J. B, E, H,
# and K are descriptive. C, F, I, and L compare two tumors of one patient, so the wells
# are the replicates there (same Wilcoxon test): this tells whether these two tumors
# differ, not whether cNF and pNF do. p-values are not corrected for the number of
# tests. Saved to results/figure_4_statistics.parquet.

packages <- c("ggplot2", "patchwork", "dplyr", "tidyr", "arrow", "ggrastr", "png")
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

# --- paths (all relative to the git root) --------------------------------
profiles_3d_dir <- file.path(root_dir, "data", "profiles_3D")
figure_dir <- file.path(root_dir, "figures", "assembled_figure_4")
# 3D renders and their selection, from render_baseline_cells.py
renders_dir <- file.path(figure_dir, "data", "baseline_cells")
selection_path <- file.path(figure_dir, "results", "baseline_cells.parquet")
output_dir <- file.path(figure_dir, "figures")
stats_dir <- file.path(figure_dir, "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(stats_dir, recursive = TRUE, showWarnings = FALSE)
assembled_figure_path <- file.path(output_dir, "assembled_figure.png")
stats_path <- file.path(stats_dir, "figure_4_statistics.parquet")

# text sizes in points, for a 32 inch wide page
base_size <- 18
LABEL_SIZE <- 15
CROP_LABEL_SIZE <- 16
JITTER_SEED <- 0
# wider violin bandwidth for neighbors, which are whole numbers
NEIGHBOR_SMOOTHING <- 2.5
NUCLEAR_VOLUME_COL <- "Nuclei_NoChannel_VolumeSizeShape_Volume"
CELL_VOLUME_COL <- "Cell_NoChannel_VolumeSizeShape_Volume"
# number of other segmented cells that touch the cell in 3D
NEIGHBORS_COL <- "Metadata_Neighbors_CellNoChannelNeighborsNeighborsCountAdjacent"
tumor_type_levels <- names(tumor_type_palette)

# ======================================================================
# Tumor samples and the patient with both cNF and pNF

# ======================================================================
# tumor_type_lookup leaves out NF0037_T1_CQ1, the re-imaged QC replicate
samples_df <- tibble(
    sample = names(tumor_type_lookup),
    tumor_type = factor(unname(tumor_type_lookup), levels = tumor_type_levels),
    patient = sub("_T[0-9]+$", "", names(tumor_type_lookup))
) %>%
    group_by(patient) %>%
    mutate(has_both = all(c("cNF", "pNF") %in% tumor_type)) %>%
    ungroup()
both_patients <- unique(samples_df$patient[samples_df$has_both])
stopifnot(length(both_patients) == 1)
both_label <- paste0("Patient with both\ncNF and pNF (", both_patients, ")")
single_label <- "Patients with one\ntumor sample"

# by tumor type; the two samples of the marked patient meet at the cNF / pNF border
samples_df <- samples_df %>%
    arrange(tumor_type, if_else(tumor_type == "cNF", has_both, !has_both), sample) %>%
    mutate(
        sample = factor(sample, levels = sample),
        marker = factor(if_else(has_both, both_label, single_label), levels = c(both_label, single_label))
    )
both_x <- which(samples_df$has_both)

# ======================================================================
# DMSO cells and wells
# ======================================================================
key_cols <- c("Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID")
read_sample <- function(sample) {
    # every segmented DMSO cell, with whether it is in the normalized profile and
    # whether it passes every QC flag; and the DMSO FOVs with any segmented object
    sample_dir <- file.path(profiles_3d_dir, sample)
    cells <- read_parquet(
        file.path(sample_dir, "4.qc_profiles", "sc_flagged_outliers.parquet"),
        col_select = c(
            all_of(c(
                "Metadata_Experiment_Treatment", "Metadata_Experiment_Well", key_cols,
                NUCLEAR_VOLUME_COL, CELL_VOLUME_COL, NEIGHBORS_COL
            )),
            starts_with("Metadata_cqc_")
        )
    ) %>%
        filter(Metadata_Experiment_Treatment == "DMSO")
    normalized <- read_parquet(
        file.path(sample_dir, "5.normalized_profiles", "sc_norm.parquet"),
        col_select = all_of(key_cols)
    ) %>%
        mutate(normalized = TRUE)
    organoid_fovs <- read_parquet(
        file.path(sample_dir, "4.qc_profiles", "organoid_flagged_outliers.parquet"),
        col_select = all_of(c("Metadata_Experiment_Treatment", "Metadata_Experiment_Well", "Metadata_Experiment_WellFOV"))
    ) %>%
        filter(Metadata_Experiment_Treatment == "DMSO")
    list(
        cells = cells %>%
            left_join(normalized, by = key_cols, relationship = "one-to-one") %>%
            mutate(
                sample = sample,
                normalized = coalesce(normalized, FALSE),
                # a flag is missing only where Metadata_cqc_nan_detected is TRUE
                passes_qc = !if_any(starts_with("Metadata_cqc_"), ~ coalesce(as.logical(.x), FALSE))
            ) %>%
            select(
                sample, well = Metadata_Experiment_Well, normalized, passes_qc,
                nuclear_volume = all_of(NUCLEAR_VOLUME_COL),
                cell_volume = all_of(CELL_VOLUME_COL),
                neighbors = all_of(NEIGHBORS_COL)
            ),
        fovs = bind_rows(cells, organoid_fovs) %>%
            distinct(well = Metadata_Experiment_Well, fov = Metadata_Experiment_WellFOV) %>%
            count(well, name = "n_fovs") %>%
            mutate(sample = sample)
    )
}
sample_data <- lapply(as.character(samples_df$sample), read_sample)
add_sample_info <- function(df) {
    df %>%
        mutate(sample = factor(sample, levels = levels(samples_df$sample))) %>%
        left_join(samples_df, by = "sample")
}
cells_df <- add_sample_info(bind_rows(lapply(sample_data, `[[`, "cells")))
# wells were imaged at different numbers of FOVs, so counts are per FOV; a well
# without any cell left counts as zero
count_wells_df <- bind_rows(lapply(sample_data, `[[`, "fovs")) %>%
    left_join(
        bind_rows(lapply(sample_data, `[[`, "cells")) %>%
            group_by(sample, well) %>%
            summarise(n_cells = sum(normalized), .groups = "drop"),
        by = c("sample", "well")
    ) %>%
    mutate(value = coalesce(n_cells, 0L) / n_fovs) %>%
    add_sample_info()

well_values <- function(df, column, summary_function = median) {
    df %>%
        group_by(sample, tumor_type, patient, has_both, marker, well) %>%
        summarise(value = summary_function(.data[[column]]), .groups = "drop")
}
sample_medians <- function(wells) {
    wells %>%
        group_by(sample, tumor_type, patient, has_both, marker) %>%
        summarise(value = median(value), n_wells = n(), .groups = "drop")
}
qc_cells_df <- cells_df %>% filter(passes_qc)
stopifnot(!anyNA(qc_cells_df[c("nuclear_volume", "cell_volume", "neighbors")]))
count_samples_df <- sample_medians(count_wells_df)
nuclear_wells_df <- well_values(qc_cells_df, "nuclear_volume")
nuclear_samples_df <- sample_medians(nuclear_wells_df)
cell_wells_df <- well_values(qc_cells_df, "cell_volume")
cell_samples_df <- sample_medians(cell_wells_df)
# the mean of a well, because medians of small whole numbers are too coarse
neighbor_wells_df <- well_values(qc_cells_df, "neighbors", mean)
neighbor_samples_df <- sample_medians(neighbor_wells_df)
for (df in list(count_samples_df, nuclear_samples_df, cell_samples_df, neighbor_samples_df)) {
    stopifnot(nrow(df) == nrow(samples_df))
}

# ======================================================================
# Statistics (one value per tumor sample)
# ======================================================================
tumor_type_test <- function(df, panel, measure, cell_set) {
    tibble(
        panel = panel, measure = measure, cell_set = cell_set,
        test = "Kruskal-Wallis across tumor types", unit = "tumor sample",
        n = paste(table(df$tumor_type), names(table(df$tumor_type)), collapse = ", "),
        p_value = kruskal.test(df$value, df$tumor_type)$p.value
    )
}
exact_rank_sum_p <- function(x, y) {
    # exact two-sided Wilcoxon rank-sum test over all ways to split the values, which
    # also holds with ties (wilcox.test is not exact then)
    ranks <- rank(c(x, y))
    expected <- length(x) * mean(ranks)
    sums <- combn(length(ranks), length(x), function(i) sum(ranks[i]))
    mean(abs(sums - expected) >= abs(sum(ranks[seq_along(x)]) - expected) - 1e-9)
}
cnf_pnf_test <- function(df, panel, measure, cell_set, unit = "tumor sample") {
    cnf <- df$value[df$tumor_type == "cNF"]
    pnf <- df$value[df$tumor_type == "pNF"]
    tibble(
        panel = panel, measure = measure, cell_set = cell_set,
        test = "Wilcoxon rank-sum (exact): cNF vs pNF", unit = unit,
        n = paste0(length(cnf), " cNF, ", length(pnf), " pNF"),
        median_cnf = median(cnf), median_pnf = median(pnf),
        p_value = exact_rank_sum_p(cnf, pnf)
    )
}
measure_tests <- function(wells, type_panel, patient_panel, measure, cell_set) {
    samples <- sample_medians(wells)
    bind_rows(
        tumor_type_test(samples, type_panel, measure, cell_set),
        cnf_pnf_test(samples, type_panel, measure, cell_set),
        cnf_pnf_test(
            wells %>% filter(has_both), patient_panel, measure, cell_set,
            unit = paste("well of", both_patients)
        )
    )
}
normalized_cells_df <- cells_df %>% filter(normalized)
qc_set <- "passes every QC flag"
not_shown <- "not shown"
stats_df <- bind_rows(
    measure_tests(count_wells_df, "A", "C", "cells per FOV", "normalized"),
    measure_tests(neighbor_wells_df, "D", "F", "neighbors per cell", qc_set),
    measure_tests(cell_wells_df, "G", "I", "cell volume", qc_set),
    measure_tests(nuclear_wells_df, "J", "L", "nuclear volume", qc_set),
    measure_tests(
        well_values(normalized_cells_df, "nuclear_volume"), not_shown, not_shown, "nuclear volume", "normalized"
    ),
    measure_tests(
        well_values(normalized_cells_df, "cell_volume"), not_shown, not_shown, "cell volume", "normalized"
    ),
    measure_tests(
        well_values(normalized_cells_df, "neighbors", mean), not_shown, not_shown, "neighbors per cell", "normalized"
    )
)
write_parquet(stats_df, stats_path)
p_text <- function(shown_panel, test_name) {
    p <- stats_df$p_value[stats_df$panel == shown_panel & startsWith(stats_df$test, test_name)]
    stopifnot(length(p) == 1)
    if (p < 0.001) "p < 0.001" else paste("p =", formatC(p, digits = 2, format = "fg", flag = "#"))
}

# ======================================================================
# Plots (A-L)
# ======================================================================
count_title <- "Cells per FOV (DMSO wells)"
nuclear_title <- "Nuclear volume (µm³, DMSO)"
cell_title <- "Cell volume (µm³, DMSO)"
neighbor_title <- "Neighbors per cell (DMSO)"
marker_shapes <- setNames(c(23, 21), levels(samples_df$marker))
marker_fills <- setNames(c("#FFD92F", "white"), levels(samples_df$marker))
marker_scales <- list(
    scale_shape_manual(values = marker_shapes, name = "Tumor sample median", drop = FALSE),
    scale_fill_manual(values = marker_fills, name = "Tumor sample median", drop = FALSE),
    scale_colour_manual(values = tumor_type_palette, guide = "none")
)
small_points <- function(df, width) {
    rasterise(
        geom_point(
            data = df, aes(colour = tumor_type),
            position = position_jitter(width = width, height = 0, seed = JITTER_SEED),
            size = 1.5, alpha = 0.6
        ),
        dpi = 600
    )
}

height_above <- function(values, log_y) {
    # function of a height above the data, as a fraction of their range (of its log)
    function(fraction) {
        if (log_y) max(values) * (max(values) / min(values))^fraction else max(values) * (1 + fraction)
    }
}

by_tumor_type <- function(violin_df, wells, samples, y_title, panel, log_y = FALSE, smoothing = 1) {
    # violins: violin_df; small points: wells; large points: tumor samples; bracket:
    # test of cNF vs pNF
    above <- height_above(c(wells$value, violin_df$value), log_y)
    p <- ggplot(wells, aes(x = tumor_type, y = value))
    if (!is.null(violin_df)) {
        p <- p + geom_violin(
            data = violin_df, aes(colour = tumor_type),
            fill = "grey95", scale = "width", linewidth = 0.5, adjust = smoothing
        )
    }
    (
        p
        + small_points(wells, 0.2)
        + geom_point(
            data = samples, aes(shape = marker, fill = marker),
            position = position_jitter(width = 0.25, height = 0, seed = JITTER_SEED),
            size = 5, stroke = 1
        )
        + annotate("segment", x = 1, xend = 2, y = above(0.06), yend = above(0.06))
        + annotate(
            "text", x = 1.5, y = above(0.12), label = p_text(panel, "Wilcoxon"), size = LABEL_SIZE / .pt
        )
        + marker_scales
        + labs(x = "Tumor type", y = y_title, subtitle = paste0("Kruskal-Wallis, ", p_text(panel, "Kruskal")))
        + theme_manuscript(base_size = base_size)
        + theme(plot.subtitle = element_text(size = LABEL_SIZE), legend.position = "bottom")
    )
}

by_sample <- function(violin_df, wells, samples, y_title, log_y = FALSE, smoothing = 1) {
    # the two samples of the marked patient share a shaded band and a bracket
    above <- height_above(c(wells$value, violin_df$value), log_y)
    p <- (
        ggplot(wells, aes(x = sample, y = value))
        + scale_x_discrete(drop = FALSE)
        + annotate(
            "rect", xmin = min(both_x) - 0.5, xmax = max(both_x) + 0.5,
            # the lower end of the axis: -Inf has no logarithm, but log(0) is -Inf
            ymin = if (log_y) 0 else -Inf, ymax = Inf,
            fill = "#FFD92F", alpha = 0.25
        )
    )
    if (!is.null(violin_df)) {
        p <- p + geom_violin(
            data = violin_df, aes(colour = tumor_type),
            fill = "grey95", scale = "width", linewidth = 0.5, adjust = smoothing
        )
    }
    (
        p
        + small_points(wells, 0.15)
        + geom_point(data = samples, aes(shape = marker, fill = marker), size = 5, stroke = 1)
        + annotate("segment", x = min(both_x) - 0.4, xend = max(both_x) + 0.4, y = above(0.06), yend = above(0.06))
        + annotate(
            "text", x = mean(both_x), y = above(0.12), label = "same patient", size = LABEL_SIZE / .pt
        )
        + marker_scales
        + labs(x = "Tumor sample", y = y_title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(axis.text.x = element_text(
            colour = tumor_type_palette[as.character(samples_df$tumor_type)],
            face = if_else(samples_df$has_both, "bold", "plain")
        ), legend.position = "bottom")
    )
}

within_patient <- function(violin_df, wells, samples, y_title, panel, log_y = FALSE, smoothing = 1) {
    # the cNF and the pNF of the patient with both; bracket: test on the wells
    only_both <- function(df) df %>% filter(has_both) %>% mutate(tumor_type = droplevels(tumor_type))
    above <- height_above(c(only_both(wells)$value, if (!is.null(violin_df)) only_both(violin_df)$value), log_y)
    p <- ggplot(only_both(wells), aes(x = tumor_type, y = value))
    if (!log_y) p <- p + expand_limits(y = 0)
    if (!is.null(violin_df)) {
        p <- p + geom_violin(
            data = only_both(violin_df), aes(colour = tumor_type),
            fill = "grey95", scale = "width", linewidth = 0.5, adjust = smoothing
        )
    }
    (
        p
        + small_points(only_both(wells), 0.15)
        + geom_line(data = only_both(samples), aes(group = patient), linetype = "dashed", linewidth = 0.7)
        + geom_point(data = only_both(samples), aes(shape = marker, fill = marker), size = 5, stroke = 1)
        + marker_scales
        + annotate("segment", x = 1, xend = 2, y = above(0.06), yend = above(0.06))
        + annotate(
            "text", x = 1.5, y = above(0.12), label = p_text(panel, "Wilcoxon"), size = LABEL_SIZE / .pt
        )
        + labs(x = paste(both_patients, "tumor"), y = y_title, subtitle = "Same patient, wells")
        + theme_manuscript(base_size = base_size)
        + theme(
            plot.subtitle = element_text(size = LABEL_SIZE),
            panel.background = element_rect(fill = alpha("#FFD92F", 0.25)),
            # the legend of the other plots holds here too
            legend.position = "none"
        )
    )
}

measure_panels <- function(column, wells, samples, y_title, panels, log_y = FALSE, smoothing = 1) {
    # the three plots of a measure; panels: their letters; column: the single-cell
    # values for the violins, or NULL
    cells <- if (!is.null(column)) qc_cells_df %>% mutate(value = .data[[column]])
    plots <- list(
        by_tumor_type(cells, wells, samples, y_title, panels[1], log_y, smoothing),
        by_sample(cells, wells, samples, y_title, log_y, smoothing),
        within_patient(cells, wells, samples, y_title, panels[3], log_y, smoothing)
    )
    Map(function(plot, panel) {
        if (log_y) plot <- plot + scale_y_log10(labels = scales::label_comma())
        plot + labs(tag = panel)
    }, plots, panels)
}
plot_list <- c(
    measure_panels(NULL, count_wells_df, count_samples_df, count_title, c("A", "B", "C")),
    measure_panels(
        "neighbors", neighbor_wells_df, neighbor_samples_df, neighbor_title, c("D", "E", "F"),
        smoothing = NEIGHBOR_SMOOTHING
    ),
    measure_panels("cell_volume", cell_wells_df, cell_samples_df, cell_title, c("G", "H", "I"), log_y = TRUE),
    measure_panels("nuclear_volume", nuclear_wells_df, nuclear_samples_df, nuclear_title, c("J", "K", "L"))
)

# ======================================================================
# Montage (M)
# ======================================================================
selection_df <- read_parquet(selection_path) %>%
    mutate(tumor_type = factor(tumor_type, levels = tumor_type_levels)) %>%
    # one column per cell: its FOV above, its crop below
    pivot_longer(c(fov_file, render_file), names_to = "image_type", values_to = "image_file") %>%
    mutate(column = position - 1, row = if_else(image_type == "fov_file", 0, 1))
stopifnot(all(file.exists(file.path(renders_dir, selection_df$image_file))))
# stain colours of the renders (CHANNEL_RGB in render_baseline_cells.py)
stain_colours <- c(
    DNA = rgb(0, 0.65, 0.84), ER = rgb(0, 0.65, 0.32), AGP = rgb(0.8, 0, 0.8), Mito = rgb(0.84, 0.1, 0.11)
)
# tiles are 1 wide with a narrow gap; y runs downwards
TILE_STEP <- 1.02
montage_df <- selection_df %>%
    mutate(
        x = column * TILE_STEP, y = -row * TILE_STEP,
        label = paste0("DMSO\n", patient, if_else(patient %in% samples_df$sample[samples_df$has_both], " ◆", ""))
    )
render_layers <- lapply(seq_len(nrow(montage_df)), function(i) {
    tile <- montage_df[i, ]
    layer(
        data = tile, mapping = aes(x = x, y = y), stat = "identity", position = "identity",
        geom = ggplot2::GeomCustomAnn, inherit.aes = FALSE,
        params = list(
            grob = grid::rasterGrob(
                readPNG(file.path(renders_dir, tile$image_file)),
                width = grid::unit(1, "npc"), height = grid::unit(1, "npc")
            ),
            xmin = tile$x, xmax = tile$x + 1, ymin = tile$y - 1, ymax = tile$y
        )
    )
})
panel_m <- (
    ggplot(montage_df)
    + render_layers
    + geom_text(
        aes(x = x + 0.03, y = y - 0.03, label = label, colour = NULL),
        colour = "white", hjust = 0, vjust = 1, size = CROP_LABEL_SIZE / .pt, lineheight = 0.95
    )
    # invisible points that only make the stain legend
    + geom_point(
        data = tibble(stain = factor(names(stain_colours), levels = names(stain_colours)), tumor_type = montage_df$tumor_type[1]),
        aes(x = 0.5, y = -0.5, colour = stain), alpha = 0
    )
    + facet_wrap(vars(tumor_type), nrow = 1)
    + scale_y_continuous(breaks = c(-0.5, -TILE_STEP - 0.5), labels = c("Whole FOV", "Single cell"))
    + scale_colour_manual(values = stain_colours, name = "Stain")
    + guides(colour = guide_legend(override.aes = list(alpha = 1, shape = 15, size = 8)))
    + coord_fixed(xlim = c(0, TILE_STEP + 1), ylim = c(-TILE_STEP - 1, 0), expand = FALSE)
    + theme_manuscript_void(base_size = base_size)
    + theme(
        strip.text = element_text(size = base_size, face = "bold", margin = margin(b = 6)),
        panel.spacing.x = grid::unit(0.12, "in"),
        axis.text.y = element_text(size = LABEL_SIZE, angle = 90, hjust = 0.5, margin = margin(r = 4)),
        legend.position = "bottom"
    )
)

# ======================================================================
# Assemble with patchwork
# ======================================================================
width <- 32
height <- 23
options(repr.plot.width = width, repr.plot.height = height)

tag_theme <- theme(plot.tag = element_text(face = "bold", size = 28))
plots <- (
    # two measures per row
    wrap_plots(plot_list, nrow = 2, widths = rep(c(1.25, 1.9, 0.75), 2), guides = "collect")
    + plot_annotation(theme = theme(legend.position = "bottom"))
    & tag_theme
)
final_plot <- wrap_plots(
    wrap_elements(plots),
    wrap_elements(panel_m + labs(tag = "M") + tag_theme),
    ncol = 1, heights = c(13, 10)
)

ggsave(assembled_figure_path, plot = final_plot, width = width, height = height, dpi = 600)
final_plot
