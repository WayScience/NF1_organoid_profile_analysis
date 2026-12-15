# Figure 4: baseline (DMSO) comparison of the tumor types and tumor samples.
# Panels:
#   A, B. Cells per field of view (FOV) in DMSO wells
#   C, D. Number of neighbors (touching cells) of DMSO cells
#   E, F. Cell volume of DMSO cells (log scale)
#   G, H. Nuclear volume of DMSO cells
#   I. Typical DMSO cells per tumor type: 3D views of the cell's organoid (top) and
#      insets of the cell (bottom; the square marks the region of the inset). From
#      render_baseline_cells.py, which also draws the scale bars
# The two plots of every measure are: by tumor type and by tumor sample.
# The patient with samples of two tumor types (found from the patient IDs) is
# marked in every plot.
# Plots show the single values as violins: cells, or FOVs for the cell counts. Medians
# are not drawn; they are only the unit of the tests.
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
# exact two-sided Wilcoxon rank-sum of cNF vs pNF (bracket; the only tumor types with
# more than one sample), in A, C, E, and G. The
# "same patient" bracket of B, D, F, and H compares the two tumors of one patient, so
# the wells are the replicates there (same Wilcoxon test): this tells whether these two
# tumors differ, not whether their tumor types do. p-values are not corrected for the number of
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
source(file.path(root_dir, "utils", "r_plot_funcs.r"))

# --- paths (all relative to the git root) --------------------------------
profiles_3d_dir <- file.path(root_dir, "data", "profiles_3D")
# the tumor samples; leaves out NF0037_T1_CQ1, the re-imaged QC replicate
patient_ids_path <- file.path(root_dir, "data", "patient_IDs.txt")
figure_dir <- file.path(root_dir, "figures", "assembled_figure_4")
# 3D renders and their selection, from render_baseline_cells.py
renders_dir <- file.path(figure_dir, "data", "baseline_cells")
selection_path <- file.path(figure_dir, "results", "baseline_cells.parquet")
output_dir <- file.path(figure_dir, "figures")
stats_dir <- file.path(figure_dir, "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(stats_dir, recursive = TRUE, showWarnings = FALSE)
assembled_figure_path <- file.path(output_dir, "assembled_figure.png")
assembled_figure_pdf_path <- file.path(output_dir, "assembled_figure.pdf")
stats_path <- file.path(stats_dir, "figure_4_statistics.parquet")

# text sizes in points, for a 32 inch wide page
base_size <- 18
LABEL_SIZE <- 15
CROP_LABEL_SIZE <- 16
JITTER_SEED <- 0
# wider violin bandwidth for neighbors and cells per FOV, which are whole numbers
WHOLE_NUMBER_SMOOTHING <- 2.5
# fewer jittered points than this are drawn larger
FEW_POINTS <- 5000
NUCLEAR_VOLUME_COL <- "Nuclei_NoChannel_VolumeSizeShape_Volume"
CELL_VOLUME_COL <- "Cell_NoChannel_VolumeSizeShape_Volume"
# number of other segmented cells that touch the cell in 3D
NEIGHBORS_COL <- "Metadata_Neighbors_CellNoChannelNeighborsNeighborsCountAdjacent"
tumor_type_levels <- names(tumor_type_palette)
# the two tumor types with more than one tumor sample
COMPARED_TYPES <- c("cNF", "pNF")

# ======================================================================
# Tumor samples and the patient with two tumor types

# ======================================================================
samples_df <- tibble(sample = trimws(readLines(patient_ids_path))) %>%
    filter(sample != "") %>%
    add_tumor_type(root_dir, patient_col = "sample") %>%
    transmute(
        sample,
        tumor_type = factor(Metadata_Biology_TumorType, levels = tumor_type_levels),
        patient = sub("_T[0-9]+$", "", sample)
    ) %>%
    group_by(patient) %>%
    mutate(has_both = n_distinct(tumor_type) > 1) %>%
    ungroup()
stopifnot(!anyNA(samples_df$tumor_type))
both_patients <- unique(samples_df$patient[samples_df$has_both])
stopifnot(length(both_patients) == 1)
both_types <- as.character(sort(samples_df$tumor_type[samples_df$has_both]))
stopifnot(length(both_types) == 2)
both_label <- paste0("Patient with both\n", both_types[1], " and ", both_types[2], " (", both_patients, ")")
single_label <- "Patients with one\ntumor sample"

# by tumor type; the two samples of the marked patient meet at the border of their types
samples_df <- samples_df %>%
    arrange(tumor_type, if_else(tumor_type == both_types[1], has_both, !has_both), sample) %>%
    mutate(
        sample = factor(sample, levels = sample),
        marker = factor(if_else(has_both, both_label, single_label), levels = c(both_label, single_label))
    )
both_x <- which(samples_df$has_both)
stopifnot(diff(both_x) == 1)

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
                sample, well = Metadata_Experiment_Well, fov = Metadata_Experiment_WellFOV,
                normalized, passes_qc,
                nuclear_volume = all_of(NUCLEAR_VOLUME_COL),
                cell_volume = all_of(CELL_VOLUME_COL),
                neighbors = all_of(NEIGHBORS_COL)
            ),
        fovs = bind_rows(cells, organoid_fovs) %>%
            distinct(well = Metadata_Experiment_Well, fov = Metadata_Experiment_WellFOV) %>%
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
# cells per FOV, for every FOV with any segmented object; a FOV without any cell
# left counts as zero
count_fovs_df <- bind_rows(lapply(sample_data, `[[`, "fovs")) %>%
    left_join(
        bind_rows(lapply(sample_data, `[[`, "cells")) %>%
            group_by(sample, well, fov) %>%
            summarise(n_cells = sum(normalized), .groups = "drop"),
        by = c("sample", "well", "fov")
    ) %>%
    mutate(value = coalesce(n_cells, 0L)) %>%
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
# wells were imaged at different numbers of FOVs, so a well's count is its mean per FOV
count_wells_df <- well_values(count_fovs_df, "value", mean)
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
type_pair_test <- function(df, types, panel, measure, cell_set, unit = "tumor sample") {
    first <- df$value[df$tumor_type == types[1]]
    second <- df$value[df$tumor_type == types[2]]
    tibble(
        panel = panel, measure = measure, cell_set = cell_set,
        test = paste("Wilcoxon rank-sum (exact):", types[1], "vs", types[2]), unit = unit,
        n = paste0(length(first), " ", types[1], ", ", length(second), " ", types[2]),
        tumor_type_1 = types[1], tumor_type_2 = types[2],
        median_1 = median(first), median_2 = median(second),
        p_value = exact_rank_sum_p(first, second)
    )
}
measure_tests <- function(wells, type_panel, patient_panel, measure, cell_set) {
    samples <- sample_medians(wells)
    bind_rows(
        tumor_type_test(samples, type_panel, measure, cell_set),
        type_pair_test(samples, COMPARED_TYPES, type_panel, measure, cell_set),
        type_pair_test(
            wells %>% filter(has_both), both_types, patient_panel, measure, cell_set,
            unit = paste("well of", both_patients)
        )
    )
}
normalized_cells_df <- cells_df %>% filter(normalized)
qc_set <- "passes every QC flag"
not_shown <- "not shown"
stats_df <- bind_rows(
    measure_tests(count_wells_df, "A", "B", "cells per FOV", "normalized"),
    measure_tests(neighbor_wells_df, "C", "D", "neighbors per cell", qc_set),
    measure_tests(cell_wells_df, "E", "F", "cell volume", qc_set),
    measure_tests(nuclear_wells_df, "G", "H", "nuclear volume", qc_set),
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
# Plots (A-H)
# ======================================================================
count_title <- "Cells per FOV (DMSO)"
nuclear_title <- "Nuclear volume (µm³, DMSO)"
cell_title <- "Cell volume (µm³, DMSO)"
neighbor_title <- "Neighbors per cell (DMSO)"
tumor_type_colours <- scale_colour_manual(values = tumor_type_palette, guide = "none")
violins <- function(df, smoothing, width = 0.3) {
    # violin, with every value as a jittered point on top (rasterised: there are many);
    # the jitter is horizontal only, so the values stay exact. FOVs are far fewer than
    # cells, so their points are larger
    few <- nrow(df) < FEW_POINTS
    list(
        geom_violin(
            data = df, aes(colour = tumor_type),
            fill = "grey95", scale = "width", linewidth = 0.5, adjust = smoothing
        ),
        rasterise(
            geom_point(
                data = df, aes(colour = tumor_type),
                position = position_jitter(width = width, height = 0, seed = JITTER_SEED),
                size = if (few) 1.2 else 0.5, alpha = if (few) 0.6 else 0.3, stroke = 0
            ),
            dpi = 600
        )
    )
}

height_above <- function(values, log_y) {
    # function of a height above the data, as a fraction of their range (of its log)
    if (log_y) values <- values[values > 0]
    function(fraction) {
        if (log_y) max(values) * (max(values) / min(values))^fraction else max(values) * (1 + fraction)
    }
}

by_tumor_type <- function(values, y_title, panel, log_y = FALSE, smoothing = 1) {
    # violins: single values (cells or FOVs); bracket: test of cNF vs pNF
    above <- height_above(values$value, log_y)
    compared_x <- match(COMPARED_TYPES, tumor_type_levels)
    (
        ggplot(values, aes(x = tumor_type, y = value))
        + scale_x_discrete(drop = FALSE)
        + violins(values, smoothing)
        + annotate("segment", x = compared_x[1], xend = compared_x[2], y = above(0.06), yend = above(0.06))
        + annotate(
            "text", x = compared_x[1], y = above(0.12), hjust = 0,
            label = paste0(paste(COMPARED_TYPES, collapse = " vs "), ", ", p_text(panel, "Wilcoxon")), size = LABEL_SIZE / .pt
        )
        + tumor_type_colours
        + labs(x = "Tumor type", y = y_title, subtitle = paste0("Kruskal-Wallis, ", p_text(panel, "Kruskal")))
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(plot.subtitle = element_text(size = LABEL_SIZE), legend.position = "none")
    )
}

by_sample <- function(values, y_title, panel, log_y = FALSE, smoothing = 1) {
    # the two samples of the marked patient share a shaded band and a bracket;
    # bracket: test of their wells
    above <- height_above(values$value, log_y)
    (
        ggplot(values, aes(x = sample, y = value))
        + scale_x_discrete(drop = FALSE)
        + annotate(
            "rect", xmin = min(both_x) - 0.5, xmax = max(both_x) + 0.5,
            # the lower end of the axis: -Inf has no logarithm, but log(0) is -Inf
            ymin = if (log_y) 0 else -Inf, ymax = Inf,
            fill = "#FFD92F", alpha = 0.25
        )
        + violins(values, smoothing, width = 0.25)
        + annotate("segment", x = min(both_x) - 0.4, xend = max(both_x) + 0.4, y = above(0.06), yend = above(0.06))
        + annotate(
            "text", x = mean(both_x), y = above(0.12), label = paste0("same patient, ", p_text(panel, "Wilcoxon")), size = LABEL_SIZE / .pt
        )
        + tumor_type_colours
        + labs(x = "Tumor sample", y = y_title)
        + theme_manuscript(base_size = base_size, x_text = "angled")
        + theme(axis.text.x = element_text(
            colour = tumor_type_palette[as.character(samples_df$tumor_type)],
            face = if_else(samples_df$has_both, "bold", "plain")
        ), legend.position = "none")
    )
}

measure_panels <- function(values, y_title, panels, log_y = FALSE, smoothing = 1) {
    # the two plots of a measure; values: one row per cell (or FOV) with a value
    # column; panels: their letters
    plots <- list(
        by_tumor_type(values, y_title, panels[1], log_y, smoothing),
        by_sample(values, y_title, panels[2], log_y, smoothing)
    )
    Map(function(plot, panel) {
        if (log_y) plot <- plot + scale_y_log10(labels = scales::label_comma())
        plot + labs(tag = panel)
    }, plots, panels)
}
qc_cell_values <- function(column) qc_cells_df %>% mutate(value = .data[[column]])
plot_list <- c(
    measure_panels(count_fovs_df, count_title, c("A", "B"), smoothing = WHOLE_NUMBER_SMOOTHING),
    measure_panels(
        qc_cell_values("neighbors"), neighbor_title, c("C", "D"), smoothing = WHOLE_NUMBER_SMOOTHING
    ),
    measure_panels(qc_cell_values("cell_volume"), cell_title, c("E", "F"), log_y = TRUE),
    measure_panels(qc_cell_values("nuclear_volume"), nuclear_title, c("G", "H"))
)


# ======================================================================
# Montage (I)
# ======================================================================
selection_df <- read_parquet(selection_path) %>%
    mutate(tumor_type = factor(tumor_type, levels = tumor_type_levels)) %>%
    # one column per cell: its organoid above, the inset of the cell below
    pivot_longer(c(organoid_file, render_file), names_to = "image_type", values_to = "image_file") %>%
    mutate(column = position - 1, row = if_else(image_type == "organoid_file", 0, 1))
stopifnot(all(file.exists(file.path(renders_dir, selection_df$image_file))))
# stain colours of the renders (CHANNEL_RGB in render_baseline_cells.py)
stain_colours <- c(
    DNA = rgb(0, 0.65, 0.84), ER = rgb(0, 0.65, 0.32), AGP = rgb(0.8, 0, 0.8), Mito = rgb(0.84, 0.1, 0.11)
)
# tiles are 1 wide with a narrow gap, wider between the rows; y runs downwards
TILE_STEP <- 1.02
ROW_STEP <- 1.06
INSET_LINEWIDTH <- 0.9
montage_df <- selection_df %>%
    mutate(
        x = column * TILE_STEP, y = -row * ROW_STEP,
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
# the square around the region of the inset, and the outline of the inset itself
inset_df <- montage_df %>%
    mutate(
        is_organoid = image_type == "organoid_file",
        xmin = if_else(is_organoid, x + inset_left, x),
        xmax = if_else(is_organoid, xmin + inset_side, x + 1),
        ymax = if_else(is_organoid, y - inset_top, y),
        ymin = if_else(is_organoid, ymax - inset_side, y - 1)
    )
# lines from the lower corners of the square to the upper corners of the inset
connector_df <- inset_df %>%
    filter(is_organoid) %>%
    mutate(left_end = x, right_end = x + 1) %>%
    select(tumor_type, ymin, xmin, xmax, left_end, right_end)
connector_df <- bind_rows(
    transmute(connector_df, tumor_type, x = xmin, xend = left_end, y = ymin),
    transmute(connector_df, tumor_type, x = xmax, xend = right_end, y = ymin)
)
panel_m <- (
    ggplot(montage_df)
    + render_layers
    # grey, so that the lines show on the black images and on the white gap
    + geom_segment(
        data = connector_df, aes(x = x, xend = xend, y = y, yend = -ROW_STEP),
        colour = "grey65", linewidth = INSET_LINEWIDTH * 0.7
    )
    + geom_rect(
        data = inset_df, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
        fill = NA, colour = "grey65", linewidth = INSET_LINEWIDTH
    )
    # dark backing, so that the labels stay readable on bright cells and lines
    + geom_label(
        aes(x = x + 0.015, y = y - 0.015, label = label, colour = NULL),
        colour = "white", fill = alpha("black", 0.65), border.colour = NA,
        label.r = grid::unit(0, "pt"), label.padding = grid::unit(4, "pt"),
        hjust = 0, vjust = 1, size = CROP_LABEL_SIZE / .pt, lineheight = 0.95
    )
    # invisible points that only make the stain legend
    + geom_point(
        data = tibble(stain = factor(names(stain_colours), levels = names(stain_colours)), tumor_type = montage_df$tumor_type[1]),
        aes(x = 0.5, y = -0.5, colour = stain), alpha = 0
    )
    + facet_wrap(vars(tumor_type), nrow = 1)
    + scale_y_continuous(breaks = c(-0.5, -ROW_STEP - 0.5), labels = c("Organoid", "Inset: single cell"))
    + scale_colour_manual(values = stain_colours, name = "Stain")
    + guides(colour = guide_legend(override.aes = list(alpha = 1, shape = 15, size = 8)))
    + coord_fixed(xlim = c(0, TILE_STEP + 1), ylim = c(-ROW_STEP - 1, 0), expand = FALSE, clip = "off")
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
height <- 19
options(repr.plot.width = width, repr.plot.height = height)

tag_theme <- theme(plot.tag = element_text(face = "bold", size = 28))
plots <- (
    # two measures per row
    wrap_plots(plot_list, nrow = 2, widths = rep(c(1.25, 1.9), 2), guides = "collect")
    + plot_annotation(theme = theme(legend.position = "bottom"))
    & tag_theme
)
final_plot <- wrap_plots(
    wrap_elements(plots),
    wrap_elements(panel_m + labs(tag = "I") + tag_theme),
    ncol = 1, heights = c(13, 6)
)

ggsave(assembled_figure_path, plot = final_plot, width = width, height = height, dpi = 600)
ggsave(
    assembled_figure_pdf_path, plot = final_plot, width = width, height = height, dpi = 600,
    device = cairo_pdf
)
final_plot
