packages <- c("dplyr", "arrow", "ComplexHeatmap", "circlize", "grid")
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

consensus_path <- file.path(
    root_dir, "data", "profiles_3D", "all_patients", "3.consensus_profiles",
    "sc_norm_consensus_from_fs.parquet"
)
figures_dir <- file.path(root_dir, "figures", "assembled_figure_3", "figures")
# the panel, and its plots one per page: read by assembled_figure_3.ipynb, which deletes them
# once they are in the figure and in the pages of the individual plots
panels_dir <- file.path(figures_dir, "panels")
heatmap_panel_path <- file.path(panels_dir, "heatmap_panel.pdf")
individual_plots_path <- file.path(panels_dir, "heatmap_panel_plots.pdf")
dir.create(panels_dir, recursive = TRUE, showWarnings = FALSE)
# as a script, drawing the heatmaps would otherwise open the default device and leave Rplots.pdf
if (!interactive()) pdf(NULL)

# Text sizes (pt) and dimensions at the panel's printed size
FONT_TITLE <- 20
FONT_SLICE <- 14
FONT_ANNOTATION <- 15
FONT_LEGEND_TITLE <- 16
FONT_LEGEND <- 14
PAGE_WIDTH <- 28
LEGEND_HEIGHT <- 2.5
TITLE_HEIGHT <- 0.4
BODY_HEIGHT <- unit(145, "mm")
# the heatmap bodies are images of about 75 ppi x this factor: at least 600 ppi
RASTER_QUALITY <- 9
# Panel identifiers of this panel's plots, and their size on this page: 25 pt prints as 18 pt
# once the panel is scaled to its place in Figure 3 (page width 28 in, figure width 20 in).
TAGS <- LETTERS[8:12]
TAG_SIZE <- 25

df <- arrow::read_parquet(consensus_path)
# NF0037_T1_CQ1 is a separate analysis; samples without a treatment are an incomplete
# metadata join, not a condition (both as in 19.plot_profile_heatmaps.r)
df <- df[df$Metadata_Biology_PatientTumor != "NF0037_T1_CQ1" & !is.na(df$Metadata_Experiment_Treatment), ]
# TEMPORARY: patients left out of Figure 3 for now; remove to restore them
df <- df[!df$Metadata_Biology_PatientTumor %in% c("SARCO219_T2"), ]
metadata_columns <- grep("^Metadata_", colnames(df), value = TRUE)
feature_columns <- setdiff(colnames(df), metadata_columns)
feature_columns <- feature_columns[!vapply(df[feature_columns], function(x) all(is.na(x)), logical(1))]
df <- df[stats::complete.cases(df[, feature_columns]), ]

metadata <- df[, metadata_columns]
metadata <- add_tumor_type(metadata, root_dir)
missing_dose <- is.na(metadata$Metadata_Experiment_Dose) | is.na(metadata$Metadata_Experiment_Unit)
metadata$dose_label <- ifelse(
    missing_dose, "None", paste0(metadata$Metadata_Experiment_Dose, metadata$Metadata_Experiment_Unit)
)
metadata$dose_label <- ifelse(metadata$dose_label == "1%", "1% (DMSO only)", metadata$dose_label)

feature_annotations <- parse_3d_features(feature_columns)

lookup_colors <- function(labels, palette, fallback = "#999999") {
    labels <- sort(unique(labels))
    colors <- setNames(rep(fallback, length(labels)), labels)
    known <- intersect(labels, names(palette))
    colors[known] <- palette[known]
    colors
}

legend_param <- function(title, ncol = 1) {
    list(
        title = title, ncol = ncol,
        title_gp = gpar(fontsize = FONT_LEGEND_TITLE, fontface = "bold"),
        labels_gp = gpar(fontsize = FONT_LEGEND),
        grid_height = unit(4.5, "mm"), grid_width = unit(4.5, "mm")
    )
}

# legend of a discrete annotation: only the levels present, sorted, as ComplexHeatmap
# would draw it
annotation_legend <- function(title, values, colors, ncol = 1) {
    levels_present <- sort(unique(values))
    do.call(Legend, c(
        list(labels = levels_present, legend_gp = gpar(fill = unname(colors[levels_present]))),
        legend_param(title, ncol)
    ))
}

# patients named with their tumour type, e.g. "SARCO219_T2 (MPNST)"
patients <- sort(unique(metadata$Metadata_Biology_PatientTumor))
patient_tumor_types <- tumor_type_lookup_for(patients, root_dir)
patient_labels <- setNames(paste0(patients, " (", patient_tumor_types[patients], ")"), patients)
metadata$patient_label <- unname(patient_labels[metadata$Metadata_Biology_PatientTumor])
top_colors <- list(
    Treatment = custom_treatment_palette,
    Dose = lookup_colors(metadata$dose_label, dose_label_palette),
    Patient = setNames(tab20_palette_for_patients[seq_along(patients)], patient_labels),
    `Tumor type` = tumor_type_palette
)
right_colors <- list(
    Compartment = lookup_colors(
        feature_annotations$compartment, c(sc_compartment_palette, organoid_compartment_palette)
    ),
    `Feature type` = lookup_colors(feature_annotations$feature_type, feature_type_palette),
    Channel = lookup_colors(feature_annotations$channel, channel_palette)
)

# legends are drawn once for all heatmaps (see Save)
sample_annotation <- function(show_names) {
    HeatmapAnnotation(
        Treatment = metadata$Metadata_Experiment_Treatment,
        Dose = metadata$dose_label,
        Patient = metadata$patient_label,
        `Tumor type` = metadata$Metadata_Biology_TumorType,
        col = top_colors,
        show_legend = FALSE,
        show_annotation_name = show_names,
        annotation_name_side = "left",
        annotation_name_gp = gpar(fontsize = FONT_ANNOTATION),
        simple_anno_size = unit(5, "mm")
    )
}

feature_annotation <- rowAnnotation(
    Compartment = feature_annotations$compartment,
    `Feature type` = feature_annotations$feature_type,
    Channel = feature_annotations$channel,
    col = right_colors,
    show_legend = FALSE,
    # names above the colour bars, reading upwards
    annotation_name_side = "top",
    annotation_name_rot = 90,
    annotation_name_gp = gpar(fontsize = FONT_ANNOTATION),
    simple_anno_size = unit(4, "mm")
)

# features are rows, samples columns; colour scale capped at the 99th percentile
# absolute value so a few outliers do not wash out the rest
mat <- t(as.matrix(df[, feature_columns]))
cap <- quantile(abs(mat), 0.99, na.rm = TRUE)
value_col_fun <- colorRamp2(c(-cap, 0, cap), c("#2166AC", "white", "#B2182B"))
na_safe_dist <- function(m) {
    m[is.na(m)] <- 0
    stats::dist(m)
}

draw_profiles <- function(show_names = FALSE, cluster = TRUE, cluster_rows = cluster,
                          cluster_columns = cluster, ...) {
    #' Heatmap of the consensus profiles; `cluster_rows` and `cluster_columns` override
    #' `cluster` for the features and the samples (`cluster_columns` may also be a
    #' clustering function), and `...` sets how the samples are arranged.
    Heatmap(
        mat,
        col = value_col_fun,
        show_heatmap_legend = FALSE,
        na_col = "grey80",
        show_row_names = FALSE,
        show_column_names = FALSE,
        cluster_rows = cluster_rows,
        cluster_columns = cluster_columns,
        clustering_distance_rows = na_safe_dist,
        clustering_distance_columns = na_safe_dist,
        row_dend_width = unit(12, "mm"),
        column_dend_height = unit(12, "mm"),
        column_title_gp = gpar(fontsize = FONT_SLICE),
        height = BODY_HEIGHT,
        use_raster = TRUE,
        raster_quality = RASTER_QUALITY,
        top_annotation = sample_annotation(show_names),
        right_annotation = feature_annotation,
        ...
    )
}

sample_order <- order(
    metadata$Metadata_Biology_PatientTumor, metadata$Metadata_Experiment_Treatment,
    metadata$Metadata_Experiment_Dose
)
# In the panel only the first heatmap names the sample annotations; on the pages of the
# individual plots every heatmap does.
make_heatmaps <- function(all_names) {
    list(
        `Clustered by tumor type` = draw_profiles(
            show_names = TRUE,
            column_split = factor(metadata$Metadata_Biology_TumorType, levels = names(tumor_type_palette)),
            cluster_column_slices = FALSE, column_gap = unit(1.5, "mm")
        ),
        `Clustered by drug` = draw_profiles(
            show_names = all_names, column_split = metadata$Metadata_Experiment_Treatment,
            cluster_column_slices = FALSE, column_title_rot = 90, column_gap = unit(0.8, "mm")
        ),
        Unclustered = draw_profiles(
            show_names = all_names, cluster = FALSE, column_order = sample_order,
            row_order = order(feature_columns)
        )
    )
}
heatmaps <- make_heatmaps(all_names = FALSE)

# one row of legends under the heatmaps
legend_list <- list(
    do.call(Legend, c(
        list(col_fun = value_col_fun, legend_height = unit(30, "mm")),
        legend_param("Normalized\nfeature value")
    )),
    annotation_legend("Treatment", metadata$Metadata_Experiment_Treatment, top_colors$Treatment, ncol = 3),
    annotation_legend("Dose", metadata$dose_label, top_colors$Dose),
    annotation_legend("Patient", metadata$patient_label, top_colors$Patient, ncol = 2),
    annotation_legend("Tumor type", metadata$Metadata_Biology_TumorType, top_colors$`Tumor type`),
    annotation_legend("Compartment", feature_annotations$compartment, right_colors$Compartment),
    annotation_legend("Feature type", feature_annotations$feature_type, right_colors$`Feature type`),
    annotation_legend("Channel", feature_annotations$channel, right_colors$Channel)
)
pack_legends <- function(...) {
    do.call(packLegend, c(legend_list, list(direction = "horizontal", column_gap = unit(8, "mm"), ...)))
}
legends <- pack_legends()

draw_title <- function(title, tag) {
    #' The title of one heatmap, with its panel identifier at the left.
    grid.text(title, gp = gpar(fontsize = FONT_TITLE, fontface = "bold"))
    grid.text(tag, x = unit(0, "npc"), just = "left", gp = gpar(fontsize = TAG_SIZE, fontface = "bold"))
}

# patients ordered by tumor type, then name; each patient is a slice of its own
patient_levels <- unname(patient_labels[order(
    match(patient_tumor_types[patients], names(tumor_type_palette)), patients
)])
patient_split <- factor(metadata$patient_label, levels = patient_levels)
# gaps between slices: wider where the tumor type changes
slice_tumor_types <- patient_tumor_types[names(patient_labels)[match(patient_levels, patient_labels)]]
slice_tumor_types <- slice_tumor_types[patient_levels %in% metadata$patient_label]
patient_gaps <- unit(ifelse(head(slice_tumor_types, -1) != tail(slice_tumor_types, -1), 4, 0.8), "mm")

# a unique name per sample, so the clustering of a slice can find each sample's drug
sample_ids <- paste0("sample_", seq_len(ncol(mat)))
colnames(mat) <- sample_ids
sample_treatment <- setNames(metadata$Metadata_Experiment_Treatment, sample_ids)
cluster_within_treatment <- function(m) {
    #' Clusters the drugs of one patient on their means, keeping each drug's samples
    #' together. ComplexHeatmap passes the slice with the samples as rows.
    cluster_within_group(t(m), sample_treatment[rownames(m)])
}

draw_patient_drug <- function(cluster_features, show_names, ...) {
    #' Samples clustered by patient and drug; features clustered or in name order.
    draw_profiles(
        show_names = show_names, cluster_rows = cluster_features,
        cluster_columns = cluster_within_treatment, column_split = patient_split,
        cluster_column_slices = FALSE, column_title_rot = 90, column_gap = patient_gaps, ...
    )
}
# names of the sample annotations: as in make_heatmaps
make_patient_heatmaps <- function(all_names) {
    list(
        `Clustered by patient and drug` = draw_patient_drug(cluster_features = TRUE, show_names = TRUE),
        `Clustered by patient and drug, features unclustered` = draw_patient_drug(
            cluster_features = FALSE, show_names = all_names, row_order = order(feature_columns)
        )
    )
}
patient_heatmaps <- make_patient_heatmaps(all_names = FALSE)

# The heatmaps have equal bodies but different headers (drug names are tall, the
# unclustered one has no dendrogram), so each gets a viewport of its own height, aligned
# at the bottom: the bodies then line up.
drawn_heights <- function(heatmaps) {
    pdf(NULL, width = PAGE_WIDTH, height = PAGE_WIDTH)
    on.exit(dev.off())
    lapply(heatmaps, function(ht) convertHeight(ComplexHeatmap:::height(draw(ht)), "inches", valueOnly = TRUE))
}
heights <- drawn_heights(heatmaps)
patient_heights <- drawn_heights(patient_heatmaps)
# a little room around the tallest heatmap of each row
row_heights <- c(max(unlist(heights)), max(unlist(patient_heights))) + 0.2
ROW_GAP <- 0.3
page_height <- 2 * TITLE_HEIGHT + sum(row_heights) + ROW_GAP + LEGEND_HEIGHT

draw_heatmap_row <- function(heatmaps, heights, tags, widths, title_row) {
    #' One row of heatmaps: their titles in row `title_row` of the page, the heatmaps below.
    pushViewport(viewport(
        layout.pos.row = title_row + 0:1,
        layout = grid.layout(
            nrow = 2, ncol = length(heatmaps), widths = unit(widths, "null"),
            heights = unit(c(TITLE_HEIGHT, 1), c("inches", "null"))
        )
    ))
    for (i in seq_along(heatmaps)) {
        pushViewport(viewport(layout.pos.row = 1, layout.pos.col = i))
        draw_title(names(heatmaps)[i], tags[i])
        popViewport()
        pushViewport(viewport(layout.pos.row = 2, layout.pos.col = i))
        pushViewport(viewport(y = 0, just = "bottom", height = unit(heights[[i]], "inches")))
        draw(heatmaps[[i]], newpage = FALSE)
        popViewport(2)
    }
    popViewport()
}

# the first heatmap of a row also holds the names of the sample annotations
column_widths <- c(1.12, 1, 1)
patient_column_widths <- c(1.08, 1)
pdf(heatmap_panel_path, width = PAGE_WIDTH, height = page_height)
pushViewport(viewport(layout = grid.layout(
    nrow = 6, ncol = 1,
    heights = unit(
        c(TITLE_HEIGHT, row_heights[1], ROW_GAP, TITLE_HEIGHT, row_heights[2], LEGEND_HEIGHT), "inches"
    )
)))
draw_heatmap_row(heatmaps, heights, TAGS[1:3], column_widths, title_row = 1)
draw_heatmap_row(patient_heatmaps, patient_heights, TAGS[4:5], patient_column_widths, title_row = 4)
pushViewport(viewport(layout.pos.row = 6))
draw(legends)
popViewport(2)
invisible(dev.off())

# Individual plots: one heatmap per page, without its letter, with the legends wrapped to the page width
individual_heatmaps <- make_heatmaps(all_names = TRUE)
individual_heights <- drawn_heights(individual_heatmaps)
page_widths <- PAGE_WIDTH * column_widths / sum(column_widths)
draw_individual_page <- function(i, page_legends, legend_height) {
    # evaluated now: the page is drawn after the loop has moved on
    force(i)
    force(page_legends)
    force(legend_height)
    function() {
        pushViewport(viewport(layout = grid.layout(
            nrow = 3, ncol = 1,
            heights = unit(c(TITLE_HEIGHT, individual_heights[[i]], legend_height), "inches")
        )))
        pushViewport(viewport(layout.pos.row = 1))
        draw_title(names(individual_heatmaps)[i], "")
        popViewport()
        pushViewport(viewport(layout.pos.row = 2))
        draw(individual_heatmaps[[i]], newpage = FALSE)
        popViewport()
        pushViewport(viewport(layout.pos.row = 3))
        draw(page_legends)
        popViewport(2)
    }
}
pages <- list()
page_heights <- numeric(0)
for (i in seq_along(individual_heatmaps)) {
    page_legends <- pack_legends(max_width = unit(page_widths[i] - 0.4, "inches"), row_gap = unit(5, "mm"))
    legend_height <- convertHeight(ComplexHeatmap:::height(page_legends), "inches", valueOnly = TRUE) + 0.3
    pages[[i]] <- draw_individual_page(i, page_legends, legend_height)
    page_heights[i] <- TITLE_HEIGHT + individual_heights[[i]] + legend_height + 0.2
}


# Individual plots, continued: the two heatmaps by patient after the first three, each on a page
# of its own, with the legends wrapped to the page width
PATIENT_PAGE_WIDTH <- 16
individual_patient_heatmaps <- make_patient_heatmaps(all_names = TRUE)
individual_patient_heights <- drawn_heights(individual_patient_heatmaps)
patient_legends <- pack_legends(max_width = unit(PATIENT_PAGE_WIDTH - 0.4, "inches"), row_gap = unit(5, "mm"))
patient_legend_height <- convertHeight(
    ComplexHeatmap:::height(patient_legends), "inches", valueOnly = TRUE
) + 0.3
draw_patient_page <- function(i) {
    # evaluated now: the page is drawn after the loop has moved on
    force(i)
    function() {
        pushViewport(viewport(layout = grid.layout(
            nrow = 3, ncol = 1,
            heights = unit(c(TITLE_HEIGHT, individual_patient_heights[[i]], patient_legend_height), "inches")
        )))
        pushViewport(viewport(layout.pos.row = 1))
        draw_title(names(individual_patient_heatmaps)[i], "")
        popViewport()
        pushViewport(viewport(layout.pos.row = 2))
        draw(individual_patient_heatmaps[[i]], newpage = FALSE)
        popViewport()
        pushViewport(viewport(layout.pos.row = 3))
        draw(patient_legends)
        popViewport(2)
    }
}
save_plots_pdf(
    c(pages, lapply(seq_along(individual_patient_heatmaps), draw_patient_page)),
    individual_plots_path,
    width = c(page_widths, rep(PATIENT_PAGE_WIDTH, length(individual_patient_heatmaps))),
    height = c(page_heights, TITLE_HEIGHT + unlist(individual_patient_heights) + patient_legend_height + 0.2)
)
