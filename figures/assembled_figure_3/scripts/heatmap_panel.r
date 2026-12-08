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
heatmap_panel_path <- file.path(figures_dir, "heatmap_panel.pdf")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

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

df <- arrow::read_parquet(consensus_path)
# NF0037_T1_CQ1 is a separate analysis; samples without a treatment are an incomplete
# metadata join, not a condition (both as in 19.plot_profile_heatmaps.r)
df <- df[df$Metadata_Biology_PatientTumor != "NF0037_T1_CQ1" & !is.na(df$Metadata_Experiment_Treatment), ]
metadata_columns <- grep("^Metadata_", colnames(df), value = TRUE)
feature_columns <- setdiff(colnames(df), metadata_columns)
feature_columns <- feature_columns[!vapply(df[feature_columns], function(x) all(is.na(x)), logical(1))]
df <- df[stats::complete.cases(df[, feature_columns]), ]

metadata <- df[, metadata_columns]
metadata$Metadata_Biology_TumorType <- tumor_type_lookup[metadata$Metadata_Biology_PatientTumor]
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
patient_labels <- setNames(paste0(patients, " (", tumor_type_lookup[patients], ")"), patients)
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

# legends are drawn once for all three heatmaps (see Save)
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
    annotation_name_side = "bottom",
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

draw_profiles <- function(show_names = FALSE, cluster = TRUE, ...) {
    #' Heatmap of the consensus profiles; `...` sets how the samples are arranged.
    Heatmap(
        mat,
        col = value_col_fun,
        show_heatmap_legend = FALSE,
        na_col = "grey80",
        show_row_names = FALSE,
        show_column_names = FALSE,
        cluster_rows = cluster,
        cluster_columns = cluster,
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
heatmaps <- list(
    `Clustered by tumor type` = draw_profiles(
        show_names = TRUE,
        column_split = factor(metadata$Metadata_Biology_TumorType, levels = names(tumor_type_palette)),
        cluster_column_slices = FALSE, column_gap = unit(1.5, "mm")
    ),
    `Clustered by drug` = draw_profiles(
        column_split = metadata$Metadata_Experiment_Treatment,
        cluster_column_slices = FALSE, column_title_rot = 90, column_gap = unit(0.8, "mm")
    ),
    Unclustered = draw_profiles(
        cluster = FALSE, column_order = sample_order, row_order = order(feature_columns)
    )
)

# one row of legends under the heatmaps
legends <- packLegend(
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
    annotation_legend("Channel", feature_annotations$channel, right_colors$Channel),
    direction = "horizontal", column_gap = unit(8, "mm")
)

# The heatmaps have equal bodies but different headers (drug names are tall, the
# unclustered one has no dendrogram), so each gets a viewport of its own height, aligned
# at the bottom: the bodies then line up.
pdf(NULL, width = PAGE_WIDTH, height = PAGE_WIDTH)
drawn <- lapply(heatmaps, draw)
heights <- lapply(drawn, function(ht) convertHeight(ComplexHeatmap:::height(ht), "inches", valueOnly = TRUE))
invisible(dev.off())
# a little room around the tallest heatmap
page_height <- TITLE_HEIGHT + max(unlist(heights)) + 0.2 + LEGEND_HEIGHT

# the first heatmap also holds the names of the sample annotations
column_widths <- c(1.12, 1, 1)
pdf(heatmap_panel_path, width = PAGE_WIDTH, height = page_height)
pushViewport(viewport(layout = grid.layout(
    nrow = 3, ncol = 3, widths = unit(column_widths, "null"),
    heights = unit(c(TITLE_HEIGHT, 1, LEGEND_HEIGHT), c("inches", "null", "inches"))
)))
for (i in seq_along(heatmaps)) {
    pushViewport(viewport(layout.pos.row = 1, layout.pos.col = i))
    grid.text(names(heatmaps)[i], gp = gpar(fontsize = FONT_TITLE, fontface = "bold"))
    popViewport()
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = i))
    pushViewport(viewport(y = 0, just = "bottom", height = unit(heights[[i]], "inches")))
    draw(heatmaps[[i]], newpage = FALSE)
    popViewport(2)
}
pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 1:3))
draw(legends)
popViewport(2)
invisible(dev.off())
