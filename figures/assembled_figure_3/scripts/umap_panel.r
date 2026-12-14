packages <- c("ggplot2", "dplyr", "arrow", "patchwork")
for (pkg in packages) {
    suppressPackageStartupMessages(
        suppressWarnings(
            library(pkg, character.only = TRUE)
        )
    )
}

# the git root, from git itself, so a linked worktree (where .git is a file) works too
root_dir <- suppressWarnings(system("git rev-parse --show-toplevel", intern = TRUE))
if (length(root_dir) != 1 || !dir.exists(root_dir)) {
    stop("No Git root directory found.")
}
source(file.path(root_dir, "utils", "r_plot_themes.r"))
source(file.path(root_dir, "utils", "r_plot_funcs.r"))

module_dir <- file.path(root_dir, "figures", "assembled_figure_3")
all_umap_path <- file.path(root_dir, "1.EDA", "results", "umap", "3D_scfs_umap.parquet")
dmso_umap_path <- file.path(module_dir, "results", "dmso_umap.parquet")
figures_dir <- file.path(module_dir, "figures")
# the two panels, and their plots one per page: read by assembled_figure_3.ipynb, which deletes
# them once they are in the figure and in the pages of the individual plots
panels_dir <- file.path(figures_dir, "panels")
dmso_panel_path <- file.path(panels_dir, "umap_dmso_panel.pdf")
dmso_plots_path <- file.path(panels_dir, "umap_dmso_panel_plots.pdf")
all_panel_path <- file.path(panels_dir, "umap_all_panel.pdf")
all_plots_path <- file.path(panels_dir, "umap_all_panel_plots.pdf")
dir.create(panels_dir, recursive = TRUE, showWarnings = FALSE)

SEED <- 0
BASE_SIZE <- 18
# points are drawn as an image at this resolution; text and axes stay vector
RASTER_DPI <- 600
PAGE_WIDTH <- 16
PAGE_HEIGHT <- 16
# Panel identifiers of this panel's plots, and their size on this page: 26 pt prints as 18 pt
# once the panel is scaled to its place in Figure 3 (page width 16 in, figure width about 11 in).
DMSO_TAGS <- LETTERS[5:7]
ALL_TAGS <- LETTERS[19:21]
TAG_SIZE <- 26

set.seed(SEED)
load_umap <- function(path) {
    #' One embedding, in random drawing order, so that no patient or tumor type covers the others.
    (
        arrow::read_parquet(
            path,
            col_select = c("Metadata_Biology_PatientTumor", "Metadata_Biology_TumorType", "UMAP1", "UMAP2")
        )
        # cells without a tumor type have an incomplete metadata join (no well or treatment)
        %>% filter(!is.na(Metadata_Biology_TumorType))
        # TEMPORARY: patients left out of Figure 3 for now; remove to restore them
        %>% filter(!Metadata_Biology_PatientTumor %in% c("SARCO219_T2"))
        %>% mutate(
            patient = factor(Metadata_Biology_PatientTumor, levels = names(patient_palette)),
            tumor_type = factor(Metadata_Biology_TumorType, levels = names(tumor_type_palette))
        )
        %>% slice_sample(prop = 1)
    )
}
all_cells <- load_umap(all_umap_path)
dmso_cells <- load_umap(dmso_umap_path)

plot_umap <- function(cells, color_by, palette, color_title, cells_title, features_note, point_size) {
    (
        ggplot(cells, aes(x = UMAP1, y = UMAP2, colour = .data[[color_by]]))
        + ggrastr::rasterise(geom_point(size = point_size, alpha = 0.6, stroke = 0), dpi = RASTER_DPI)
        + scale_colour_manual(values = palette, name = color_title)
        + guides(colour = guide_legend(override.aes = list(size = 5, alpha = 1), nrow = 3))
        + labs(
            x = "UMAP 1", y = "UMAP 2",
            title = paste0(cells_title, ", by ", tolower(color_title)),
            subtitle = paste0(format(nrow(cells), big.mark = ","), " cells, ", features_note)
        )
        + theme_manuscript(base_size = BASE_SIZE)
        # the scale of a UMAP has no meaning
        + theme(
            plot.subtitle = element_text(size = BASE_SIZE - 3),
            aspect.ratio = 1, panel.grid = element_blank(),
            axis.text = element_blank(), axis.ticks = element_blank()
        )
    )
}
umap_pair <- function(cells, cells_title, features_note, point_size) {
    list(
        plot_umap(cells, "tumor_type", tumor_type_palette, "Tumor type", cells_title, features_note, point_size),
        plot_umap(cells, "patient", patient_palette, "Patient", cells_title, features_note, point_size)
    )
}
plot_umap_by_tumor_type <- function(cells, cells_title, features_note, point_size) {
    #' One facet per tumor type, its cells coloured by patient over the cells of all other tumor types in grey.
    n_patients <- cells %>% distinct(patient, tumor_type) %>% count(tumor_type)
    facet_labels <- setNames(
        sprintf("%s (%d patient%s)", n_patients$tumor_type, n_patients$n, ifelse(n_patients$n == 1, "", "s")),
        n_patients$tumor_type
    )
    (
        ggplot(cells, aes(x = UMAP1, y = UMAP2))
        # without the tumor type, every cell is drawn in every facet
        + ggrastr::rasterise(
            geom_point(data = select(cells, -tumor_type), colour = "grey92", size = point_size, stroke = 0),
            dpi = RASTER_DPI
        )
        + ggrastr::rasterise(
            # larger and more opaque than the grey, so the paler patient colours stand out
            geom_point(aes(colour = patient), size = 1.5 * point_size, alpha = 0.8, stroke = 0),
            dpi = RASTER_DPI
        )
        + facet_wrap(vars(tumor_type), nrow = 1, labeller = as_labeller(facet_labels))
        + scale_colour_manual(values = patient_palette, name = "Patient")
        + guides(colour = guide_legend(override.aes = list(size = 5, alpha = 1), nrow = 3))
        + labs(
            x = "UMAP 1", y = "UMAP 2",
            title = paste0(cells_title, ", by patient within each tumor type"),
            subtitle = paste0(
                format(nrow(cells), big.mark = ","), " cells, ", features_note,
                "; grey: the cells of the other tumor types"
            )
        )
        + theme_manuscript(base_size = BASE_SIZE)
        # the scale of a UMAP has no meaning
        + theme(
            plot.subtitle = element_text(size = BASE_SIZE - 3),
            aspect.ratio = 1, panel.grid = element_blank(),
            axis.text = element_blank(), axis.ticks = element_blank()
        )
    )
}
umap_plots <- function(cells, cells_title, features_note, point_sizes, tags) {
    #' The plots of one embedding: by tumor type, by patient, and one facet per tumor type.
    Map(
        add_panel_tag,
        c(
            umap_pair(cells, cells_title, features_note, point_size = point_sizes[1]),
            list(plot_umap_by_tumor_type(cells, cells_title, features_note, point_size = point_sizes[2]))
        ),
        tags, TAG_SIZE
    )
}
dmso_umaps <- umap_plots(dmso_cells, "DMSO only", "before normalization", c(1.2, 0.8), DMSO_TAGS)
all_umaps <- umap_plots(
    all_cells, "All treatments", "normalized to each patient's DMSO", c(0.6, 0.4), ALL_TAGS
)

save_umap_panel <- function(umaps, panel_path, plots_path) {
    #' The panel, and every plot of it on a page of its own.
    umap_panel <- (
        # the two UMAPs side by side, above the one split by tumor type
        wrap_plots(umaps, design = "AB\nCC", heights = c(2, 1), guides = "collect")
        & theme(legend.position = "bottom")
    )
    save_plots_pdf(list(umap_panel), panel_path, width = PAGE_WIDTH, height = PAGE_HEIGHT)
    # without its letter, with its legend in one column at the right
    save_plots_pdf(
        lapply(umaps, function(p) {
            (
                p
                + labs(tag = NULL)
                + guides(colour = guide_legend(override.aes = list(size = 5, alpha = 1), ncol = 1))
                + theme(legend.position = "right")
            )
        }),
        plots_path,
        width = c(9, 10, 17), height = c(7.5, 7.5, 5.5)
    )
}
save_umap_panel(dmso_umaps, dmso_panel_path, dmso_plots_path)
save_umap_panel(all_umaps, all_panel_path, all_plots_path)
