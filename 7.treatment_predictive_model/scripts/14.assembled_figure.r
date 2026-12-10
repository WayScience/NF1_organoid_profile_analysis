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

# Figure 5 is built from the 3D ZEDProfiler single-cell models (the default);
# set TREATMENT_MODEL_PROFILE_SET to build the same figure for another profile
# set, saved in that set's own figures folder
FIGURE_5_PROFILE_SET <- "zedprofiler_sc_3D"
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", FIGURE_5_PROFILE_SET)
results_dir <- module_path(module_dir, "model_results", PROFILE_SET)
figures_dir <- if (PROFILE_SET == FIGURE_5_PROFILE_SET) {
    module_path(module_dir, "figures")
} else {
    module_path(module_dir, "figures", PROFILE_SET)
}
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

binary_pr_curve_path <- file.path(results_dir, "binary_mlp_pr_curve_points.parquet")
binary_summary_path <- file.path(results_dir, "binary_mlp_per_patient_treatment_summary.parquet")
cross_test_path <- file.path(results_dir, "one_vs_dmso_cross_test.parquet")
performance_path <- file.path(results_dir, "one_vs_dmso_performance.parquet")
# single-cell crops only exist for the Figure 5 profile set (they need its
# cell coordinates and model predictions)
moa_crops_path <- file.path(results_dir, "one_vs_dmso_target_crops.parquet")
assembled_figure_path <- file.path(figures_dir, "assembled_ml_summary_figure.pdf")

base_size <- 24

panel_binary_pr <- plot_binary_pr_curves(
    filter(read_parquet(binary_pr_curve_path), Metadata_split == "test"),
    base_size = base_size, title = "Binary classifiers (test cells)",
    facet_cols = 1, legend_rows = 2
)

panel_crops <- if (PROFILE_SET == FIGURE_5_PROFILE_SET) {
    plot_moa_crops(
        read_parquet(moa_crops_path), base_size = base_size,
        title = "Target vs. DMSO models: treated test cells called treated (correct) or DMSO (incorrect)"
    )
}

binary_summary_df <- read_parquet(binary_summary_path)
panel_binary_heatmap <- plot_binary_inference_heatmap(
    binary_summary_df, base_size = base_size,
    title = "Binary classifiers applied to every treatment"
)

panel_cross_test <- plot_cross_test_heatmap(
    read_parquet(cross_test_path), "target", "all_patients", "p_predicted", base_size = base_size,
    title = "Target models together: share of each treatment called each target"
) + labs(subtitle = paste0(
    "Called: the target whose model gives the highest probability (DMSO if none reaches 0.5)\n",
    model_no_skill_notes[["p_predicted"]]
)) + theme(strip.text = element_text(size = base_size * 0.7, face = "bold"))

panel_patient_targets <- plot_patient_model_heatmap(
    read_parquet(performance_path), "target", "per_patient", "p_predicted", base_size = base_size,
    title = "Target models, one set per patient"
) + labs(subtitle = paste0("Share of a target's cells called that target\n", model_no_skill_notes[["p_predicted"]]))

width <- 32
height <- if (is.null(panel_crops)) 28 else 45
options(repr.plot.width = width, repr.plot.height = height)

tag_theme <- theme(plot.tag = element_text(face = "bold", size = base_size * 1.6))

# panels are lettered in order; without crops there is one panel less
tagged <- function(panel, tag) {
    wrap_elements(panel + labs(tag = tag) + tag_theme)
}

row_binary <- wrap_plots(
    tagged(panel_binary_pr, "A"),
    tagged(panel_binary_heatmap, "B"),
    nrow = 1, widths = c(1, 3.2)
)
row_targets <- wrap_plots(
    tagged(panel_cross_test, "C"),
    tagged(panel_patient_targets, "D"),
    nrow = 1, widths = c(1.5, 1)
)

rows <- list(
    wrap_elements(row_binary),
    wrap_elements(row_targets)
)
row_heights <- c(14.5, 13)
if (!is.null(panel_crops)) {
    rows <- c(rows, list(tagged(panel_crops, "E")))
    row_heights <- c(row_heights, 17.5)
}
final_plot <- wrap_plots(rows, ncol = 1, heights = row_heights) + plot_annotation(
    title = provenance_label(PROFILE_SET),
    theme = theme(plot.title = element_text(size = base_size * 1.4, face = "bold"))
)

# the figure is taller than ggsave's default 50-inch safety limit
ggsave(
    assembled_figure_path, plot = final_plot,
    width = width, height = height, dpi = 600, limitsize = FALSE
)
# display inline in Jupyter only: Rscript would print this very large
# figure to a small default device, which patchwork refuses
if (isTRUE(getOption("jupyter.in_kernel"))) {
    final_plot
}
