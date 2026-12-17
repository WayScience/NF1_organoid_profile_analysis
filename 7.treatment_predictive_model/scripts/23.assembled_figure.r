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

# Figure 5 is built from the MLPs of the 3D ZEDProfiler single-cell profiles
# (the default). Set TREATMENT_MODEL_PROFILE_SET / TREATMENT_MODEL_FAMILY to
# build the same figure for other models, saved in their own figures folder
FIGURE_5_PROFILE_SET <- "zedprofiler_sc_3D"
FIGURE_5_FAMILY <- "mlp"
PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", FIGURE_5_PROFILE_SET)
MODEL_FAMILY <- Sys.getenv("TREATMENT_MODEL_FAMILY", FIGURE_5_FAMILY)
is_figure_5 <- PROFILE_SET == FIGURE_5_PROFILE_SET && MODEL_FAMILY == FIGURE_5_FAMILY
results_dir <- module_path(module_dir, "model_results", PROFILE_SET, MODEL_FAMILY)
figures_dir <- if (is_figure_5) {
    module_path(module_dir, "figures")
} else {
    module_path(module_dir, "figures", PROFILE_SET, MODEL_FAMILY)
}
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

binary_pr_curve_path <- file.path(results_dir, "binary_pr_curve_points.parquet")
binary_patient_treatment_path <- file.path(results_dir, "binary_per_patient_treatment_summary.parquet")
confusion_path <- file.path(results_dir, "one_vs_dmso_target_confusion.parquet")
performance_path <- file.path(results_dir, "one_vs_dmso_performance.parquet")
# which per-patient models were trained, and why the others were not (step 10)
coverage_path <- file.path(results_dir, "one_vs_dmso_per_patient_coverage.parquet")
# single-cell crops only exist for Figure 5 itself (they need its cell
# coordinates and model predictions)
moa_crops_path <- file.path(results_dir, "one_vs_dmso_target_crops.parquet")
assembled_figure_path <- file.path(figures_dir, "assembled_ml_summary_figure.pdf")

base_size <- 24

panel_binary_pr <- plot_binary_pr_curves(
    filter(read_parquet(binary_pr_curve_path), Metadata_split == "test"),
    base_size = base_size, title = "Binary classifiers (test cells)",
    facet_cols = 1, legend_rows = 2
)

panel_crops <- if (is_figure_5) {
    plot_moa_crops(
        read_parquet(moa_crops_path), base_size = base_size,
        title = "Target vs. DMSO models: treated test cells called treated (correct) or DMSO (incorrect)"
    )
}

binary_summary_df <- read_parquet(binary_patient_treatment_path)
panel_binary_heatmap <- plot_binary_inference_heatmap(
    binary_summary_df, base_size = base_size,
    title = "Binary classifiers applied to every treatment"
)

panel_target_confusion <- plot_target_confusion(
    read_parquet(confusion_path), "all_patients", base_size = base_size,
    title = "Target models together: true vs. predicted target"
) + labs(subtitle = paste0(
    "Predicted: the target whose model gives the highest probability (DMSO if none exceeds 0.5)\n",
    "Rows add up to 1. Black outline: correct predictions"
))

# targets that fewer than this many patients have cells of are left out
min_patients_per_target <- 3
panel_patient_targets <- plot_patient_model_heatmap(
    read_parquet(performance_path), "target", "per_patient", "p_predicted", base_size = base_size,
    title = "Target models, one set per patient",
    coverage_df = read_parquet(coverage_path), min_patients = min_patients_per_target
) + labs(subtitle = paste0(
    "Share of a target's cells predicted as that target\n",
    "Targets with cells in fewer than ", min_patients_per_target, " patients are not shown\n",
    model_no_skill_notes[["p_predicted"]], "\n",
    coverage_gap_note
))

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
    tagged(panel_target_confusion, "C"),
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
    title = provenance_label(PROFILE_SET, family = MODEL_FAMILY),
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
