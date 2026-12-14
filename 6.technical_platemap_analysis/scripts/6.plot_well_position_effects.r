list_of_packages <- c("ggplot2", "dplyr", "tidyr", "arrow")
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
module_dir <- file.path(root_dir, "6.technical_platemap_analysis")
source(file.path(root_dir, "utils", "r_plot_themes.r"))
source(file.path(root_dir, "utils", "r_plot_funcs.r"))

PROFILE_SET <- Sys.getenv("TREATMENT_MODEL_PROFILE_SET", "zedprofiler_sc_3D")
results_dir <- file.path(module_dir, "results", PROFILE_SET)
figures_dir <- file.path(module_dir, "figures", PROFILE_SET)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

stratum_variation_path <- file.path(results_dir, "stratum_variation.parquet")
by_patient_path <- file.path(results_dir, "variation_by_patient.parquet")
by_treatment_path <- file.path(results_dir, "variation_by_treatment.parquet")
output_pdf_path <- file.path(figures_dir, "well_position_effects.pdf")

base_size <- 18

stratum_df <- read_parquet(stratum_variation_path)
# only used to order the heatmap by median well-to-well variance
by_patient_df <- read_parquet(by_patient_path)
by_treatment_df <- read_parquet(by_treatment_path)

heatmap_plot <- (
    ggplot(
        stratum_df %>%
            mutate(
                Metadata_Biology_PatientTumor = factor(
                    Metadata_Biology_PatientTumor,
                    levels = by_patient_df$Metadata_Biology_PatientTumor
                ),
                Metadata_treatment_dose = factor(
                    Metadata_treatment_dose,
                    levels = rev(by_treatment_df$Metadata_treatment_dose)
                )
            ),
        aes(x = Metadata_Biology_PatientTumor, y = Metadata_treatment_dose, fill = pmax(well_var_share, 0))
    )
    + geom_tile(colour = "white")
    # colours capped at the 95th percentile so a few extreme strata do not wash out the rest
    + scale_fill_viridis_c(
        trans = "sqrt",
        labels = scales::percent,
        limits = c(0, quantile(stratum_df$well_var_share, 0.95)),
        oob = scales::squish,
        name = "Well-to-well\nvariance\n(capped at 95th pct)"
    )
    + labs(x = NULL, y = NULL, title = "Well-to-well variance per patient x treatment + dose\n(not adjusted for position)")
    + theme_manuscript(base_size = base_size, x_text = "angled")
)
heatmap_plot

save_plots_pdf(list(heatmap_plot), output_pdf_path, width = 14, height = 14)
