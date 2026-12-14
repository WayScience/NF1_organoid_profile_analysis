list_of_packages <- c("dplyr", "stringr", "ggplot2", "platetools", "arrow", "RColorBrewer")
for (package in list_of_packages) {
    suppressPackageStartupMessages(
        suppressWarnings(
            library(
                package,
                character.only = TRUE,
                quietly = TRUE,
                warn.conflicts = FALSE
            )
        )
    )
}

# Get the current working directory and find Git root
find_git_root <- function() {
    # Get current working directory
    cwd <- getwd()

    # Check if current directory has .git
    if (dir.exists(file.path(cwd, ".git"))) {
        return(cwd)
    }

    # If not, search parent directories
    current_path <- cwd
    while (dirname(current_path) != current_path) {  # While not at root
        parent_path <- dirname(current_path)
        if (dir.exists(file.path(parent_path, ".git"))) {
            return(parent_path)
        }
        current_path <- parent_path
    }

    # If no Git root found, stop with error
    stop("No Git root directory found.")
}

# Find the Git root directory
root_dir <- find_git_root()
source(file.path(root_dir, "utils", "r_plot_funcs.r"))
source(file.path(root_dir, "utils", "r_plot_themes.r"))

figures_path <- file.path(root_dir, "6.technical_platemap_analysis/figures/counts_per_well")
if (!dir.exists(figures_path)) {
  dir.create(figures_path, recursive = TRUE)
}

profiles_2D_dir <- file.path(root_dir, "data/profiles_2D/all_patients")
profiles_3D_dir <- file.path(root_dir, "data/profiles_3D/all_patients/0.normalized_profiles")
sc_path_3d <- file.path(profiles_3D_dir, "sc_norm_norm_profile.parquet")
organoid_path_3d <- file.path(profiles_3D_dir, "organoid_norm_norm_profile.parquet")

slice_specs <- list(
    list(dir_name = "max_projection", title_label = "2D MIP"),
    list(dir_name = "middle_slice", title_label = "2D Middle Slice"),
    list(dir_name = "middle_n_slice", title_label = "2D Middle N Slice")
)

# NF0037_T1_CQ1 is a separate analysis and is excluded everywhere in this EDA
# (matches 1.EDA/scripts/2.generate_pca.py).
exclude_patient <- "NF0037_T1_CQ1"

# Each object type is saved to its own PDFs.
object_specs <- list(
    sc = list(title_label = "Single Cells per FOV", legend_label = "Single cells", file_prefix = "Single_cell"),
    organoid = list(title_label = "Organoids per FOV", legend_label = "Organoids", file_prefix = "Organoid")
)

# platetools::raw_map expects well IDs like "A01" (zero-padded column number);
# the profiles store wells as "A1" (matches platemap_figure.r).
add_leading_zero <- function(well) {
    str_replace(well, "([A-Za-z])([1-9])$", "\\10\\2")
}

# Unique patient x well x FOV rows of one profile. FOV IDs are "C2-1" in 2D and
# "C2_1" in 3D.
read_well_fovs <- function(path, patient_col, well_col, well_fov_col) {
    arrow::read_parquet(path, col_select = all_of(c(patient_col, well_col, well_fov_col))) %>%
        transmute(
            patient = .data[[patient_col]],
            well = .data[[well_col]],
            well_fov = str_replace(.data[[well_fov_col]], "-(?=\\d+$)", "_")
        ) %>%
        filter(patient != exclude_patient, !is.na(well)) %>%
        distinct()
}

# Objects per FOV in each well, drawn as a 96-well platemap. Each row of df is
# one object (single cell or organoid). Counts and FOVs are both summed over the
# patients in df. object_type labels the fill key (e.g. "Single cells"), so the
# legend is still clear if this panel is viewed on its own.
plot_count_platemap <- function(df, well_col, patient_col, title, object_type) {
    object_counts <- df %>%
        transmute(patient = .data[[patient_col]], well = .data[[well_col]]) %>%
        filter(!is.na(well)) %>%
        count(patient, well, name = "n_objects")

    wells_without_fovs <- anti_join(object_counts, fovs_per_well, by = c("patient", "well"))
    if (nrow(wells_without_fovs) > 0) {
        stop(nrow(wells_without_fovs), " well(s) have objects but no FOV count: ", title)
    }

    well_counts <- fovs_per_well %>%
        filter(patient %in% object_counts$patient) %>%
        left_join(object_counts, by = c("patient", "well")) %>%
        mutate(.well = add_leading_zero(well)) %>%
        group_by(.well) %>%
        summarise(
            objects_per_fov = sum(n_objects, na.rm = TRUE) / sum(n_fovs),
            .groups = "drop"
        )

    (
        raw_map(data = well_counts$objects_per_fov, well = well_counts$.well, plate = 96)
        + ggtitle(title)
        + labs(fill = paste0(object_type, "\nper FOV"))
        + scale_fill_viridis_c(option = "A")
        + theme_manuscript(base_size = 10)
        + theme(axis.text = element_text(size = 8))
    )
}

# Read one object type's profile and add its platemaps to count_plots (all
# patients pooled) and count_plots_per_patient (one plate per patient).
add_count_pages <- function(path, object_name, well_col, patient_col, page_key, title_prefix) {
    if (!file.exists(path)) {
        cat("Missing file, skipping:", page_key, object_name, "\n")
        return(invisible(NULL))
    }
    object_spec <- object_specs[[object_name]]
    df <- arrow::read_parquet(path, col_select = all_of(c(well_col, patient_col)))
    df <- df[df[[patient_col]] != exclude_patient, ]

    count_plots[[object_name]][[page_key]] <<- plot_count_platemap(
        df, well_col, patient_col,
        paste0(title_prefix, ": ", object_spec$title_label), object_spec$legend_label
    )
    for (patient in sort(unique(df[[patient_col]]))) {
        count_plots_per_patient[[object_name]][[paste0(page_key, "_", patient)]] <<- plot_count_platemap(
            df[df[[patient_col]] == patient, ], well_col, patient_col,
            paste0(title_prefix, " (", patient, "): ", object_spec$title_label), object_spec$legend_label
        )
    }
}

count_plots <- list(sc = list(), organoid = list())
count_plots_per_patient <- list(sc = list(), organoid = list())

well_fovs <- list()
for (slice in slice_specs) {
    organoid_path <- file.path(profiles_2D_dir, slice$dir_name, "organoid_profiles.parquet")
    if (file.exists(organoid_path)) {
        well_fovs[[slice$dir_name]] <- read_well_fovs(
            organoid_path, "Metadata_patient_tumor", "Metadata_Well", "Metadata_Well_FOV"
        )
    }
}
for (path in c(sc_path_3d, organoid_path_3d)) {
    if (file.exists(path)) {
        well_fovs[[basename(path)]] <- read_well_fovs(
            path, "Metadata_Biology_PatientTumor", "Metadata_Experiment_Well", "Metadata_Experiment_WellFOV"
        )
    }
}

fovs_per_well <- bind_rows(well_fovs) %>%
    distinct(patient, well, well_fov) %>%
    count(patient, well, name = "n_fovs")
print(table(fovs_per_well$n_fovs, dnn = "FOVs per well"))

for (slice in slice_specs) {
    for (object_name in names(object_specs)) {
        add_count_pages(
            file.path(profiles_2D_dir, slice$dir_name, paste0(object_name, "_profiles.parquet")),
            object_name, "Metadata_Well", "Metadata_patient_tumor", slice$dir_name, slice$title_label
        )
    }
}

paths_3d <- list(sc = sc_path_3d, organoid = organoid_path_3d)
for (object_name in names(object_specs)) {
    add_count_pages(
        paths_3d[[object_name]],
        object_name, "Metadata_Experiment_Well", "Metadata_Biology_PatientTumor", "3D", "3D"
    )
}

for (object_name in names(object_specs)) {
    file_prefix <- object_specs[[object_name]]$file_prefix
    save_umap_pca_plots_pdf(
        count_plots[[object_name]],
        file.path(figures_path, paste0(file_prefix, "_counts_per_well.pdf")),
        width = 7, height = 5
    )
    save_umap_pca_plots_pdf(
        count_plots_per_patient[[object_name]],
        file.path(figures_path, paste0(file_prefix, "_counts_per_well_per_patient.pdf")),
        width = 7, height = 5
    )
}
