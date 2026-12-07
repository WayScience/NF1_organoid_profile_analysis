list_of_packages <- c("ggplot2", "dplyr", "arrow")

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
source(file.path(root_dir, "utils/r_result_cache.r"))

# Caching: skip work whose outputs were built from unchanged inputs and code
CACHE_STEP <- "10.plot_sparse_cca_results"
CODE_PATH <- file.path(root_dir, "2.2d_vs_3d_analysis", "scripts", "10.plot_sparse_cca_results.r")
results_root <- file.path(root_dir, "2.2d_vs_3d_analysis", "results")
cat("Git root directory:", root_dir, "\n")

results_dir <- file.path(root_dir, "2.2d_vs_3d_analysis/results/sparse_cca")
figures_dir <- file.path(root_dir, "2.2d_vs_3d_analysis/figures/sparse_cca")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

tab20_palette_for_patients <- c(
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
    "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
    "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
    "#17becf", "#9edae5"
)

# Script 9 runs each pair twice -- 3D profiles aggregated from feature-selected
# single cells (from_fs) and from normalized single cells (from_norm) -- and
# appends the mode to the slug, so expand the pairs the same way here.
modes <- c("from_fs", "from_norm")
mode_labels <- c(from_fs = "from FS", from_norm = "from norm")
base_profile_pairs <- data.frame(
    label = c(
        "Organoid - Handcrafted",
        "Organoid - Deep Learning (SAM-Med3D)",
        "Single-cell - Handcrafted",
        "Single-cell - Deep Learning (SAM-Med3D)",
        "Single-cell - Nucleocentric DL (SAM-Med3D)",
        "Single-cell - Nucleocentric DL (MorphEM)"
    ),
    slug = c(
        "organoid_handcrafted",
        "organoid_sammed",
        "sc_handcrafted",
        "sc_sammed",
        "sc_sammed_nucleocentric",
        "sc_nucleocentric_morphem"
    ),
    stringsAsFactors = FALSE
)

profile_pairs <- do.call(rbind, lapply(modes, function(m) {
    data.frame(
        label = paste0(base_profile_pairs$label, " (", mode_labels[[m]], ")"),
        slug = paste0(base_profile_pairs$slug, "_", m),
        stringsAsFactors = FALSE
    )
}))

plot_pair <- function(label, slug, results_dir, figures_dir) {
    canonical_scores <- arrow::read_parquet(file.path(results_dir, paste0(slug, "_canonical_scores.parquet")))
    cor_summary <- arrow::read_parquet(file.path(results_dir, paste0(slug, "_canonical_correlations.parquet")))

    r_val <- round(cor_summary$canonical_correlation[1], 2)
    subtitle <- paste0("r = ", r_val)

    score_plot <- ggplot(canonical_scores, aes(x = CC1_2D, y = CC1_3D, color = Metadata_patient_tumor)) +
        geom_point(alpha = 0.7, size = 2) +
        geom_smooth(method = "lm", se = FALSE, color = "black", linetype = "dashed", linewidth = 0.5) +
        scale_color_manual(values = tab20_palette_for_patients) +
        labs(
            title = paste0("Sparse CCA: ", label),
            subtitle = subtitle,
            x = "2D canonical score",
            y = "3D canonical score",
            color = "Patient tumor"
        ) +
        theme_bw() +
        theme(text = element_text(size = 14))

    print(score_plot)
    ggsave(
        file.path(figures_dir, paste0("sparse_cca_", slug, "_score_scatter.png")),
        score_plot, width = 7, height = 6, dpi = 300, units = "in"
    )
}

for (i in seq_len(nrow(profile_pairs))) {
    slug <- profile_pairs$slug[i]
    pair_inputs <- file.path(results_dir, paste0(
        slug, c("_canonical_scores.parquet", "_canonical_correlations.parquet")
    ))
    pair_outputs <- file.path(figures_dir, paste0("sparse_cca_", slug, "_score_scatter.png"))
    if (result_cache_is_fresh(CACHE_STEP, results_root, CODE_PATH, pair_outputs, pair_inputs)) {
        cat("Using cached result:", basename(pair_outputs), "\n")
        next
    }
    plot_pair(profile_pairs$label[i], slug, results_dir, figures_dir)
    result_cache_mark_fresh(CACHE_STEP, results_root, CODE_PATH, pair_outputs, pair_inputs)
}
