# Reference figure: typical volumes of human cell types, from platelets and PBMCs to
# Schwann cells (log scale).
#
# Data: Hatton et al. 2023, "The human cell count and size distribution",
# PNAS 120(39):e2303077120, Dataset S1 (doi:10.1073/pnas.2303077120), extracted by
# extract_cell_volumes.py. Cell masses of the reference male (female for cell groups
# only in female tissues) are converted to volume
# at 1.06 g/mL (the density Hatton et al. used to convert dimensions to mass).
#
# Per cell type:
#   - small points: the Dataset S1 cell groups pooled into it (the same cell type in
#     different tissues or nerves), many share one value
#   - large point: median of these cell groups
#   - bar: lowest to highest bound of their size ranges
# Myelinating Schwann cell volumes include the myelin sheath, which Hatton et al. put
# at ~75% of the cell mass. These are literature estimates, not measurements of this
# study.

packages <- c("ggplot2", "dplyr", "arrow")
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

# --- paths (all relative to the git root) --------------------------------
figure_dir <- file.path(root_dir, "figures", "assembled_figure_4")
reference_path <- file.path(figure_dir, "results", "cell_volume_reference.parquet")
all_groups_path <- file.path(figure_dir, "results", "cell_volumes_hatton_2023.parquet")
output_dir <- file.path(figure_dir, "figures")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
figure_pdf_path <- file.path(output_dir, "cell_volume_reference.pdf")

base_size <- 18
JITTER_SEED <- 0

class_colors <- c(
    "Blood, other" = "#999999",
    "PBMC" = "#D55E00",
    "Tissue immune" = "#E69F00",
    "Stromal" = "#009E73",
    "Schwann cell" = "#0072B2"
)

reference_df <- arrow::read_parquet(reference_path)
groups_df <- arrow::read_parquet(all_groups_path) %>%
    filter(!is.na(figure_cell_type)) %>%
    select(-cell_type) %>%
    rename(cell_type = figure_cell_type, cell_class = figure_cell_class)

# order cell types by median volume, smallest at the bottom
cell_type_order <- reference_df %>% arrange(volume_um3) %>% pull(cell_type)
reference_df <- reference_df %>%
    mutate(
        cell_type = factor(cell_type, levels = cell_type_order),
        cell_class = factor(cell_class, levels = names(class_colors))
    )
groups_df <- groups_df %>%
    mutate(
        cell_type = factor(cell_type, levels = cell_type_order),
        cell_class = factor(cell_class, levels = names(class_colors))
    )

set.seed(JITTER_SEED)
volume_plot <- (
    ggplot(reference_df, aes(y = cell_type, color = cell_class))
    + geom_errorbar(
        aes(xmin = volume_low_um3, xmax = volume_high_um3),
        orientation = "y",
        width = 0.3,
        linewidth = 0.8
    )
    + geom_jitter(
        data = groups_df,
        aes(x = volume_um3),
        height = 0.15,
        width = 0,
        size = 1.5,
        alpha = 0.4
    )
    + geom_point(aes(x = volume_um3), size = 5, shape = 18)
    + geom_text(
        aes(x = volume_high_um3, label = format(round(volume_um3), big.mark = ",")),
        hjust = -0.25,
        size = base_size / 3.5,
        show.legend = FALSE
    )
    + scale_x_log10(
        breaks = 10^(0:5),
        labels = scales::label_comma(),
        expand = expansion(mult = c(0.05, 0.15))
    )
    + annotation_logticks(sides = "b")
    + scale_color_manual(values = class_colors, name = NULL, drop = FALSE)
    + labs(
        x = "Cell volume (µm³, log scale)",
        y = NULL,
        caption = paste(
            paste(
                "Data: Hatton et al. 2023, PNAS 120:e2303077120, Dataset S1;",
                "cell mass converted to volume at 1.06 g/mL."
            ),
            paste(
                "Diamond: median of the cell groups (cell type per tissue);",
                "dots: cell groups; bar: lowest to highest bound of their size ranges."
            ),
            "Myelinating Schwann cells include the myelin sheath.",
            sep = "\n"
        )
    )
    + theme_bw(base_size = base_size)
    + theme(
        legend.position = "bottom",
        panel.grid.minor = element_blank(),
        plot.caption = element_text(size = base_size * 0.55, hjust = 0)
    )
)

ggsave(
    figure_pdf_path,
    volume_plot,
    width = 12,
    height = 8,
    dpi = 600,
    device = cairo_pdf
)
