# Coding-agents guidance (co-developer)
You are responsible for reading, reviewing, and pointing out any issues in the code provided.

Do not suggest reintroducing code that has been deliberately deleted — treat deletions in the diff/history as final, not as omissions to restore.

Provide feedback on the code, including potential improvements, best practices, and any errors you notice.

## Python
- Code must be linted and formatted according to PEP 8 standards.
- Use `pathlib.Path` to define file paths instead of string concatenation or `os`.
- Paths should be defined relative to the project's Git root directory, as returned by `init_notebook()` in `notebook_init_utils.py`.
- Paths should be defined at the top of the notebook/script, not in the middle of the code.

## Data and figures
- All results, intermediate files, data, etc. should be saved as parquet files, not any other format.
- Figures should be saved as multi-page `.pdf` only, with `dpi=600`.

## Image crops and montages

### Single-cell crops: outlined cell on a dimmed background
- Show one z slice through the centre of the nucleus, not a max projection.
- Centre a square window on the cell's bounding box. Use one pixel size for every crop in a figure, and zero-pad at image edges.
- Contrast-stretch each channel per crop: black point at the 25th percentile of the non-zero pixels in the crop, white point at the 99.5th percentile inside the cell mask.
- Blend the channels additively. Stain colours (RGB, 0-1): DNA `(0.0, 0.65, 0.84)`, ER `(0.0, 0.65, 0.32)`, AGP `(0.8, 0.0, 0.8)`, Mito `(0.84, 0.1, 0.11)`. Take the stain-to-wavelength mapping from `config/channel_mapping.toml`.
- Dim everything outside the cell mask to 40% brightness. Do not black it out.
- Draw a 1 px white outline on the inner boundary of the mask, after dimming.
- Select cells by a stated, reproducible rule, never by hand. Default: closest to the group's mean feature profile that passes the checks, with no two examples of a class from the same image.
- Skip cells whose largest mask piece holds < 97% of the mask, whose solidity is < 0.8, whose nucleus covers < 15% of the mask, or whose median nuclear DNA intensity is < 3x the median outside all cells.

### Montage layout
- Put the montage at the bottom of an assembled figure, across the full width.
- Show correct and incorrect predictions: one column per class, correct rows above incorrect rows, with a wider gap between them.
- Order columns from the most to the least accurate class, and give the test accuracy in each column header.
- Give every crop a 10 µm scale bar at the bottom right.
- Label treatment, dose and sample ID in small white text at the top left. Label wrong predictions at the bottom left, in bold black on yellow (`#FFD92F`), on two lines ("Predicted:" then the class) so the label stays clear of the scale bar.
- Add one stain colour legend below the montage.
- State in the figure legend: the selection rule and quality filters, that surroundings are dimmed, and that brightness cannot be compared between crops.

### Using microfilm (`microfilm.microplot`)
- Pass `microshow` a `(channels, y, x)` array that is already stretched to 0-1 and dimmed outside the mask, with `rescale_type="limits"` and `limits=[[0, 1]] * n_channels`.
- Set `proj_type="sum"` for additive blending (the default is `"max"`), and pass the stain colours as black-to-colour matplotlib colormaps through `cmap_objects`.
- Scale bar: `unit="um"`, `scalebar_size_in_units=10`, `scalebar_location="lower right"`, `scalebar_color="white"`. Read `scalebar_unit_per_pix` from `Metadata_Microscopy_XResolutionUm`; do not hard-code it.
- Text: `label_location="upper left"`, `label_color="white"`.
- Assemble with `Micropanel(rows, cols)` and `add_element(pos=[row, col], microim=...)`. Add the outline afterwards with `panel.ax[row, col].imshow(...)` (white RGBA, alpha = boundary mask), because `add_element` does not copy artists drawn on the original axes.
- Save with `panel.savefig(path, dpi=600, bbox_inches="tight")` to `.pdf`.

## R / ggplot2
Preferred style: each layer indented on its own line, with the `+` operator at the start of the line.
```R
plot_name <- (
    ggplot(data, aes(x = x_variable, y = y_variable))
    + geom_point()
)
```

## Notebook/script pairing
Every analysis step exists as both a Jupyter notebook (`notebooks/`) and a mirrored plain-text script (`scripts/`, `.py` or `.r`) with the same base name. Keep both in sync — changes to one should be reflected in the other.

## File naming and ordering
Analysis files are numbered by pipeline order (`0.`, `1.`, `2.`, ...), not alphabetically. A new analysis step gets the next unused integer prefix, and calculation steps are typically followed by a corresponding plotting step (e.g. `N.calculate_x.py` / `N+1.plot_x.r`).

## Code
Never print the full path of a file or directory, as this can expose sensitive information about the system's file structure.
