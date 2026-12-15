#!/usr/bin/env python
# coding: utf-8

# # Plot Mutual Information Between 2D and 3D Profiles
#
# Plot the 2D ↔ 3D mutual information computed in notebook 6b.
# 2D and 3D profiles are paired at several levels (patient/tumor × treatment × dose `group`, replicate `well`, `fov`, and matched `object`; see 6b),
# so each value describes how much information a 2D profile shares with a 3D profile at that level.
# All values are shown as the information coefficient of correlation $r_I = \sqrt{1 - 2^{-2I}}$, which runs from 0 (2D and 3D measure different things) to 1 (they measure the same thing).
#
# Unless a page says otherwise, values are corrected with the within-patient null (`PRIMARY_NULL = "patient"`): they measure what 2D and 3D share
# *beyond* telling patients apart, which both modalities do. Values use the median-imputed profiles (`PRIMARY_MISSING_DATA`).
#
# Each resolution (organoid, single-cell) gets one PDF at 600 dpi, with one plot per page:
#
# - **Whole-profile MI, one page per stage.** $r_I$ at `PRIMARY_N_COMPONENTS` PCs against pairing level, for each 3D type (2D side: `REFERENCE_PROJECTION`),
#   with the within-patient null (solid) and the global null (dashed). The gap between the two lines is the information that is patient identity.
#   Controls are drawn in grey. A comparison is plotted only where both sides have `PRIMARY_N_COMPONENTS` PCs.
# - **Every method against every other, one page per stage.** Shared information between every pair of methods, and how much of each
#   method's features the others explain (see that section below).
# - **Imputation check, one page.** $r_I$ with median imputation against $r_I$ with complete cases only, for every comparison, level and null.
#   Points on the diagonal mean imputation does not change the result.
#
# - **Per-feature MI, three pages per stage.**
#   - Violin + boxplot of each 3D feature's best-match $r_I$ with any 2D feature, for every 3D type × 2D projection,
#     with each feature overlaid as a jittered point.
#     The title reports a Kruskal–Wallis test across 3D types, using `REFERENCE_PROJECTION` as the 2D side.
#   - **Significant match:** the fraction of features whose best match in the other modality beats chance (the best match a shuffled feature finds,
#     within-patient shuffle, BH-adjusted). In both directions: 3D features matched by a 2D feature (●) and 2D features matched by a 3D feature (△).
#     This says a feature is *detectably related* to some single feature of the other modality, not that it is a duplicate:
#     with ~290 paired groups a weak match (best-match $r_I \approx 0.3$) can be significant. Unmatched features may carry information
#     the other modality lacks, or may be noise; this plot can't tell those apart. Near-duplicate features within a set each count once.
#   - **Strong match:** the same fraction, counting only features whose best-match $r_I$ (null-corrected) is at least `STRONG_MATCH_R_I`.
#     It measures how much of a feature set is *well explained* by single features of the other modality, and does not grow with sample size.
#   - Each point is one number per comparison: the fraction is taken across features, and each feature's MI is estimated from all paired groups
#     together (MI is a property of the joint distribution, so a single replicate has no MI of its own).
#
# - **Controls, one page.** The same per-feature violins for two control comparisons from 6b:
#   MIP vs. Middle Slice (two 2D projections of the same stack) and ZedProfiler vs. SAM-Med3D (two 3D feature extractors on the same masked objects).
#   They show how much information two profiles of the *same* objects share, as a reference for the 2D ↔ 3D values.
#   The violins show each feature of the second profile (Middle Slice, SAM-Med3D) and its best match in the first.
#
# Whole-profile statistics ($r_I$ at `PRIMARY_N_COMPONENTS` PCs, its range across PC counts, and permutation p-values BH-adjusted within each level × null) are saved to parquet.
# Pairwise two-sided Mann–Whitney U tests between 3D types (with Cliff's delta and BH-adjusted p-values) are saved to parquet but not plotted.
# Features within a set are not independent, so per-feature p-values are optimistic. Use the effect sizes to judge how large a difference is.

# In[1]:


import itertools
import textwrap
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from notebook_init_utils.figure_pdf import FigurePDFs
from notebook_init_utils.notebook_init_utils import init_notebook
from notebook_init_utils.result_cache import is_fresh, mark_fresh
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu

root_dir, in_notebook = init_notebook()


# In[2]:


_analysis_dir = root_dir / "2.2d_vs_3d_analysis"
_mi_dir = _analysis_dir / "results" / "mutual_information"
_stats_dir = _analysis_dir / "results" / "mutual_information_stats"
_figures_dir = _analysis_dir / "figures" / "mutual_information"
results_root = (_analysis_dir / "results").resolve()
# Caching: a figure is redrawn only when its input tables or this script change
CACHE_STEP = "7b.plot_mutual_information"
CODE_PATH = (_analysis_dir / "scripts" / "7b.plot_mutual_information.py").resolve(
    strict=True
)
PROFILE_MI_PATH = _mi_dir / "all_profile_mi.parquet"
FEATURE_MI_PATH = _mi_dir / "all_feature_mi_summary.parquet"

RESOLUTIONS = {"organoid": "Organoid", "sc": "Single-Cell"}
STAGES = {"normal": "Normalized", "fs": "Feature-selected", "agg": "Aggregated"}
# 2D group labels written by 6b, in plotting order
PROJECTIONS = ["MIP", "Middle Slice", "Middle N Slices"]
PROJECTION_COLORS = {
    "MIP": "#4C72B0",
    "Middle Slice": "#55A868",
    "Middle N Slices": "#C44E52",
}
PRIMARY_N_COMPONENTS = 5  # PC count reported in the whole-profile stats
PRIMARY_NULL = "patient"  # null used for corrected values unless stated otherwise
PRIMARY_MISSING_DATA = "median_impute"  # missing-data mode of the main results
# Pairing levels written by 6b, coarsest first
LEVELS = {"group": "Group", "well": "Well", "fov": "FOV", "object": "Object"}
LEVEL_COLORS = {
    "group": "#4C72B0",
    "well": "#55A868",
    "fov": "#C44E52",
    "object": "#8172B3",
}
NULL_LINESTYLES = {PRIMARY_NULL: "-", "global": "--"}
# Best-match r_I at or above this counts as a strong cross-modal match
STRONG_MATCH_R_I = 0.5
REFERENCE_PROJECTION = "MIP"  # 2D side for the pairwise tests between 3D types
# Adjusted p-value thresholds for significance stars, most significant first
STAR_THRESHOLDS = [(0.001, "***"), (0.01, "**"), (0.05, "*")]
DPI = 600
JITTER_WIDTH = 0.25  # half-width of the horizontal jitter on per-feature points
JITTER_SEED = 0  # fixed so the jittered points are the same on every run
COMPARISON_2D_VS_3D = "2D vs 3D"  # comparison_type of the main analysis in 6b
CONTROL_COLORS = {
    "MIP vs Middle Slice": "#8172B3",
    "ZedProfiler vs SAM-Med3D": "#937860",
}
AGG_MODE_LABELS = {"from_fs": "from FS", "from_norm": "from Norm"}
# Font sizes (pt) shared by every figure
FONT_SIZES = {
    "title": 18,
    "label": 16,
    "tick": 14,
    "legend": 14,
    "annotation": 13,
    "caption": 12,
}
# Plain-language names for the pairing levels, used on the axes
LEVEL_TICKS = {
    "group": "Group\n(patient × drug × dose)",
    "well": "Well\n(replicate)",
    "fov": "Field of view",
    "object": "Single organoid",
}
RI_NOTE = "$r_I$: 0 = no shared information, 1 = same information"
FEATURE_CAPTION = (
    "For each feature, its closest match is the single feature of the other "
    "profile it shares the most information with. "
    f"{RI_NOTE}, after removing what the two features share only because both "
    "tell patients apart (features shuffled within each patient). "
    "Profiles are paired as medians per patient × drug × dose."
)


# In[3]:


def label_3d(group_label: str, agg_mode: str) -> str:
    # Short 3D profile-type label; agg stage carries its aggregation mode
    variant = {"from_fs": "\nfrom FS", "from_norm": "\nfrom Norm"}.get(agg_mode, "")
    return f"{group_label}{variant}"


def add_caption(fig, text: str) -> None:
    # Explanatory text below the axes. The page is made taller by the
    # caption's height so the plot keeps its size.
    chars_per_line = int(fig.get_figwidth() * 10)
    wrapped = "\n".join(
        textwrap.fill(paragraph, chars_per_line) for paragraph in text.split("\n")
    )
    caption_in = (wrapped.count("\n") + 1) * FONT_SIZES["caption"] * 1.4 / 72 + 0.3
    height = fig.get_figheight() + caption_in
    fig.set_figheight(height)
    fig.get_layout_engine().set(
        rect=(0, caption_in / height, 1, 1 - caption_in / height)
    )
    fig.text(
        0.01,
        0.01,
        wrapped,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZES["caption"],
        color="0.25",
    )


def significance_stars(p_adj: float) -> str:
    # Return significance stars for an adjusted p-value, or ``ns``
    for threshold, stars in STAR_THRESHOLDS:
        if p_adj < threshold:
            return stars
    return "ns"


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_3d"] = [
        label_3d(g, m) for g, m in zip(df["group_label_3d"], df["agg_mode_3d"])
    ]
    return df


def order_3d_labels(df: pd.DataFrame) -> List[str]:
    ordered = (
        df[["label_3d", "group_label_3d", "agg_mode_3d"]]
        .drop_duplicates()
        .sort_values(["group_label_3d", "agg_mode_3d"])
    )
    return ordered["label_3d"].tolist()


# ## Whole-profile MI
#
# `p_value` in the 6b output is a permutation p-value per comparison, level and null. Here it's BH-adjusted across the comparisons of a resolution,
# separately for each level × null, at `PRIMARY_N_COMPONENTS`.
# The smallest possible p-value is $1/(B + 1)$ for $B$ permutations ($B$ = 200 at the group and well levels, fewer at the finer levels).
# Rows where either side had fewer than `PRIMARY_N_COMPONENTS` PCs are left out of the statistics rather than shown at a different $c$.

# In[4]:


def profile_stats(profile_df: pd.DataFrame) -> pd.DataFrame:
    # Primary-c r_I per comparison x level x null, its range across c, and
    # BH-adjusted p within each level x null
    df = profile_df.loc[profile_df["missing_data"] == PRIMARY_MISSING_DATA]
    keys = ["comparison", "level", "null_type"]
    spread = (
        df.groupby(keys)["info_correlation"]
        .agg(r_i_min="min", r_i_max="max")
        .reset_index()
    )
    # only rows that really have PRIMARY_N_COMPONENTS PCs on both sides
    full = (df["n_components_2d"] == df["n_components"]) & (
        df["n_components_3d"] == df["n_components"]
    )
    primary = df.loc[full & (df["n_components"] == PRIMARY_N_COMPONENTS)]
    primary = primary.merge(spread, on=keys)
    primary["p_adj_bh"] = primary.groupby(["level", "null_type"])["p_value"].transform(
        lambda p: false_discovery_control(p, method="bh")
    )
    primary["significance"] = primary["p_adj_bh"].map(significance_stars)
    return primary


def plot_profile_levels(stats, control_stats, stage, resolution_label):
    # r_I against pairing level, one colour per 3D type, solid = PRIMARY_NULL,
    # dashed = global; controls in grey
    fig, ax = plt.subplots(figsize=(13, 8), layout="constrained")
    main = stats.loc[
        (stats["stage"] == stage) & (stats["group_label_2d"] == REFERENCE_PROJECTION)
    ]
    labels = order_3d_labels(main) if not main.empty else []
    colors = dict(zip(labels, plt.get_cmap("tab10").colors))
    x_of = {level: i for i, level in enumerate(LEVELS)}
    handles, names = [], []

    def draw(df, color, marker):
        for null_type, style in NULL_LINESTYLES.items():
            d = df.loc[df["null_type"] == null_type].copy()
            if d.empty:
                continue
            d["x"] = d["level"].map(x_of)
            d = d.sort_values("x")
            ax.plot(
                d["x"],
                d["info_correlation"],
                linestyle=style,
                marker=marker,
                color=color,
                markersize=8,
                linewidth=2,
            )

    for label in labels:
        draw(main.loc[main["label_3d"] == label], colors[label], "o")
        handles.append(Line2D([], [], color=colors[label], marker="o", linewidth=2))
        names.append(label.replace("\n", " "))
    controls = control_stats.loc[control_stats["stage"] == stage]
    for (control, agg_mode), df in controls.groupby(["comparison_type", "agg_mode_3d"]):
        name = control.removeprefix("Control: ")
        if agg_mode != "none":
            name += f" ({AGG_MODE_LABELS[agg_mode]})"
        marker = "s" if "Middle Slice" in control else "D"
        draw(df, "0.55", marker)
        handles.append(Line2D([], [], color="0.55", marker=marker, linewidth=2))
        names.append(f"Control: {name}")
    handles += [
        Line2D([], [], color="black", linestyle=style, linewidth=2)
        for style in NULL_LINESTYLES.values()
    ]
    names += ["Excluding patient differences", "Including patient differences"]
    ax.set_xticks(list(x_of.values()))
    ax.set_xticklabels(
        [LEVEL_TICKS[level] for level in LEVELS], fontsize=FONT_SIZES["tick"]
    )
    ax.set_xlim(-0.3, len(LEVELS) - 0.7)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="y", labelsize=FONT_SIZES["tick"])
    ax.set_xlabel(
        "Unit at which 2D and 3D profiles are paired (coarse → fine)",
        fontsize=FONT_SIZES["label"],
    )
    ax.set_ylabel(
        "Information shared by 2D and 3D profiles ($r_I$)",
        fontsize=FONT_SIZES["label"],
    )
    ax.set_title(
        f"2D ({REFERENCE_PROJECTION}) vs 3D, Whole Profile\n"
        f"{resolution_label}, {STAGES[stage]}",
        fontsize=FONT_SIZES["title"],
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        handles,
        names,
        frameon=False,
        fontsize=FONT_SIZES["legend"],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    add_caption(
        fig,
        f"Each line is one 3D profile type compared with the {REFERENCE_PROJECTION} "
        f"2D profile; grey lines are controls (two profiles of the same objects). "
        f"{RI_NOTE}. Each profile is reduced to its top {PRIMARY_N_COMPONENTS} "
        "principal components before estimating mutual information.\n"
        "Dashed: all information the two profiles share, including what they share "
        "because both tell patients apart. Solid: what is left after removing that "
        "(the 3D profiles are shuffled within each patient to estimate the "
        "patient-only part). The gap between the lines is the part due to patient "
        "differences.\n"
        "Left to right, 2D and 3D are paired at finer units: medians per condition, "
        "per replicate well, per field of view, then individually matched organoids. "
        "Coarser units average out variation within the unit.",
    )
    return fig


def plot_imputation_check(profile_df, resolution_label):
    # r_I with median imputation vs complete cases, at PRIMARY_N_COMPONENTS
    df = profile_df.loc[profile_df["n_components"] == PRIMARY_N_COMPONENTS]
    keys = ["comparison", "level", "null_type"]
    wide = df.pivot_table(
        index=keys, columns="missing_data", values="info_correlation"
    ).dropna()
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    if {"median_impute", "complete_case"} - set(wide.columns):
        ax.text(0.5, 0.5, "No complete-case results", ha="center", va="center")
        return fig
    for level, label in LEVELS.items():
        d = (
            wide.xs(level, level="level")
            if level in wide.index.get_level_values("level")
            else None
        )
        if d is None or d.empty:
            continue
        ax.scatter(
            d["median_impute"],
            d["complete_case"],
            s=30,
            alpha=0.6,
            color=LEVEL_COLORS[level],
            label=label,
            linewidths=0,
        )
    ax.plot([0, 1], [0, 1], color="black", linewidth=1)
    diff = (wide["complete_case"] - wide["median_impute"]).abs()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=FONT_SIZES["tick"])
    ax.set_xlabel(
        "Shared information ($r_I$),\nmissing values filled with the median",
        fontsize=FONT_SIZES["label"],
    )
    ax.set_ylabel(
        "Shared information ($r_I$),\nunits with missing values left out",
        fontsize=FONT_SIZES["label"],
    )
    ax.set_title(
        f"Imputation Check: {resolution_label}\n"
        f"all comparisons and nulls, {PRIMARY_N_COMPONENTS} PCs; "
        f"median |difference| = {diff.median():.3f}, max = {diff.max():.3f}",
        fontsize=FONT_SIZES["title"],
    )
    ax.legend(
        title="Pairing level",
        title_fontsize=FONT_SIZES["legend"],
        frameon=False,
        fontsize=FONT_SIZES["legend"],
        loc="upper left",
    )
    add_caption(
        fig,
        "Each point is one comparison at one pairing level and one null. "
        "Points on the diagonal give the same result whether missing feature values "
        "are filled in or the units that have them are dropped, so filling them in "
        "does not create the shared information.",
    )
    return fig


# ## Per-feature MI
#
# For each 3D feature, `max_info_correlation` is the $r_I$ of its best-matching 2D feature.
# High values mean that single 2D feature already captures what the 3D feature measures.

# In[5]:


def pairwise_tests(
    groups: Dict[str, np.ndarray], labels: List[str]
) -> Tuple[pd.DataFrame, float]:
    # Kruskal-Wallis across groups and pairwise Mann-Whitney U tests.
    # Cliff's delta for (a, b) is P(a > b) - P(a < b), from -1 to 1;
    # positive means 3D type ``a`` shares more information with 2D.
    kruskal_p = kruskal(*groups.values()).pvalue if len(groups) > 1 else np.nan
    records = []
    for label_a, label_b in itertools.combinations(labels, 2):
        a, b = groups[label_a], groups[label_b]
        result = mannwhitneyu(a, b, alternative="two-sided")
        records.append(
            {
                "group_a": label_a,
                "group_b": label_b,
                "n_a": len(a),
                "n_b": len(b),
                "u_statistic": result.statistic,
                "p_value": result.pvalue,
                "cliffs_delta": 2 * result.statistic / (len(a) * len(b)) - 1,
            }
        )
    stats_df = pd.DataFrame(records)
    if not stats_df.empty:
        stats_df["p_adj_bh"] = false_discovery_control(stats_df["p_value"], method="bh")
        stats_df["significance"] = stats_df["p_adj_bh"].map(significance_stars)
    return stats_df, kruskal_p


def grouped_positions(labels: List[str], projections: List[str]) -> Dict:
    # x position for each (3D type, 2D projection), grouped by 3D type
    width = len(projections) + 1
    return {
        (label, proj): i * width + j
        for i, label in enumerate(labels)
        for j, proj in enumerate(projections)
    }


def feature_figure(n_positions: int):
    # One wide page for a grouped per-feature plot
    width = max(12, 0.6 * n_positions + 7)
    return plt.subplots(figsize=(width, 8), layout="constrained")


def set_grouped_xticks(
    ax, labels, projections, positions, ticklabels, xlabel="3D profile type"
):
    centers = [np.mean([positions[(l, p)] for p in projections]) for l in labels]
    # Wrap long 3D-type names so neighboring tick labels don't overlap
    wrapped = [
        "\n".join(textwrap.fill(line, 14) for line in t.split("\n")) for t in ticklabels
    ]
    ax.set_xticks(centers)
    ax.set_xticklabels(wrapped, fontsize=FONT_SIZES["tick"])
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES["label"])
    ax.tick_params(axis="y", labelsize=FONT_SIZES["tick"])


def color_handles(names, colors=PROJECTION_COLORS):
    return [plt.Rectangle((0, 0), 1, 1, color=colors[n], alpha=0.55) for n in names]


def plot_feature_violins(
    df_3d,
    labels,
    projections,
    positions,
    title,
    group_field="label_3d",
    hue_field="group_label_2d",
    colors=PROJECTION_COLORS,
    xlabel="3D profile type",
    legend_title="2D projection",
    ylabel="How well the closest single 2D feature\nmatches each 3D feature ($r_I$)",
    caption=None,
):
    # Violin + boxplot + jittered points of best-match r_I per (group, hue),
    # grouped on the x-axis
    fig, ax = feature_figure(len(positions))
    rng = np.random.default_rng(JITTER_SEED)
    for (label, proj), pos in positions.items():
        values = df_3d.loc[
            (df_3d[group_field] == label) & (df_3d[hue_field] == proj),
            "max_info_correlation",
        ].to_numpy()
        if len(values) == 0:
            continue
        parts = ax.violinplot([values], positions=[pos], showextrema=False, widths=0.85)
        parts["bodies"][0].set_facecolor(colors[proj])
        parts["bodies"][0].set_alpha(0.55)
        # Rasterized so PDFs with thousands of points stay small
        ax.scatter(
            pos + rng.uniform(-JITTER_WIDTH, JITTER_WIDTH, len(values)),
            values,
            s=4,
            color=colors[proj],
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax.boxplot(
            [values],
            positions=[pos],
            widths=0.15,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "white"},
            medianprops={"color": "black"},
            zorder=3,
        )
    ticklabels = []
    for label in labels:
        n = df_3d.loc[df_3d[group_field] == label].groupby(hue_field).size()
        ticklabels.append(f"{label}\n(n = {int(n.max()):,})" if len(n) else label)
    set_grouped_xticks(ax, labels, projections, positions, ticklabels, xlabel)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["title"])
    ax.legend(
        color_handles(projections, colors),
        projections,
        title=legend_title,
        title_fontsize=FONT_SIZES["legend"],
        frameon=False,
        fontsize=FONT_SIZES["legend"],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    if caption:
        add_caption(fig, caption)
    return fig


def plot_match_fraction(
    df_stage, labels, projections, positions, title, column, ylabel, caption
):
    # Fraction of features with column == True, per 3D type x 2D projection,
    # in both directions. One value per comparison: the fraction is taken over
    # features, and each feature's MI is estimated across all paired groups.
    fig, ax = feature_figure(len(positions))
    frac = df_stage.groupby(["label_3d", "group_label_2d", "modality"])[column].mean()
    for (label, proj), pos in positions.items():
        color = PROJECTION_COLORS[proj]
        for modality, marker, face in (("3D", "o", color), ("2D", "^", "none")):
            key = (label, proj, modality)
            if key in frac.index:
                ax.scatter(
                    pos,
                    frac[key],
                    marker=marker,
                    s=90,
                    facecolors=face,
                    edgecolors=color,
                    linewidths=1.5,
                )
    set_grouped_xticks(ax, labels, projections, positions, labels)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["title"])
    ax.grid(axis="y", alpha=0.3)
    marker_handles = [
        Line2D([], [], marker="o", color="gray", linestyle="", markersize=10),
        Line2D(
            [],
            [],
            marker="^",
            color="gray",
            markerfacecolor="none",
            linestyle="",
            markersize=10,
        ),
    ]
    ax.legend(
        color_handles(projections) + marker_handles,
        projections
        + [
            "3D features matched\nby a 2D feature",
            "2D features matched\nby a 3D feature",
        ],
        frameon=False,
        fontsize=FONT_SIZES["legend"],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    add_caption(fig, caption)
    return fig


def plot_feature_pages(df_stage, stage, resolution_label):
    # Three pages per stage: per-feature r_I violins, then the fraction of
    # features with a significant match and with a strong match
    df_stage = df_stage.assign(
        strong_match=df_stage["max_info_correlation"] >= STRONG_MATCH_R_I
    )
    df_3d = df_stage.loc[df_stage["modality"] == "3D"]
    labels = order_3d_labels(df_stage)
    projections = [p for p in PROJECTIONS if p in set(df_stage["group_label_2d"])]
    positions = grouped_positions(labels, projections)

    ref = df_3d.loc[df_3d["group_label_2d"] == REFERENCE_PROJECTION]
    groups = {
        label: ref.loc[ref["label_3d"] == label, "max_info_correlation"].to_numpy()
        for label in labels
    }
    groups = {k: v for k, v in groups.items() if len(v)}
    stats_df, kruskal_p = pairwise_tests(groups, list(groups))

    if np.isnan(kruskal_p):
        kw_text = "Kruskal-Wallis: n/a"
    elif kruskal_p > 0:
        kw_text = (
            f"Kruskal-Wallis (3D types, 2D {REFERENCE_PROJECTION}) p = {kruskal_p:.2e}"
        )
    else:
        # p underflows to 0 for very large differences; report the float floor
        kw_text = f"Kruskal-Wallis (3D types, 2D {REFERENCE_PROJECTION}) p < 1e-300"
    figs = [
        plot_feature_violins(
            df_3d,
            labels,
            projections,
            positions,
            f"2D vs 3D, Feature by Feature\n{resolution_label}, "
            f"{STAGES[stage]}; {kw_text}",
            caption=FEATURE_CAPTION
            + " Each point is one 3D feature; the violin shows their distribution. "
            "Kruskal-Wallis tests whether the 3D types differ "
            f"(2D side: {REFERENCE_PROJECTION}).",
        ),
        plot_match_fraction(
            df_stage,
            labels,
            projections,
            positions,
            "Features With a Detectable Match in the Other Profile\n"
            f"{resolution_label}, {STAGES[stage]}",
            column="redundant",
            ylabel="Share of features whose closest match\nis stronger than chance",
            caption=FEATURE_CAPTION
            + " A feature counts here when its closest match is stronger than the "
            "closest match a shuffled feature finds by chance (5% false discovery "
            "rate). This says the feature is related to some feature of the other "
            "profile, not that it is a duplicate: weak matches can count. Features "
            "that do not count may hold information the other profile lacks, or "
            "may be noise. Each point is one comparison; the share is taken across "
            "features, and each feature's match uses all paired groups at once.",
        ),
        plot_match_fraction(
            df_stage,
            labels,
            projections,
            positions,
            "Features With a Strong Match in the Other Profile\n"
            f"{resolution_label}, {STAGES[stage]}",
            column="strong_match",
            ylabel=f"Share of features whose closest match\n"
            f"has $r_I \\geq$ {STRONG_MATCH_R_I}",
            caption=FEATURE_CAPTION
            + f" A feature counts here when its closest match has $r_I$ of at least "
            f"{STRONG_MATCH_R_I}, i.e. a single feature of the other profile "
            "explains it well. Unlike the previous page, this does not depend on "
            "the number of paired groups. Each point is one comparison.",
        ),
    ]
    return figs, stats_df, kruskal_p


# ## Every method against every other
#
# 6b compares every pair of methods (2D projections and 3D featurizers) at the same resolution and stage. Each page shows two matrices:
#
# - **Left, shared information:** whole-profile $r_I$ (`PRIMARY_N_COMPONENTS` PCs, within-patient null, `group` level). Symmetric.
# - **Right, coverage:** row $A$, column $B$ is the share of $B$'s features whose closest single feature in $A$ has $r_I \ge$ `STRONG_MATCH_R_I`.
#   Not symmetric: a row that is high across the board, while its column is low, belongs to a method that explains the others' features
#   but has features of its own that nothing else explains.
#
# Overlap is not the same as biological signal: a method can have features that no other method explains because they are noise.
# Which method separates treatments best is measured by mAP (notebooks 4 and 5).

# In[ ]:


METHOD_ORDER = PROJECTIONS + [
    "ZedProfiler",
    "SAM-Med3D",
    "Nucleocentric SAM-Med3D",
    "Nucleocentric MorphEM",
]


def method_panels(stats: pd.DataFrame) -> List[Tuple[str, str]]:
    # (stage, 3D aggregation mode) per page; only the agg stage has modes
    panels = []
    for stage in STAGES:
        if stage != "agg":
            panels += [(stage, None)] if (stats["stage"] == stage).any() else []
            continue
        modes = set(stats.loc[stats["stage"] == stage, "agg_mode_3d"])
        panels += [(stage, mode) for mode in AGG_MODE_LABELS if mode in modes]
    return panels


def panel_rows(df: pd.DataFrame, stage: str, agg_mode) -> pd.DataFrame:
    # Rows of one page; 2D-only pairs (agg mode "none") appear on every agg page
    rows = df.loc[df["stage"] == stage]
    if agg_mode is not None:
        rows = rows.loc[rows["agg_mode_3d"].isin([agg_mode, "none"])]
    return rows


def draw_matrix(ax, fig, values, methods, title, xlabel, ylabel, cbar_label):
    shown = np.ma.masked_invalid(values)
    image = ax.imshow(shown, vmin=0, vmax=1, cmap="viridis")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=FONT_SIZES["annotation"],
                color="black" if v > 0.6 else "white",
            )
    ticks = ["\n".join(textwrap.wrap(m, 13)) for m in methods]
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(ticks, fontsize=FONT_SIZES["tick"] - 2, rotation=45, ha="right")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(ticks, fontsize=FONT_SIZES["tick"] - 2)
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES["label"])
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["label"])
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label(cbar_label, fontsize=FONT_SIZES["tick"])


def plot_method_matrix(stats, features, stage, agg_mode, resolution_label):
    prof = panel_rows(
        stats.loc[(stats["level"] == "group") & (stats["null_type"] == PRIMARY_NULL)],
        stage,
        agg_mode,
    )
    feat = panel_rows(features, stage, agg_mode)
    present = set(prof["group_label_2d"]) | set(prof["group_label_3d"])
    present |= set(feat["group_label_2d"]) | set(feat["group_label_3d"])
    methods = [m for m in METHOD_ORDER if m in present]
    index = {m: i for i, m in enumerate(methods)}
    shared = np.full((len(methods), len(methods)), np.nan)
    for a, b, r_i in prof[
        ["group_label_2d", "group_label_3d", "info_correlation"]
    ].itertuples(index=False):
        shared[index[a], index[b]] = shared[index[b], index[a]] = r_i
    # coverage[A, B]: share of B's features strongly matched by a feature of A
    coverage = np.full_like(shared, np.nan)
    strong = feat["max_info_correlation"] >= STRONG_MATCH_R_I
    fractions = strong.groupby(
        [feat["group_label_2d"], feat["group_label_3d"], feat["modality"]]
    ).mean()
    for (a, b, modality), frac in fractions.items():
        # modality "3D": features of the second-slot method b, matched by a
        row, col = (a, b) if modality == "3D" else (b, a)
        coverage[index[row], index[col]] = frac

    fig, axes = plt.subplots(1, 2, figsize=(22, 10), layout="constrained")
    draw_matrix(
        axes[0],
        fig,
        shared,
        methods,
        "Information shared by the two whole profiles",
        "Method",
        "Method",
        "$r_I$ (0 = none, 1 = same)",
    )
    draw_matrix(
        axes[1],
        fig,
        coverage,
        methods,
        f"Share of the column method's features that a single\n"
        f"feature of the row method explains well ($r_I \\geq$ {STRONG_MATCH_R_I})",
        "Method whose features are explained",
        "Method that explains them",
        "Share of features",
    )
    mode = f" ({AGG_MODE_LABELS[agg_mode]})" if agg_mode else ""
    fig.suptitle(
        f"Every Method Against Every Other\n{resolution_label}, {STAGES[stage]}{mode}",
        fontsize=FONT_SIZES["title"],
    )
    add_caption(
        fig,
        f"{RI_NOTE}, after removing what methods share only because both tell "
        "patients apart (profiles shuffled within each patient). Profiles are paired "
        "as medians per patient × drug × dose. Left: overlap of the whole profiles "
        f"(top {PRIMARY_N_COMPONENTS} principal components each); symmetric. "
        "Right: read along a row. A high row means that method explains most "
        "features of the others; a low column means that method has features no "
        "other method explains. That can be extra information or noise, so this "
        "page shows overlap, not which method measures the biology best (see mAP, "
        "notebooks 4-5). Blank cells: no comparison at this stage.",
    )
    return fig


# ## Controls
#
# Control per-feature MI is plotted against stage. The agg stage is split by 3D aggregation mode.
# MIP vs. Middle Slice has a single 2D agg profile, so its agg value is shown in both agg columns.
# Whole-profile permutation p-values are BH-adjusted across the controls of a resolution, separately from the 2D ↔ 3D comparisons, and saved to parquet.

# In[6]:


def stage_column(stage: str, agg_mode: str) -> str:
    if stage != "agg":
        return STAGES[stage]
    return f"{STAGES[stage]}\n({AGG_MODE_LABELS[agg_mode]})"


STAGE_COLUMNS = [
    stage_column(stage, mode)
    for stage in STAGES
    for mode in (AGG_MODE_LABELS if stage == "agg" else [None])
]


def control_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Add the control name and stage column; repeat single agg rows for both modes
    agg_none = (df["stage"] == "agg") & (df["agg_mode_3d"] == "none")
    expanded = pd.concat(
        [df.loc[~agg_none]]
        + [df.loc[agg_none].assign(agg_mode_3d=mode) for mode in AGG_MODE_LABELS],
        ignore_index=True,
    )
    expanded["stage_column"] = [
        stage_column(s, m) for s, m in zip(expanded["stage"], expanded["agg_mode_3d"])
    ]
    expanded["control"] = expanded["comparison_type"].str.removeprefix("Control: ")
    return expanded


def plot_control_page(control_features, resolution_label):
    # Per-feature violins for the control comparisons
    features = control_columns(
        control_features.loc[control_features["modality"] == "3D"]
    )
    cols = [c for c in STAGE_COLUMNS if c in set(features["stage_column"])]
    controls = [c for c in CONTROL_COLORS if c in set(features["control"])]
    return plot_feature_violins(
        features,
        cols,
        controls,
        grouped_positions(cols, controls),
        f"Controls, Feature by Feature\n{resolution_label}",
        group_field="stage_column",
        hue_field="control",
        colors=CONTROL_COLORS,
        xlabel="Stage",
        legend_title="Control",
        ylabel="How well the closest feature of the first profile\n"
        "matches each feature of the second ($r_I$)",
        caption="Controls: two profiles of the same objects, as a reference for "
        "the 2D vs 3D values. MIP vs Middle Slice are two 2D projections of the "
        "same image stack; ZedProfiler vs SAM-Med3D are two 3D feature sets of the "
        f"same segmented objects. {RI_NOTE}, after removing patient differences "
        "(features shuffled within each patient). Each point is one feature of the "
        "second profile (Middle Slice, SAM-Med3D), matched to its closest feature "
        "in the first. Profiles are paired as medians per patient × drug × dose.",
    )


# ## Make the figures

# In[7]:


inputs = [PROFILE_MI_PATH, FEATURE_MI_PATH]
missing = [p.name for p in inputs if not p.exists()]
if missing:
    raise FileNotFoundError(f"Missing {missing}. Run notebook 6b first.")

_figures_dir.mkdir(parents=True, exist_ok=True)
_stats_dir.mkdir(parents=True, exist_ok=True)
pdf = FigurePDFs(dpi=DPI)
# Columns of the pairwise Mann-Whitney table, also used when it is empty
STAGE_STATS_COLUMNS = [
    "group_a",
    "group_b",
    "n_a",
    "n_b",
    "u_statistic",
    "p_value",
    "cliffs_delta",
    "p_adj_bh",
    "significance",
    "resolution",
    "stage",
    "reference_projection",
    "kruskal_p_value",
]
profile_all = feature_all = None

for resolution, resolution_label in RESOLUTIONS.items():
    pdf_path = _figures_dir / f"{resolution}_mutual_information.pdf"
    profile_stats_path = _stats_dir / f"{resolution}_profile_mi_stats.parquet"
    feature_stats_path = _stats_dir / f"{resolution}_pairwise_mann_whitney.parquet"
    control_stats_path = _stats_dir / f"{resolution}_control_profile_mi_stats.parquet"
    outputs = [pdf_path, profile_stats_path, feature_stats_path, control_stats_path]
    if is_fresh(CACHE_STEP, results_root, CODE_PATH, outputs, inputs):
        print(f"Using cached result: {pdf_path.name}")
        continue

    if profile_all is None:
        profile_all = add_labels(pd.read_parquet(PROFILE_MI_PATH))
        feature_all = add_labels(pd.read_parquet(FEATURE_MI_PATH))
    profile_res = profile_all.loc[profile_all["resolution"] == resolution]
    feature_res = feature_all.loc[feature_all["resolution"] == resolution]
    # Per-feature results use the primary null only
    feature_res = feature_res.loc[feature_res["null_type"] == PRIMARY_NULL]
    # Main 2D vs 3D comparisons; controls are plotted on their own pages.
    # Every comparison (including the other method pairs) goes into the
    # method-vs-method matrices.
    is_main = profile_res["comparison_type"] == COMPARISON_2D_VS_3D
    is_control = profile_res["comparison_type"].str.startswith("Control: ")
    profile_df = profile_res.loc[is_main]
    control_profile_df = profile_res.loc[is_control]
    is_main = feature_res["comparison_type"] == COMPARISON_2D_VS_3D
    is_control = feature_res["comparison_type"].str.startswith("Control: ")
    feature_df = feature_res.loc[is_main]
    control_feature_df = feature_res.loc[is_control]
    if profile_df.empty:
        # Remove this resolution's earlier figure and tables so they can't be
        # mistaken for current results; other resolutions are left alone
        for path in outputs:
            path.unlink(missing_ok=True)
        print(f"SKIPPED (no data): {resolution}; removed its earlier outputs")
        continue

    # Whole-profile MI: one page per stage, plus the imputation check
    stats = profile_stats(profile_df)
    stats.assign(label_3d=stats["label_3d"].str.replace("\n", " ")).to_parquet(
        profile_stats_path, index=False
    )
    control_stats = (
        pd.DataFrame(columns=stats.columns)
        if control_profile_df.empty
        else profile_stats(control_profile_df)
    )
    for stage in STAGES:
        if (stats["stage"] == stage).any():
            fig = plot_profile_levels(stats, control_stats, stage, resolution_label)
            pdf.savefig(fig, pdf_path)
            plt.close(fig)
    fig = plot_imputation_check(profile_res, resolution_label)
    pdf.savefig(fig, pdf_path)
    plt.close(fig)

    # Every method against every other: one page per stage (and agg mode)
    all_stats = profile_stats(profile_res)
    for stage, agg_mode in method_panels(all_stats):
        fig = plot_method_matrix(
            all_stats, feature_res, stage, agg_mode, resolution_label
        )
        pdf.savefig(fig, pdf_path)
        plt.close(fig)

    # Two pages per stage: per-feature MI
    stage_stats = []
    for stage in STAGES:
        df_stage = feature_df.loc[feature_df["stage"] == stage]
        if df_stage.empty:
            continue
        figs, stats_df, kruskal_p = plot_feature_pages(
            df_stage, stage, resolution_label
        )
        for fig in figs:
            pdf.savefig(fig, pdf_path)
            plt.close(fig)
        if not stats_df.empty:
            stage_stats.append(
                stats_df.assign(
                    resolution=resolution,
                    stage=stage,
                    reference_projection=REFERENCE_PROJECTION,
                    kruskal_p_value=kruskal_p,
                    # Line breaks in the labels are only for the axes; store plain names
                    group_a=stats_df["group_a"].str.replace("\n", " "),
                    group_b=stats_df["group_b"].str.replace("\n", " "),
                )
            )
    # An empty table with the usual columns when no stage had a test
    stage_stats_df = (
        pd.concat(stage_stats, ignore_index=True)
        if stage_stats
        else pd.DataFrame(columns=STAGE_STATS_COLUMNS)
    )
    stage_stats_df.to_parquet(feature_stats_path, index=False)

    # One page: control comparisons
    control_stats.to_parquet(control_stats_path, index=False)
    if control_stats.empty or control_feature_df.empty:
        print(f"No control comparisons for {resolution}; rerun notebook 6b")
    else:
        fig = plot_control_page(control_feature_df, resolution_label)
        pdf.savefig(fig, pdf_path)
        plt.close(fig)

    pdf.close(pdf_path)
    mark_fresh(CACHE_STEP, results_root, CODE_PATH, outputs, inputs)
    print(
        f"Wrote {pdf_path.name}, {profile_stats_path.name}, "
        f"{feature_stats_path.name}, {control_stats_path.name}"
    )
