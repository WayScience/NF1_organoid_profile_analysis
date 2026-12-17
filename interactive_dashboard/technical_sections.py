"""Render functions for the modules with no section in ``sections.py`` yet:
2.2d_vs_3d_analysis, 6.technical_platemap_analysis and
7.treatment_predictive_model. Each plot mirrors one figure the module's R
plotting notebooks draw from the same intermediate tables."""

import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st
from background import subpanel_background
from data_io import (
    EDA_RESULTS,
    TREATMENT_MODEL_RESULTS,
    TWO_D_VS_THREE_D_RESULTS,
    load_dataset,
    load_explained_variance,
    parquet_columns,
    patient_tumor_types,
    pc_label,
)
from palettes import humanize_label, order_for, palette_for
from plots import (
    apply_global_filters,
    auto_defaults,
    cluster_order,
    explorer,
    local_subset,
    matrix_heatmap,
    missing_notice,
    png_download,
    split_treatment_dose,
    well_plate_heatmap,
)

Filters = dict[str, list[str]]
MAX_POINTS = 50_000


def _show(fig: go.Figure, key: str, filename: str, width: str = "stretch") -> None:
    st.plotly_chart(fig, width=width, key=f"{key}_chart")
    png_download(fig, key, filename)


def _first(df: pd.DataFrame, *names: str) -> str | None:
    return next((n for n in names if n in df.columns), None)


def _sample(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    if len(df) <= n:
        return df
    st.caption(f"Showing a random {n:,} of {len(df):,} points.")
    return df.sample(n, random_state=0)


def _treatment_colors(values) -> dict:
    return palette_for("treatment", sorted({str(v) for v in values})) or {}


# ---------------------------------------------------------------------------
# 2.2d_vs_3d_analysis
# ---------------------------------------------------------------------------
TWO_D_THREE_D_CORRELATION = TWO_D_VS_THREE_D_RESULTS / "correlation"


def feature_correlation_2d3d_section(filters: Filters) -> None:
    """2D-feature x 3D-feature Pearson correlation of matched wells
    (1.generate_patient_correlation / 2.plot_patient_correlation_heatmaps)."""
    manifest_path = TWO_D_THREE_D_CORRELATION / "correlation_manifest.parquet"
    if not manifest_path.exists():
        missing_notice("2D vs 3D feature correlation")
        return
    manifest = pd.read_parquet(manifest_path)
    manifest = manifest[
        manifest["correlation_file"].map(
            lambda f: (TWO_D_THREE_D_CORRELATION / f).exists()
        )
    ]
    if manifest.empty:
        missing_notice("2D vs 3D feature correlation")
        return
    pickers = [
        c for c in ("projection", "profile_type", "cohort") if c in manifest.columns
    ]
    cols = st.columns(max(1, len(pickers)))
    for col, name in zip(cols, pickers):
        options = sorted(manifest[name].astype(str).unique())
        default = "all_patients" if name == "cohort" else None
        value = col.selectbox(
            name.replace("_", " ").capitalize(),
            options,
            index=options.index(default) if default in options else 0,
            key=f"c2d3d_{name}",
            format_func=humanize_label,
        )
        manifest = manifest[manifest[name].astype(str) == value]
    row = manifest.iloc[0]
    corr = pd.read_parquet(TWO_D_THREE_D_CORRELATION / row["correlation_file"])
    grid = corr.pivot_table(
        index="feature_3d", columns="feature_2d", values="pearson_r", aggfunc="first"
    )
    c1, c2 = st.columns(2)
    cluster = c1.checkbox("Hierarchical clustering", value=True, key="c2d3d_cluster")
    show_names = c2.checkbox(
        "Show feature names", value=len(grid) <= 80, key="c2d3d_names"
    )
    if cluster:
        values = grid.to_numpy(dtype=float)
        grid = grid.iloc[cluster_order(values), cluster_order(np.nan_to_num(values).T)]
    label = row.get("profile_label", row.get("profile_type", ""))
    fig = matrix_heatmap(
        grid,
        title=f"2D vs 3D: {label} ({grid.shape[1]} 2D x {grid.shape[0]} 3D features)",
        colorbar_title="Pearson r",
        colorscale="RdBu_r",
        zmid=0,
    )
    fig.update_traces(zmin=-1, zmax=1)
    fig.update_xaxes(showticklabels=show_names, title_text="2D feature")
    fig.update_yaxes(showticklabels=show_names, title_text="3D feature")
    fig.update_layout(height=900)
    _show(fig, "c2d3d_heat", f"2d_vs_3d_correlation_{row['correlation_file']}")

    fig = px.histogram(
        corr,
        x="pearson_r",
        nbins=80,
        labels={"pearson_r": "Pearson r (2D feature vs 3D feature)"},
        title="Distribution of 2D vs 3D feature correlations",
    )
    fig.update_layout(template="plotly_white", height=360)
    _show(fig, "c2d3d_hist", "2d_vs_3d_correlation_distribution")

    with st.expander("Matched wells and feature clean-up summaries"):
        for name in ("matching_summary", "feature_cleanup_summary"):
            path = TWO_D_THREE_D_CORRELATION / f"{name}.parquet"
            if path.exists():
                st.markdown(f"**{humanize_label(name)}**")
                st.dataframe(pd.read_parquet(path), hide_index=True, width="stretch")


_MAP_RE = re.compile(r"^(?P<slug>.+)_(?P<scope>intra|inter)_patient_mAP_by_dose$")
_DIST_RE = re.compile(r"^(?P<slug>.+)_(?P<scope>intra|inter)_patient_cosine_distance$")


def _slug_index(directory, pattern: re.Pattern) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    if directory.exists():
        for f in sorted(directory.glob("*.parquet")):
            m = pattern.match(f.stem)
            if m:
                out.setdefault(m["slug"], {})[m["scope"]] = f
    return out


def _map_table(path) -> pd.DataFrame:
    keep = [
        c
        for c in (
            "Metadata_treatment_dose",
            "Metadata_patient",
            "mean_average_precision",
            "-log10(p-value)",
            "corrected_p_value",
        )
        if c in parquet_columns(str(path))
    ]
    return split_treatment_dose(pd.read_parquet(path, columns=keep))


def map_distance_2d3d_section(filters: Filters) -> None:
    """Replicate retrieval (mAP) and cosine distance within and across
    patients (3.calculate_inter_intra_patient_distances, 4.calculate_mAP,
    5.plot_metrics_and_mAP)."""
    maps = _slug_index(TWO_D_VS_THREE_D_RESULTS / "mAP", _MAP_RE)
    dists = _slug_index(TWO_D_VS_THREE_D_RESULTS / "distance_metrics", _DIST_RE)
    if not maps:
        missing_notice("2D vs 3D mAP")
        return
    view = st.radio(
        "View",
        ["One profile type", "2D vs 3D"],
        horizontal=True,
        key="m2d3d_view",
    )
    if view == "One profile type":
        _map_one_profile(maps, dists, filters)
    else:
        _map_2d_vs_3d(maps, dists, filters)


def _map_join_keys(df: pd.DataFrame) -> list[str]:
    return [c for c in ("Metadata_patient", "Metadata_treatment_dose") if c in df]


def _treatment_scatter(df, x, y, title, labels, facet=None, diagonal=False, hline=None):
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color="treatment",
        symbol="dose",
        facet_col=facet,
        facet_col_wrap=4 if facet else 0,
        color_discrete_map=_treatment_colors(df["treatment"]),
        hover_data=["Metadata_treatment_dose"],
        labels=labels,
        title=title,
    )
    fig.update_traces(marker=dict(size=9))
    if diagonal:
        lo = float(np.nanmin(df[[x, y]].to_numpy()))
        hi = float(np.nanmax(df[[x, y]].to_numpy()))
        for xref, yref in {(t.xaxis, t.yaxis) for t in fig.data}:
            fig.add_shape(
                type="line",
                x0=lo,
                y0=lo,
                x1=hi,
                y1=hi,
                line=dict(dash="dash", color="red"),
                xref=xref,
                yref=yref,
            )
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dash", line_color="red")
    if facet:
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    n_facets = df[facet].nunique() if facet else 1
    fig.update_layout(template="plotly_white", height=max(480, 300 * -(-n_facets // 4)))
    return fig


def _map_one_profile(maps, dists, filters: Filters) -> None:
    slug = st.selectbox(
        "Profile type", list(maps), key="m2d3d_slug", format_func=humanize_label
    )
    scope = st.radio(
        "Comparison",
        [s for s in ("intra", "inter") if s in maps[slug]],
        horizontal=True,
        key="m2d3d_scope",
        format_func=lambda s: f"{s.capitalize()}-patient",
    )
    facet = "Metadata_patient" if scope == "intra" else None
    mAP = apply_global_filters(_map_table(maps[slug][scope]), filters)
    if facet and facet not in mAP:
        facet = None
    label = f"{scope.capitalize()}-patient"
    subpanel_background("map_2d3d")
    if "-log10(p-value)" in mAP:
        fig = _treatment_scatter(
            mAP,
            "mean_average_precision",
            "-log10(p-value)",
            f"{label} mAP: {humanize_label(slug)}",
            {"mean_average_precision": "Mean average precision"},
            facet=facet,
            hline=1.3,
        )
        _show(fig, "m2d3d_volcano", f"{slug}_{scope}_mAP")

    dist_path = dists.get(slug, {}).get(scope)
    if dist_path is not None:
        dist = pd.read_parquet(dist_path)
        merged = mAP.merge(dist, on=_map_join_keys(dist))
        if not merged.empty:
            fig = _treatment_scatter(
                merged,
                "mean_average_precision",
                "cosine_distance_mean",
                f"{label} mAP vs cosine distance: {humanize_label(slug)}",
                {
                    "mean_average_precision": "Mean average precision",
                    "cosine_distance_mean": "Cosine distance",
                },
                facet=facet,
            )
            _show(fig, "m2d3d_dist", f"{slug}_{scope}_mAP_vs_distance")

    if {"intra", "inter"} <= set(maps[slug]):
        intra = apply_global_filters(_map_table(maps[slug]["intra"]), filters)
        inter = _map_table(maps[slug]["inter"])[
            ["Metadata_treatment_dose", "mean_average_precision"]
        ].rename(columns={"mean_average_precision": "inter_patient_mAP"})
        merged = intra.rename(
            columns={"mean_average_precision": "intra_patient_mAP"}
        ).merge(inter, on="Metadata_treatment_dose")
        if not merged.empty:
            ratio = (
                merged.assign(
                    ratio=merged["intra_patient_mAP"] / merged["inter_patient_mAP"]
                )
                .groupby(["Metadata_treatment_dose", "treatment"], as_index=False)[
                    "ratio"
                ]
                .median()
            )
            fig = px.bar(
                ratio,
                x="Metadata_treatment_dose",
                y="ratio",
                color="treatment",
                color_discrete_map=_treatment_colors(ratio["treatment"]),
                labels={
                    "Metadata_treatment_dose": "Treatment (dose)",
                    "ratio": "Median intra:inter patient mAP ratio",
                },
                title=f"Intra:inter mAP ratio: {humanize_label(slug)}",
            )
            fig.add_hline(y=1, line_dash="dash", line_color="red")
            fig.update_layout(template="plotly_white", height=460)
            _show(fig, "m2d3d_ratio", f"{slug}_intra_inter_ratio")
            fig = _treatment_scatter(
                merged,
                "inter_patient_mAP",
                "intra_patient_mAP",
                f"Inter vs intra patient mAP: {humanize_label(slug)}",
                {
                    "inter_patient_mAP": "Inter-patient mAP",
                    "intra_patient_mAP": "Intra-patient mAP",
                },
                diagonal=True,
            )
            _show(fig, "m2d3d_intra_inter", f"{slug}_inter_vs_intra")


def _map_2d_vs_3d(maps, dists, filters: Filters) -> None:
    slugs_2d = [s for s in maps if s.startswith("2D")]
    slugs_3d = [s for s in maps if s.startswith("3D")]
    if not slugs_2d or not slugs_3d:
        st.info("Need both 2D and 3D mAP results to compare.")
        return
    c1, c2, c3 = st.columns(3)
    slug_2d = c1.selectbox(
        "2D profile", slugs_2d, key="m2d3d_2d", format_func=humanize_label
    )
    # default the 3D side to the same compartment as the 2D side
    compartment = "organoid" if "organoid" in slug_2d else "sc"
    same = [s for s in slugs_3d if f"_{compartment}_" in f"{s}_"]
    slug_3d = c2.selectbox(
        "3D profile",
        slugs_3d,
        index=slugs_3d.index(same[0]) if same else 0,
        key="m2d3d_3d",
        format_func=humanize_label,
    )
    scope = c3.radio(
        "Comparison",
        ["intra", "inter"],
        horizontal=True,
        key="m2d3d_cmp_scope",
        format_func=lambda s: f"{s.capitalize()}-patient",
    )
    subpanel_background("map_2d3d_compare")
    title = f"{humanize_label(slug_2d)} vs {humanize_label(slug_3d)}"
    facet = "Metadata_patient" if scope == "intra" else None
    if scope in maps[slug_2d] and scope in maps[slug_3d]:
        a = _map_table(maps[slug_2d][scope])
        b = _map_table(maps[slug_3d][scope])
        keys = [k for k in _map_join_keys(a) if k in b]
        merged = apply_global_filters(
            a[keys + ["treatment", "dose", "mean_average_precision"]]
            .rename(columns={"mean_average_precision": "mAP_2D"})
            .merge(
                b[keys + ["mean_average_precision"]].rename(
                    columns={"mean_average_precision": "mAP_3D"}
                ),
                on=keys,
            ),
            filters,
        )
        if not merged.empty:
            fig = _treatment_scatter(
                merged,
                "mAP_2D",
                "mAP_3D",
                f"2D vs 3D {scope}-patient mAP: {title}",
                {"mAP_2D": "2D mAP", "mAP_3D": "3D mAP"},
                facet=facet if facet in keys else None,
                diagonal=True,
            )
            _show(fig, "m2d3d_cmp_map", f"{slug_2d}_vs_{slug_3d}_{scope}_mAP")
    d2 = dists.get(slug_2d, {}).get(scope)
    d3 = dists.get(slug_3d, {}).get(scope)
    if d2 is not None and d3 is not None:
        a, b = pd.read_parquet(d2), pd.read_parquet(d3)
        keys = [k for k in _map_join_keys(a) if k in b]
        merged = (
            a[keys + ["cosine_distance_mean"]]
            .rename(columns={"cosine_distance_mean": "cosine_2D"})
            .merge(
                b[keys + ["cosine_distance_mean"]].rename(
                    columns={"cosine_distance_mean": "cosine_3D"}
                ),
                on=keys,
            )
        )
        merged = apply_global_filters(split_treatment_dose(merged), filters)
        if not merged.empty:
            fig = _treatment_scatter(
                merged,
                "cosine_2D",
                "cosine_3D",
                f"2D vs 3D {scope}-patient cosine distance: {title}",
                {"cosine_2D": "2D cosine distance", "cosine_3D": "3D cosine distance"},
                facet=facet if facet in keys else None,
                diagonal=True,
            )
            _show(fig, "m2d3d_cmp_dist", f"{slug_2d}_vs_{slug_3d}_{scope}_distance")


_STALE_3D_AGG = re.compile(r"^3D_.*_agg(_per_patient)?_entropy$")


def entropy_section(filters: Filters) -> None:
    """Shannon entropy of each feature's distribution, by profile type
    (6.calculate_shannon_entropy / 7.plot_shannon_entropy)."""
    edir = TWO_D_VS_THREE_D_RESULTS / "entropy"
    files = sorted(edir.glob("*_entropy.parquet")) if edir.exists() else []
    # R script 7 skips the 3D "_agg" files superseded by "_agg_from_{fs,norm}"
    files = [f for f in files if not _STALE_3D_AGG.match(f.stem)]
    if not files:
        missing_notice("Shannon entropy")
        return
    per_patient = (
        st.radio(
            "Entropy",
            ["Pooled across patients", "Per patient"],
            horizontal=True,
            key="entropy_mode",
        )
        == "Per patient"
    )
    chosen = [
        f for f in files if f.stem.endswith("_per_patient_entropy") == per_patient
    ]
    frames = []
    for f in chosen:
        df = pd.read_parquet(f)
        df["stage_label"] = df["stage"].astype(str) if "stage" in df else "NA"
        m = re.search(r"_(agg_from_(fs|norm))_", f.stem)
        if m and "imaging_modality" in df:
            is_3d_agg = (df["imaging_modality"] == "3D") & (df["stage"] == "agg")
            df.loc[is_3d_agg, "stage_label"] = m.group(1)
        frames.append(df.assign(source_file=f.stem))
    if not frames:
        missing_notice("Shannon entropy")
        return
    df = pd.concat(frames, ignore_index=True)
    if "patient" in df:
        df = df.rename(columns={"patient": "patient_tumor"})
    explorer(
        df,
        f"entropy_{per_patient}",
        filters,
        kinds=["violin", "box", "histogram", "bar"],
        defaults={
            "kind": "box" if per_patient else "violin",
            "x": "patient_tumor" if per_patient else _first(df, "group_label"),
            "y": "entropy",
            "color": _first(df, "imaging_modality", "group_label"),
            "facet": "group_label" if per_patient else _first(df, "stage_label"),
        },
        title="Shannon entropy per feature",
    )


def kbet_section(filters: Filters) -> None:
    """kBET patient-batch rejection rate on DMSO wells (8.kbet_analysis)."""
    cache = TWO_D_VS_THREE_D_RESULTS / "kbet" / "cache"
    summaries = (
        sorted(cache.glob("*_dmso_patient_summary.parquet")) if cache.exists() else []
    )
    if not summaries:
        missing_notice("kBET")
        return
    summary = pd.concat([pd.read_parquet(f) for f in summaries], ignore_index=True)
    order = order_for("profile_type", list(summary["profile_type"])) or sorted(
        summary["profile_type"]
    )
    fig = go.Figure(
        [
            go.Bar(
                x=summary["profile_type"],
                y=summary["observed_rejection_rate"],
                marker_color="#882E8B",
                name="Observed",
                customdata=summary[["p_value"]],
                hovertemplate="%{x}<br>observed %{y:.3f}<br>p = %{customdata[0]:.3g}"
                "<extra></extra>",
            ),
            go.Scatter(
                x=summary["profile_type"],
                y=summary["expected_rejection_rate"],
                mode="markers",
                marker=dict(symbol="line-ew-open", size=40, color="gray"),
                name="Expected",
            ),
        ]
    )
    fig.update_xaxes(categoryorder="array", categoryarray=order, title="Profile type")
    fig.update_yaxes(range=[0, 1], title="Rejection rate")
    fig.update_layout(
        template="plotly_white",
        height=460,
        title="kBET (DMSO only): patient batch effect by modality "
        "(grey dash = expected rejection rate)",
    )
    _show(fig, "kbet_summary", "kbet_dmso_summary")

    stats = sorted(cache.glob("*_dmso_patient_stats.parquet"))
    if stats:
        df = pd.concat(
            [
                pd.read_parquet(f).assign(
                    profile_type=f.stem.removesuffix("_dmso_patient_stats")
                )
                for f in stats
            ],
            ignore_index=True,
        )
        fig = px.box(
            df,
            x="class",
            y="data",
            color="class",
            facet_col="profile_type",
            category_orders={"profile_type": order},
            labels={"class": "Test", "data": "Rejection rate"},
            title="kBET rejection rate per resampling (DMSO, patient batch)",
        )
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_yaxes(range=[0, 1])
        fig.update_layout(template="plotly_white", height=460, showlegend=False)
        _show(fig, "kbet_stats", "kbet_dmso_stats")
    st.dataframe(summary, hide_index=True, width="stretch")


def sparse_cca_section(filters: Filters) -> None:
    """Sparse canonical correlation between matched 2D and 3D profiles
    (9.sparse_cca_analysis / 10.plot_sparse_cca_results)."""
    cdir = TWO_D_VS_THREE_D_RESULTS / "sparse_cca"
    files = sorted(cdir.glob("*_canonical_scores.parquet")) if cdir.exists() else []
    if not files:
        missing_notice("sparse CCA")
        return
    all_pairs = cdir / "all_pairs_summary.parquet"
    if all_pairs.exists():
        summary = pd.read_parquet(all_pairs)
        y = _first(summary, "canonical_correlation", "cor")
        x = _first(summary, "slug", "label", "profile_pair")
        if x and y:
            fig = px.bar(
                summary,
                x=x,
                y=y,
                labels={y: "Canonical correlation (CC1)", x: "Profile pair"},
                title="Sparse CCA: 2D vs 3D canonical correlation per profile pair",
            )
            fig.update_layout(template="plotly_white", height=380)
            _show(fig, "cca_all", "sparse_cca_all_pairs")
    slugs = [f.name.removesuffix("_canonical_scores.parquet") for f in files]
    slug = st.selectbox(
        "Profile pair", slugs, key="cca_slug", format_func=humanize_label
    )
    scores = apply_global_filters(
        load_dataset(str(cdir / f"{slug}_canonical_scores.parquet")), filters
    )
    cors_path = cdir / f"{slug}_canonical_correlations.parquet"
    r_text = ""
    if cors_path.exists():
        cors = pd.read_parquet(cors_path)
        r_text = f" (r = {float(cors['canonical_correlation'].iloc[0]):.2f})"
    color = _first(scores, "patient_tumor", "treatment")
    fig = px.scatter(
        scores,
        x="CC1_2D",
        y="CC1_3D",
        color=color,
        trendline="ols" if _has_statsmodels() else None,
        trendline_scope="overall",
        trendline_color_override="black",
        hover_data=[c for c in ("treatment", "dose", "well") if c in scores],
        labels={"CC1_2D": "2D canonical score", "CC1_3D": "3D canonical score"},
        title=f"Sparse CCA: {humanize_label(slug)}{r_text}",
    )
    fig.update_layout(template="plotly_white", height=540)
    _show(fig, "cca_scores", f"sparse_cca_{slug}_score_scatter")

    top_n = st.slider("Top loadings", 5, 50, 20, key="cca_topn")
    cols = st.columns(2)
    for col, side in zip(cols, ("2d", "3d")):
        path = cdir / f"{slug}_loadings_{side}.parquet"
        if not path.exists():
            continue
        load = pd.read_parquet(path)
        load = load[load["weight"] != 0]
        load = load.reindex(load["weight"].abs().sort_values(ascending=False).index)
        load = load.head(top_n)
        fig = px.bar(
            load,
            x="weight",
            y="feature",
            orientation="h",
            category_orders={"feature": load["feature"].tolist()},
            title=f"{side.upper()} non-zero loadings ({len(load)} shown)",
        )
        fig.update_layout(
            template="plotly_white", height=max(360, 22 * len(load) + 120)
        )
        with col:
            _show(fig, f"cca_load_{side}", f"sparse_cca_{slug}_loadings_{side}")
    perm = cdir / f"{slug}_cca_permute_summary.parquet"
    if perm.exists():
        with st.expander("Penalty search (CCA.permute)"):
            st.dataframe(pd.read_parquet(perm), hide_index=True, width="stretch")


def _has_statsmodels() -> bool:
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        return False
    return True


TWO_D_VS_THREE_D_SECTIONS = {
    "2D vs 3D feature correlation": feature_correlation_2d3d_section,
    "mAP & cosine distance": map_distance_2d3d_section,
    "Shannon entropy": entropy_section,
    "kBET batch effect": kbet_section,
    "Sparse CCA": sparse_cca_section,
}


# ---------------------------------------------------------------------------
# 6.technical_platemap_analysis -- reads 1.EDA's PCA embeddings / cell counts
# ---------------------------------------------------------------------------
WELL_COLUMNS = ("Metadata_Well", "Metadata_Experiment_Well")
PATIENT_COLUMNS = (
    "Metadata_patient_tumor",
    "Metadata_Biology_PatientTumor",
    "Metadata_patient",
)
# single-cell embeddings carry the cell center, organoid ones the organoid center
Z_COLUMNS = ("Metadata_Location_Cell_CenterZ", "Metadata_Location_Organoid_CenterZ")


def _pca_files_with(*required_any: tuple[str, ...]) -> dict[str, object]:
    """PCA embedding files whose schema has PC0/PC1 plus one column from each
    of the ``required_any`` groups."""
    pdir = EDA_RESULTS / "pca"
    out = {}
    if not pdir.exists():
        return out
    for f in sorted(pdir.glob("*_embeddings.parquet")):
        names = set(pq.ParquetFile(f).schema_arrow.names)
        if {"PC0", "PC1"} <= names and all(names & set(g) for g in required_any):
            out[f.stem.removesuffix("_embeddings")] = f
    return out


def _pc_columns(path) -> list[str]:
    return [
        c for c in parquet_columns(str(path)) if c.startswith("PC") and c[2:].isdigit()
    ]


def pcs_per_well_section(filters: Filters) -> None:
    """Mean principal-component value per well on the plate layout
    (0.plot_PCs_per_well): a column / edge pattern points to a plate effect."""
    files = _pca_files_with(WELL_COLUMNS)
    if not files:
        missing_notice("PCA embeddings with a well column")
        return
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox(
        "Profile", list(files), key="ppw_file", format_func=humanize_label
    )
    path = files[name]
    names = parquet_columns(str(path))
    pcs = _pc_columns(path)
    pc = c2.selectbox("Component", pcs, key="ppw_pc")
    split = c3.radio(
        "Plates", ["All patients", "One per patient"], horizontal=True, key="ppw_split"
    )
    well = next(c for c in WELL_COLUMNS if c in names)
    patient = next((c for c in PATIENT_COLUMNS if c in names), None)
    df = load_dataset(str(path), tuple(c for c in (pc, well, patient) if c))
    df = apply_global_filters(df, filters)
    if df.empty:
        st.warning("No rows left after subsetting.")
        return
    panel = (
        "patient_tumor"
        if split == "One per patient" and "patient_tumor" in df
        else None
    )
    fig = well_plate_heatmap(
        df,
        "well",
        pc,
        title=(
            f"{humanize_label(name)}: mean "
            f"{pc_label(pc, load_explained_variance(path))} per well"
        ),
        colorbar_title=f"Mean {pc}",
        colorscale="RdBu_r",
        zmid=0,
        panel_col=panel,
    )
    _show(fig, "ppw", f"{name}_{pc}_per_well")


def pcs_vs_z_section(filters: Filters) -> None:
    """Principal components against cell depth in the stack
    (1.plot_PCs_against_z_dim): a strong trend means depth drives the profile."""
    files = _pca_files_with(Z_COLUMNS)
    # single-cell embeddings (cell Z) first: the organoid ones may have no Z values
    files = dict(
        sorted(
            files.items(),
            key=lambda kv: Z_COLUMNS[0] not in parquet_columns(str(kv[1])),
        )
    )
    if not files:
        missing_notice("PCA embeddings with a cell Z position")
        return
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox(
        "Profile", list(files), key="pvz_file", format_func=humanize_label
    )
    path = files[name]
    names = parquet_columns(str(path))
    pc = c2.selectbox("Component", _pc_columns(path), key="pvz_pc")
    split = c3.radio(
        "Panels", ["All patients", "One per patient"], horizontal=True, key="pvz_split"
    )
    z_raw = next(c for c in Z_COLUMNS if c in names)
    z = z_raw.removeprefix("Metadata_")
    patient = next((c for c in PATIENT_COLUMNS if c in names), None)
    treatment = next(
        (
            c
            for c in ("Metadata_treatment", "Metadata_Experiment_Treatment")
            if c in names
        ),
        None,
    )
    df = load_dataset(str(path), tuple(c for c in (pc, z_raw, patient, treatment) if c))
    if df[z].isna().all():
        st.info(f"This profile has no `{z}` values recorded; pick another one.")
        return
    df = apply_global_filters(df, filters).dropna(subset=[pc, z])
    if df.empty:
        st.warning("No rows left after subsetting.")
        return
    facet = (
        "patient_tumor"
        if split == "One per patient" and "patient_tumor" in df
        else None
    )
    r = df[[pc, z]].corr().iloc[0, 1]
    pc_name = pc_label(pc, load_explained_variance(path))
    fig = px.scatter(
        _sample(df),
        x=z,
        y=pc,
        facet_col=facet,
        facet_col_wrap=4 if facet else 0,
        opacity=0.2,
        render_mode="webgl",
        labels={
            z: z.replace("Location_", "").replace("_", " "),
            pc: pc_name,
        },
        title=f"{humanize_label(name)}: {pc_name} vs Z (overall r = {r:.2f})",
    )
    fig.update_traces(marker=dict(size=3, color="#333333"))
    if facet:
        per = df.groupby(facet)[[pc, z]].apply(lambda g: g[pc].corr(g[z]))
        fig.for_each_annotation(
            lambda a: a.update(
                text=f"{a.text.split('=')[-1]} (r = {per.get(a.text.split('=')[-1], np.nan):.2f})"
            )
        )
        fig.update_xaxes(matches=None, showticklabels=True)
    n = df[facet].nunique() if facet else 1
    fig.update_layout(template="plotly_white", height=max(480, 280 * -(-n // 4)))
    _show(fig, "pvz", f"{name}_{pc}_vs_z")


COUNT_METRICS = [
    "total_cells",
    "n_organoids",
    "mean_cells_per_organoid",
    "total_cells_normalized_per_FOV",
    "total_number_of_FOVs",
]


def counts_per_well_section(filters: Filters) -> None:
    """3D cell / organoid counts per well on the plate layout
    (2.plot_counts_per_well_platemap; the 2D panels read raw profiles, which
    the app does not ship)."""
    path = EDA_RESULTS / "cell_counts" / "organoid_cell_counts.parquet"
    if not path.exists():
        missing_notice("per-well cell counts")
        return
    df = apply_global_filters(load_dataset(str(path)), filters)
    if df.empty or "well" not in df:
        st.warning("No rows left after subsetting.")
        return
    c1, c2 = st.columns(2)
    metrics = [m for m in COUNT_METRICS if m in df] or [
        c for c in df.select_dtypes("number").columns if c != "dose"
    ]
    metric = c1.selectbox(
        "Count", metrics, key="cpw_metric", format_func=humanize_label
    )
    split = c2.radio(
        "Plates", ["One per patient", "All patients"], horizontal=True, key="cpw_split"
    )
    fig = well_plate_heatmap(
        df,
        "well",
        metric,
        title=f"3D {humanize_label(metric)} per well",
        colorbar_title=humanize_label(metric),
        panel_col="patient_tumor" if split == "One per patient" else None,
    )
    _show(fig, "cpw", f"counts_per_well_{metric}")


PLATE_LAYOUT_SECTIONS = {
    "PCs per well": pcs_per_well_section,
    "PCs vs Z depth": pcs_vs_z_section,
    "Counts per well": counts_per_well_section,
}


# ---------------------------------------------------------------------------
# 7.treatment_predictive_model
# ---------------------------------------------------------------------------
def _tpm(stem: str) -> pd.DataFrame | None:
    path = TREATMENT_MODEL_RESULTS / f"{stem}.parquet"
    if not path.exists():
        return None
    return load_dataset(str(path))


def _training_curve(df: pd.DataFrame, title: str, facet: str | None, key: str):
    long = df.melt(
        id_vars=[c for c in df.columns if c not in ("train_loss", "val_loss")],
        value_vars=[c for c in ("train_loss", "val_loss") if c in df],
        var_name="loss_type",
        value_name="loss",
    )
    fig = px.line(
        long,
        x="epoch",
        y="loss",
        color="loss_type",
        facet_col=facet,
        facet_col_wrap=4 if facet else 0,
        color_discrete_map={"train_loss": "#3B6FA0", "val_loss": "#E08214"},
        labels={"epoch": "Epoch", "loss": "Loss", "loss_type": ""},
        title=title,
    )
    if facet:
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_yaxes(matches=None, showticklabels=True)
    n = long[facet].nunique() if facet else 1
    fig.update_layout(template="plotly_white", height=max(420, 240 * -(-n // 4)))
    _show(fig, key, key)


def _patient_label(patient: pd.Series) -> pd.Series:
    tumor_type = patient.astype(str).map(patient_tumor_types()).fillna("?")
    return patient.astype(str) + " (" + tumor_type + ")"


def binary_control_section(filters: Filters) -> None:
    """Per-patient DMSO vs Staurosporine classifier, then scored on every
    treatment (1-5: train, evaluate, plot performance, infer, plot inference)."""
    curves = _tpm("binary_mlp_control_training_curves")
    pr = _tpm("binary_mlp_control_pr_curve_points")
    inference_path = (
        TREATMENT_MODEL_RESULTS / "binary_mlp_control_all_treatments_inference.parquet"
    )
    per_pt = _tpm("binary_mlp_control_per_patient_treatment_summary")
    if all(x is None for x in (curves, pr, per_pt)) and not inference_path.exists():
        missing_notice("binary control classifier")
        return

    if curves is not None:
        st.markdown("#### Training curves")
        facet = _first(curves, "patient_tumor")
        if facet:
            curves = curves.assign(**{facet: _patient_label(curves[facet])})
        _training_curve(
            apply_global_filters(curves, filters),
            "Per-patient binary MLP control classifier training curves",
            facet,
            "bin_curves",
        )

    if pr is not None:
        st.markdown("#### Precision-recall")
        pr = pr[~pr["series"].astype(str).str.contains("CQ1")]
        pooled = pr["series"] == "pooled"
        pr = pr.assign(
            label=np.where(
                pooled,
                "pooled",
                _patient_label(pr["series"]),
            )
            + " (AP="
            + pr["average_precision"].map("{:.2f}".format)
            + ")"
        )
        fig = px.line(
            pr.sort_values(["series", "recall"]),
            x="recall",
            y="precision",
            color="label",
            labels={"recall": "Recall", "precision": "Precision", "label": ""},
            title="DMSO vs. Staurosporine classifier precision-recall curves",
        )
        for trace in fig.data:
            if trace.name.startswith("pooled"):
                trace.line.width = 4
                trace.line.color = "black"
            else:
                trace.line.width = 1.5
                trace.opacity = 0.7
        fig.update_layout(template="plotly_white", height=560)
        _show(fig, "bin_pr", "binary_mlp_control_pr_curves")

    summary = _tpm("binary_mlp_control_evaluation_summary")
    if summary is not None:
        with st.expander("Evaluation summary"):
            st.dataframe(summary, hide_index=True, width="stretch")

    if inference_path.exists():
        st.markdown("#### Predicted cytotoxic probability on every treatment")
        subpanel_background("binary_inference")
        names = parquet_columns(str(inference_path))
        keep = [
            c
            for c in names
            if c
            in (
                "Metadata_Experiment_Treatment",
                "Metadata_Biology_PatientTumor",
                "Metadata_Experiment_Dose",
                "Metadata_predicted_cytotoxic_probability",
                "Metadata_distance_from_dmso_centroid",
            )
        ]
        inf = local_subset(
            apply_global_filters(
                load_dataset(str(inference_path), tuple(keep)), filters
            ),
            "bin_inf",
        )
        if not inf.empty:
            prob = "predicted_cytotoxic_probability"
            order = inf.groupby("treatment")[prob].median().sort_values().index.tolist()
            fig = px.violin(
                _sample(inf, 200_000),
                x="treatment",
                y=prob,
                box=True,
                points=False,
                category_orders={"treatment": order},
                labels={
                    "treatment": "Treatment",
                    prob: "Predicted cytotoxic probability",
                },
                title="Predicted cytotoxic probability per cell, by treatment",
            )
            fig.update_traces(fillcolor="#b3b3b3", line_color="#555555")
            fig.add_hline(y=0.5, line_dash="dash", line_color="grey")
            fig.update_layout(template="plotly_white", height=520)
            _show(fig, "bin_violin", "binary_mlp_control_probability_by_treatment")

            dist = "distance_from_dmso_centroid"
            if dist in inf:
                fig = px.scatter(
                    _sample(inf),
                    x=dist,
                    y=prob,
                    color="treatment",
                    facet_col="treatment",
                    facet_col_wrap=5,
                    opacity=0.3,
                    render_mode="webgl",
                    color_discrete_map=_treatment_colors(inf["treatment"]),
                    category_orders={"treatment": order},
                    labels={
                        dist: "Distance from DMSO centroid",
                        prob: "P(cytotoxic)",
                    },
                    title="Predicted cytotoxic probability vs. distance from DMSO",
                )
                fig.update_traces(marker=dict(size=3))
                fig.add_hline(y=0.5, line_dash="dash", line_color="grey")
                fig.update_xaxes(matches=None)
                fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
                n = inf["treatment"].nunique()
                fig.update_layout(
                    template="plotly_white",
                    height=max(500, 220 * -(-n // 5)),
                    showlegend=False,
                )
                _show(
                    fig, "bin_dist", "binary_mlp_control_probability_vs_dmso_distance"
                )

    if per_pt is not None:
        per_pt = apply_global_filters(per_pt, filters)
        value = _first(per_pt, "predicted_cytotoxic_probability_mean")
        if value and not per_pt.empty:
            per_pt = per_pt.assign(
                tumor_order=per_pt["tumor_type"].map(
                    {t: i for i, t in enumerate(["cNF", "pNF", "MPNST", "Other"])}
                ),
                patient_label=_patient_label(per_pt["patient_tumor"]),
            ).sort_values(["tumor_order", "patient_tumor"])
            grid = per_pt.pivot_table(
                index="patient_label",
                columns="treatment",
                values=value,
                aggfunc="first",
                sort=False,
            )
            fig = matrix_heatmap(
                grid,
                title="Mean predicted cytotoxic probability per patient and treatment",
                colorbar_title="Mean<br>P(cytotoxic)",
                colorscale="RdBu_r",
                zmid=0.5,
                show_values=True,
            )
            fig.update_traces(zmin=0, zmax=1)
            fig.update_layout(height=max(420, 34 * len(grid) + 220))
            _show(fig, "bin_heat", "binary_mlp_control_heatmap")


def _multiclass_section(prefix: str, predictions_stem: str, label: str, key: str):
    curve = _tpm(f"{prefix}_training_curve")
    top_k = _tpm(f"{prefix}_top_k_accuracy")
    report = _tpm(f"{prefix}_classification_report")
    preds = _tpm(f"{prefix}_{predictions_stem}")
    if all(x is None for x in (curve, top_k, report, preds)):
        missing_notice(f"{label} classifier")
        return

    if curve is not None:
        st.markdown("#### Training curve")
        _training_curve(curve, f"{label} MLP training curve", None, f"{key}_curve")

    cols = st.columns(2)
    if top_k is not None:
        split = _first(top_k, "split")
        fig = px.bar(
            top_k.assign(k=top_k["k"].astype(str)),
            x="k",
            y="top_k_accuracy",
            color=split,
            barmode="group",
            text_auto=".2f",
            labels={"k": "k", "top_k_accuracy": "Top-k accuracy"},
            title=f"{label} top-k accuracy",
        )
        if not split:
            fig.update_traces(marker_color="#3B6FA0")
        fig.update_yaxes(range=[0, 1.05])
        fig.update_layout(template="plotly_white", height=420)
        with cols[0]:
            _show(fig, f"{key}_topk", f"{prefix}_top_k_accuracy")
    if report is not None:
        class_col = _first(report, "class")
        f1 = _first(report, "f1-score", "f1_score")
        if class_col and f1:
            per_class = report[
                ~report[class_col]
                .astype(str)
                .isin(["macro avg", "weighted avg", "accuracy"])
            ]
            split = _first(per_class, "split")
            order_df = per_class[per_class[split] == "test"] if split else per_class
            order = (
                order_df.sort_values(f1, ascending=False)[class_col]
                .astype(str)
                .tolist()
            )
            fig = px.bar(
                per_class,
                x=class_col,
                y=f1,
                color=split or f1,
                barmode="group",
                category_orders={class_col: order},
                color_continuous_scale="Viridis",
                labels={class_col: "", f1: "F1 score"},
                title=f"{label} per-class F1",
            )
            fig.update_xaxes(tickangle=-60)
            fig.update_yaxes(range=[0, 1])
            fig.update_layout(template="plotly_white", height=420)
            with cols[1]:
                _show(fig, f"{key}_f1", f"{prefix}_per_class_f1")

    if preds is not None:
        st.markdown("#### Confusion matrix")
        subpanel_background("confusion_matrix")
        true, pred = _first(preds, "true_label"), _first(preds, "predicted_label")
        if not true or not pred:
            st.info("Prediction table has no true/predicted label columns.")
            return
        split = _first(preds, "split")
        c1, c2 = st.columns(2)
        if split:
            splits = sorted(preds[split].astype(str).unique())
            chosen = c1.radio(
                "Split",
                splits,
                index=splits.index("test") if "test" in splits else 0,
                horizontal=True,
                key=f"{key}_cm_split",
            )
            preds = preds[preds[split].astype(str) == chosen]
        value = c2.radio(
            "Color by",
            ["Row fraction", "Count"],
            horizontal=True,
            key=f"{key}_cm_value",
        )
        levels = sorted(set(preds[true].astype(str)) | set(preds[pred].astype(str)))
        counts = pd.crosstab(preds[true].astype(str), preds[pred].astype(str)).reindex(
            index=levels, columns=levels, fill_value=0
        )
        grid = (
            counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
            if value == "Row fraction"
            else counts
        )
        fig = matrix_heatmap(
            grid,
            title=f"{label} confusion matrix ({value.lower()})",
            colorbar_title=value,
            show_values=len(levels) <= 40,
        )
        fig.update_traces(
            texttemplate="%{z:.2f}" if value == "Row fraction" else "%{z:.0f}"
        )
        fig.update_xaxes(title_text="Predicted")
        fig.update_yaxes(title_text="True")
        fig.update_layout(height=max(520, 24 * len(levels) + 240))
        _show(fig, f"{key}_cm", f"{prefix}_confusion_matrix")
        accuracy = float((preds[true].astype(str) == preds[pred].astype(str)).mean())
        st.caption(f"Overall accuracy: {accuracy:.1%} over {len(preds):,} cells")


def treatment_dose_section(filters: Filters) -> None:
    _multiclass_section(
        "multiclass_mlp_treatment_dose", "test_predictions", "Treatment+dose", "tdose"
    )


def target_section(filters: Filters) -> None:
    _multiclass_section("multiclass_mlp_target", "predictions", "Target/MOA", "target")


# elastic-net feature importances (7.treatment_predictive_model steps 17-18);
# only the columns the section draws, to keep the cached table small
_IMPORTANCE_COLUMNS = (
    "Metadata_feature",
    "Metadata_compartment",
    "Metadata_channel",
    "Metadata_feature_type",
    "Metadata_model_type",
    "Metadata_task",
    "Metadata_model",
    "Metadata_model_scope",
    "Metadata_Biology_PatientTumor",
    "coefficient",
    "importance",
    "rank",
    "fold_agreement",
    "shuffled_max_importance",
    "n_selected",
    "alpha",
    "l1_ratio",
    "p_predicted",
    "p_predicted_no_skill",
    "p_predicted_shuffled",
    "average_precision",
    "average_precision_no_skill",
    "average_precision_shuffled",
)
_IMPORTANCE_TASKS = {
    "target": "Target / MOA vs DMSO",
    "treatment": "Treatment + dose vs DMSO",
    "cytotoxic": "Cytotoxic vs DMSO",
    "meki": "MEKi vs DMSO",
}
# the score each model type is judged by: one-vs-DMSO models by the share of
# their class's test cells they call that class, binary models by PR AUC
_IMPORTANCE_SCORES = {
    "one_vs_dmso": ("p_predicted", "share of its class's test cells called that class"),
    "binary": ("average_precision", "test PR AUC"),
}


def _importance_files() -> dict[str, str]:
    """Profile set -> its elastic-net feature importances (step 17), if any."""
    if not TREATMENT_MODEL_RESULTS.exists():
        return {}
    files = TREATMENT_MODEL_RESULTS.glob("*/elastic_net/feature_importances.parquet")
    return {f.parent.parent.name: str(f) for f in sorted(files)}


@st.cache_data(show_spinner="Loading feature importances...", max_entries=1)
def _load_importances(path: str) -> pd.DataFrame:
    """Selected features only: a coefficient of 0 means the feature is unused."""
    df = load_dataset(path, columns=_IMPORTANCE_COLUMNS)
    return df[df["importance"] > 0].reset_index(drop=True)


def _model_name(model: str) -> str:
    """Treatment models are "<drug>_<dose>"; show "<drug> <dose> uM"."""
    drug, _, dose = str(model).rpartition("_")
    if drug and re.fullmatch(r"[0-9.]+", dose):
        return f"{drug} {float(dose):g} uM"
    return str(model)


def feature_importance_section(filters: Filters) -> None:
    """The features each elastic net uses to tell treated cells from DMSO cells."""
    files = _importance_files()
    if not files:
        missing_notice("elastic-net feature importances")
        return
    c1, c2, c3 = st.columns(3)
    sets = list(files)
    profile_set = c1.selectbox(
        "Profile set",
        sets,
        index=sets.index("zedprofiler_sc_3D") if "zedprofiler_sc_3D" in sets else 0,
        key="fi_profile_set",
        format_func=humanize_label,
    )
    df = _load_importances(files[profile_set])
    tasks = [t for t in _IMPORTANCE_TASKS if t in set(df["task"])]
    task = c2.selectbox(
        "Model", tasks, key="fi_task", format_func=_IMPORTANCE_TASKS.get
    )
    df = df[df["task"] == task]
    models = sorted(df["model"].astype(str).unique())
    model = c3.selectbox(
        "Positive class", models, key="fi_model", format_func=_model_name
    )
    df = df[df["model"].astype(str) == model]
    # sidebar filters apply to the per-patient models, never to the pooled one
    per_patient = apply_global_filters(df[df["model_scope"] == "per_patient"], filters)
    patients = sorted(per_patient["patient_tumor"].astype(str).unique())
    scope = st.radio(
        "Trained on",
        ["All patients", *patients],
        horizontal=True,
        key="fi_scope",
    )
    if scope == "All patients":
        rows = df[df["model_scope"] == "all_patients"]
    else:
        rows = per_patient[per_patient["patient_tumor"].astype(str) == scope]
    if rows.empty:
        st.info("This model selected no features.")
        return
    name = (
        f"{_model_name(model)} ({scope.lower() if scope == 'All patients' else scope})"
    )

    # a model that does not beat its shuffled-feature versions has meaningless weights
    model_row = rows.iloc[0]
    score_col, score_label = _IMPORTANCE_SCORES[str(model_row["model_type"])]
    score = model_row[score_col]
    shuffled = model_row[f"{score_col}_shuffled"]
    no_skill = model_row[f"{score_col}_no_skill"]
    st.caption(
        f"Model {score_label}: **{score:.2f}** (shuffled features: {shuffled:.2f}, "
        f"no skill: {no_skill:.2f}). {int(model_row['n_selected'])} features selected "
        f"(alpha = {model_row['alpha']:.3g}, L1 ratio = {model_row['l1_ratio']:.2f})."
    )
    if not score > shuffled:
        st.warning(
            "This model does not beat its shuffled-feature versions, so its "
            "feature importances mean nothing.",
            icon="⚠️",
        )

    st.markdown("#### Top features")
    subpanel_background("feature_importance_top")
    n_top = st.slider("Features shown", 5, 50, 20, key="fi_n_top")
    top = rows.nsmallest(n_top, "rank").sort_values("rank", ascending=False)
    colour_by = st.radio(
        "Colour by",
        ["compartment", "channel", "feature_type"],
        horizontal=True,
        key="fi_colour",
        format_func=humanize_label,
    )
    levels = sorted(top[colour_by].astype(str).unique())
    fig = px.bar(
        top,
        x="coefficient",
        y="feature",
        color=colour_by,
        orientation="h",
        color_discrete_map=palette_for(colour_by, levels),
        category_orders={colour_by: levels},
        hover_data=["channel", "feature_type", "rank", "fold_agreement"],
        labels={
            "coefficient": "Coefficient (log-odds of treated per SD)",
            "feature": "",
            "fold_agreement": "fold sign agreement",
        },
        title=f"Top {len(top)} features: {name}",
    )
    noise = float(model_row["shuffled_max_importance"])
    for x in (-noise, noise):
        fig.add_vline(x=x, line_dash="dot", line_color="grey")
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(template="plotly_white", height=max(420, 22 * len(top) + 160))
    _show(fig, "fi_top", f"feature_importances_{profile_set}_{task}_{model}")
    st.caption(
        "Positive: higher in treated cells than in DMSO cells, given the other "
        "features. Dotted lines: the largest coefficient a shuffled-feature model "
        "reaches, i.e. the size that noise reaches."
    )

    st.markdown("#### Where in the feature space")
    subpanel_background("feature_importance_space")
    grid = rows.pivot_table(
        index="compartment",
        columns="channel",
        values="importance",
        aggfunc="sum",
        fill_value=0,
    )
    grid = grid / grid.to_numpy().sum()
    fig = matrix_heatmap(
        grid,
        title=f"Share of total importance: {name}",
        colorbar_title="Share",
        show_values=True,
    )
    _show(fig, "fi_space", f"feature_importance_space_{profile_set}_{task}_{model}")

    if scope == "All patients" and not per_patient.empty:
        st.markdown("#### Same features in each patient's model")
        subpanel_background("feature_importance_patients")
        features = rows.nsmallest(n_top, "rank")["feature"].tolist()
        # a feature a patient's model did not select has a coefficient of 0
        grid = (
            per_patient[per_patient["feature"].isin(features)]
            .pivot_table(index="feature", columns="patient_tumor", values="coefficient")
            .reindex(index=features)
            .fillna(0)
        )
        fig = matrix_heatmap(
            grid,
            title=f"Coefficients of the all-patient top features, per patient: "
            f"{_model_name(model)}",
            colorbar_title="Coefficient",
            colorscale="RdBu_r",
            zmid=0,
        )
        _show(
            fig,
            "fi_patients",
            f"feature_importance_patients_{profile_set}_{task}_{model}",
        )

    with st.expander("Table"):
        st.dataframe(
            rows.sort_values("rank")[
                [
                    "rank",
                    "feature",
                    "compartment",
                    "channel",
                    "feature_type",
                    "coefficient",
                    "fold_agreement",
                ]
            ],
            hide_index=True,
            width="stretch",
        )


def model_tables_section(filters: Filters) -> None:
    """Every table in model_results, for plots the sections above don't draw.

    Tables are in ``<profile set>/<model family>/`` (or a comparison folder),
    so they are listed by their path relative to model_results.
    """
    files = (
        sorted(TREATMENT_MODEL_RESULTS.rglob("*.parquet"))
        if TREATMENT_MODEL_RESULTS.exists()
        else []
    )
    if not files:
        missing_notice("treatment prediction results")
        return
    tables = {
        f.relative_to(TREATMENT_MODEL_RESULTS).with_suffix("").as_posix(): f
        for f in files
    }
    name = st.selectbox(
        "Table",
        list(tables),
        key="tpm_table",
        format_func=lambda t: " / ".join(humanize_label(p) for p in t.split("/")),
    )
    df = load_dataset(str(tables[name]))
    key = re.sub(r"[^A-Za-z0-9_]", "_", name)
    explorer(df, f"tpm_{key}", filters, defaults=auto_defaults(df), title=name)


TREATMENT_PREDICTION_SECTIONS = {
    "Binary control classifier": binary_control_section,
    "Treatment + dose classifier": treatment_dose_section,
    "Target / MOA classifier": target_section,
    "Elastic-net feature importances": feature_importance_section,
    "All model tables": model_tables_section,
}
