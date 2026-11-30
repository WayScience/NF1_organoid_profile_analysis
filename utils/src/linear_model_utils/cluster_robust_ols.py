"""Object-level OLS with well-clustered inference, vectorized over features.

Every object (single cell or organoid) is one observation. Treatment and the
well-level count covariates are constant within a well, and objects of one well
share its plating, organoid and imaging, so their residuals are correlated.

Primary standard errors (``se``, ``pvalue``): the OLS coefficients are kept, and
their variance uses an exchangeable within-well residual covariance,
sigma_w^2 I + sigma_b^2 J per well, with the within-well (sigma_w^2) and
between-well (sigma_b^2) residual variances estimated by ANOVA moments pooled
over every well of the fit; t reference with (wells - parameters) df. Pooling
over all wells keeps the variance stable when a term is informed by few wells.

Also returned: the CR2 (Bell-McCaffrey) cluster-robust variance with
Bell-McCaffrey df (``se_cr2``, ``pvalue_cr2``; conservative with ~2 treated
wells), and the naive object-level OLS standard errors (every object an
independent replicate; ``se_ols``, ``pvalue_ols``), for comparison only.

All features that share one set of non-missing objects share one design
matrix, so the coefficients, sums of squares and sandwich variances are
computed for all of them at once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# a cluster whose leverage on the fit is ~1 cannot be bias-corrected (CR2)
MAX_CLUSTER_LEVERAGE = 1 - 1e-8

STAT_KEYS = (
    "rsquared",
    "rsquared_adj",
    "fvalue",
    "residual_ss",
    "residual_variance",
    "total_ss",
    "explained_ss",
)
TERM_KEYS = (
    "coefficient",
    "se",
    "statistic",
    "df",
    "pvalue",
    "term_sum_sq",
    "se_cr2",
    "df_cr2",
    "pvalue_cr2",
    "se_ols",
    "pvalue_ols",
)


def fit_ols_clustered(
    design: np.ndarray,
    values: np.ndarray,
    clusters: np.ndarray,
    test_columns: list[int],
) -> dict:
    """Fit y ~ design for many features with no missing values.

    Parameters
    ----------
    design : np.ndarray
        Design matrix (objects x parameters), intercept in column 0.
    values : np.ndarray
        Feature values (objects x features), no missing values.
    clusters : np.ndarray
        Integer cluster (well) index of each object, 0 .. n_clusters - 1.
    test_columns : list[int]
        Columns of ``design`` whose coefficients are tested.

    Returns
    -------
    dict
        ``status`` ("ok"; "ok_no_cr2" when one cluster fully determines a
        coefficient, so only the CR2 columns are missing; or
        "rank_deficient"),
        ``intercept`` and the model statistics in STAT_KEYS (arrays over
        features), ``terms``: {column: {key in TERM_KEYS: array over
        features}}, and ``residuals`` (objects x features, None unless ok).
        ``term_sum_sq`` is the type II sum of squares of a single-column
        term (beta^2 / [(X'X)^-1]_jj).
    """
    n_obs, n_params = design.shape
    n_features = values.shape[1]
    n_clusters = int(clusters.max()) + 1
    empty = np.full(n_features, np.nan)
    result = {
        "status": "ok",
        "intercept": empty,
        "residuals": None,
        **dict.fromkeys(STAT_KEYS, empty),
        "terms": {col: dict.fromkeys(TERM_KEYS, empty) for col in test_columns},
    }
    if n_obs <= n_params or np.linalg.matrix_rank(design) < n_params:
        return result | {"status": "rank_deficient"}

    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ (design.T @ values)
    residuals = values - design @ beta
    ssr = (residuals**2).sum(axis=0)
    sst = ((values - values.mean(axis=0)) ** 2).sum(axis=0)
    df_resid = n_obs - n_params
    df_model = n_params - 1
    mse = ssr / df_resid
    with np.errstate(divide="ignore", invalid="ignore"):
        rsquared = 1 - ssr / sst
        rsquared_adj = 1 - (1 - rsquared) * (n_obs - 1) / df_resid
        fvalue = ((sst - ssr) / df_model) / mse

    # CR2: A_c = (I - H_cc)^(-1/2), applied through the eigen-decomposition of
    # the p x p matrix (X_c L)'(X_c L), L L' = (X'X)^-1
    weights = design @ xtx_inv[:, test_columns]  # objects x tested terms
    chol = np.linalg.cholesky(xtx_inv)
    n_tests = len(test_columns)
    scores = np.zeros((n_clusters, n_tests, n_features))
    adjusted_weights = np.zeros((n_tests, n_obs, n_clusters))
    order = np.argsort(clusters, kind="stable")
    bounds = np.searchsorted(clusters[order], np.arange(n_clusters + 1))
    # CR2 is undefined when one cluster fully determines a coefficient; only
    # the CR2 columns are then missing, the primary test does not need it
    cr2_ok = True
    for cluster in range(n_clusters):
        idx = order[bounds[cluster] : bounds[cluster + 1]]
        z_c = design[idx] @ chol
        eigvals, eigvecs = np.linalg.eigh(z_c.T @ z_c)
        keep = eigvals > 1e-12
        if np.any(eigvals[keep] > MAX_CLUSTER_LEVERAGE):
            cr2_ok = False
            break
        u_c = z_c @ eigvecs[:, keep] / np.sqrt(eigvals[keep])
        shrink = 1 / np.sqrt(1 - eigvals[keep]) - 1
        w_c = weights[idx]
        a_w_c = w_c + u_c @ (shrink[:, None] * (u_c.T @ w_c))  # A_c w_c
        adjusted_weights[:, idx, cluster] = a_w_c.T
        scores[cluster] = a_w_c.T @ residuals[idx]

    # exchangeable residual covariance: ANOVA moments on the OLS residuals
    sizes = np.bincount(clusters, minlength=n_clusters).astype(float)
    cluster_sums = np.zeros((n_clusters, n_features))
    np.add.at(cluster_sums, clusters, residuals)
    cluster_means = cluster_sums / sizes[:, None]
    within_ss = ssr - (sizes[:, None] * cluster_means**2).sum(axis=0)
    df_between = n_clusters - n_params
    sigma_w2 = within_ss / max(n_obs - n_clusters, 1)
    size_0 = (n_obs - (sizes**2).sum() / n_obs) / max(n_clusters - 1, 1)
    if df_between > 0:
        between_ms = (sizes[:, None] * cluster_means**2).sum(axis=0) / df_between
        sigma_b2 = np.clip((between_ms - sigma_w2) / size_0, 0, None)
    else:
        sigma_b2 = np.full(n_features, np.nan)

    terms = {}
    for k, col in enumerate(test_columns):
        coefficient = beta[col]
        se_cr2 = np.sqrt((scores[:, k] ** 2).sum(axis=0))
        w_k = weights[:, k]
        weight_sums = np.bincount(clusters, weights=w_k, minlength=n_clusters)
        se = np.sqrt(sigma_w2 * (w_k**2).sum() + sigma_b2 * (weight_sums**2).sum())
        # Bell-McCaffrey df: G = (I - H)[A_c w_c], df = tr(G'G)^2 / ||G'G||_F^2
        if cr2_ok:
            g_matrix = adjusted_weights[k] - design @ (
                xtx_inv @ (design.T @ adjusted_weights[k])
            )
            gram = g_matrix.T @ g_matrix
            bm_df = np.trace(gram) ** 2 / (gram**2).sum()
        else:
            se_cr2, bm_df = np.full(n_features, np.nan), np.nan
        se_ols = np.sqrt(mse * xtx_inv[col, col])
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = coefficient / se
            statistic_cr2 = coefficient / se_cr2
            terms[col] = {
                "coefficient": coefficient,
                "se": se,
                "statistic": statistic,
                "df": np.full(n_features, float(df_between)),
                "pvalue": 2 * stats.t.sf(np.abs(statistic), df=max(df_between, 1))
                if df_between > 0
                else np.full(n_features, np.nan),
                "term_sum_sq": coefficient**2 / xtx_inv[col, col],
                "se_cr2": se_cr2,
                "df_cr2": np.full(n_features, bm_df),
                "pvalue_cr2": 2 * stats.t.sf(np.abs(statistic_cr2), df=bm_df),
                "se_ols": se_ols,
                "pvalue_ols": 2 * stats.t.sf(np.abs(coefficient / se_ols), df=df_resid),
            }
    return result | {
        "status": "ok" if cr2_ok else "ok_no_cr2",
        "intercept": beta[0],
        "residuals": residuals,
        "rsquared": rsquared,
        "rsquared_adj": rsquared_adj,
        "fvalue": fvalue,
        "residual_ss": ssr,
        "residual_variance": mse,
        "total_ss": sst,
        "explained_ss": sst - ssr,
        "terms": terms,
    }


def fit_features_clustered(
    design: np.ndarray,
    values: np.ndarray,
    cluster_ids: np.ndarray,
    test_columns: list[int],
    feature_names: list[str],
    term_names: dict[int, str],
    return_residuals: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Fit every feature, grouping features by their missing-value pattern.

    Parameters
    ----------
    design : np.ndarray
        Design matrix (objects x parameters), intercept in column 0, no
        missing values.
    values : np.ndarray
        Feature values (objects x features); missing values are dropped
        from that feature's fit only.
    cluster_ids : np.ndarray
        Cluster (well) label of each object, any hashable values.
    test_columns : list[int]
        Columns of ``design`` whose coefficients are tested.
    feature_names : list[str]
        Name of each column of ``values``.
    term_names : dict[int, str]
        Term name of each tested column, used in the ``term`` column.
    return_residuals : bool
        Also return the residuals of each feature (for follow-up models).

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Long-form results, one row per feature x term, with the model
        statistics, the term statistics, ``status``, ``n_objects`` and
        ``n_clusters``; and {feature: (object mask, residuals)} when
        ``return_residuals`` is set (else empty).
    """
    missing = np.isnan(values)
    pattern_keys = pd.Series(
        [
            missing[:, j].tobytes() if missing[:, j].any() else b""
            for j in range(values.shape[1])
        ]
    )
    frames, residual_map = [], {}
    for feature_idx in pattern_keys.groupby(pattern_keys).groups.values():
        feature_idx = np.asarray(feature_idx)
        keep = ~missing[:, feature_idx[0]]
        if keep.sum() == 0:
            continue
        clusters = pd.factorize(cluster_ids[keep])[0]
        fit = fit_ols_clustered(
            design[keep], values[keep][:, feature_idx], clusters, test_columns
        )
        names = np.asarray(feature_names)[feature_idx]
        model_columns = {
            "feature": names,
            "status": fit["status"],
            "n_objects": int(keep.sum()),
            "n_clusters": int(clusters.max()) + 1,
            "intercept": fit["intercept"],
            **{key: fit[key] for key in STAT_KEYS},
        }
        for col in test_columns:
            frames.append(
                pd.DataFrame(
                    {"term": term_names[col], **model_columns, **fit["terms"][col]}
                )
            )
        if return_residuals and fit["residuals"] is not None:
            for j, name in enumerate(names):
                residual_map[name] = (keep, fit["residuals"][:, j])
    results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return results, residual_map
