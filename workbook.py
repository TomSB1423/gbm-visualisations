import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


# ── Imports ────────────────────────────────────────────────────────────────────
@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    import shap
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    from evoc import EVoC
    from wigglystuff import ParallelCoordinates, Treemap
    return (
        EVoC, ParallelCoordinates, Treemap,
        lgb, mo, np, pl, plt,
        r2_score, shap, train_test_split,
    )


# ── Title & intro ──────────────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        # Nested Clusters with EVoC — LightGBM / SHAP Edition

        Inspired by [koaning/notebooks/evoc-fashion.py](https://github.com/koaning/notebooks/blob/main/evoc-fashion.py),
        this notebook applies the same idea to **model explanations** instead of image embeddings:

        1. **Synthetic housing data** — 6,000 samples, 8 features  
        2. **LightGBM regressor** — predicts median house value  
        3. **SHAP values** — one 8-D explanation vector per test sample  
        4. **EVoC** — finds a nested cluster hierarchy in SHAP space  
        5. **`wigglystuff` widgets** — explore that hierarchy interactively

        The key insight: houses explained *similarly* by the model (same features driving the
        prediction in the same direction) land in the same EVoC cluster — regardless of their
        raw feature values.

        **Try it:**  
        &nbsp;&nbsp;• Brush axes in the parallel coordinates to filter samples  
        &nbsp;&nbsp;• Add EVoC cluster axes (c0 / c1 / c2) and brush those too  
        &nbsp;&nbsp;• Hover the treemap to drill into a cluster and see its SHAP fingerprint
        """
    )
    return


# ── Synthetic dataset ──────────────────────────────────────────────────────────
@app.cell
def _(np, train_test_split):
    _rng = np.random.default_rng(42)
    _N   = 6_000

    feature_names = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
    ]

    # Correlated features that mirror the real California Housing distribution
    _med_inc    = np.clip(_rng.lognormal(1.5, 0.8, _N), 0.5, 15.0)
    _house_age  = _rng.uniform(1, 52, _N)
    _ave_rooms  = np.clip(_rng.normal(5.4, 2.1, _N), 1, 15)
    _ave_bedrms = np.clip(_ave_rooms / _rng.normal(4.2, 0.5, _N), 0.5, 5.0)
    _population = np.clip(_rng.lognormal(6.0, 1.2, _N), 3, 35_000)
    _ave_occup  = np.clip(_rng.lognormal(1.1, 0.5, _N), 1, 15)
    _latitude   = _rng.uniform(32.5, 42.0, _N)
    _longitude  = _rng.uniform(-124.5, -114.3, _N)

    X_all = np.column_stack([
        _med_inc, _house_age, _ave_rooms, _ave_bedrms,
        _population, _ave_occup, _latitude, _longitude,
    ])

    # Target: structured price signal with known feature interactions
    y_all = np.clip(
        0.45 * _med_inc
        + 0.08 * _ave_rooms
        - 0.05 * _ave_bedrms
        + 0.20 * np.sin((_latitude - 34.0) / 4.0)
        - 0.10 * np.abs(_longitude + 119.0) / 5.0
        + 0.03 * np.log1p(_population) * _med_inc / 8.0
        - 0.02 * _ave_occup
        + 0.04 * _house_age / 30.0
        + _rng.normal(0, 0.15, _N),
        0.1, None,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.25, random_state=42
    )
    return X_all, X_test, X_train, feature_names, y_all, y_test, y_train


# ── LightGBM model ─────────────────────────────────────────────────────────────
@app.cell
def _(X_test, X_train, lgb, r2_score, y_test, y_train):
    lgbm = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train)
    y_pred = lgbm.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    return lgbm, r2, y_pred


# ── SHAP values ────────────────────────────────────────────────────────────────
@app.cell
def _(X_test, lgbm, shap):
    explainer = shap.TreeExplainer(lgbm)
    shap_vals = explainer.shap_values(X_test)   # (n_test, 8)
    return explainer, shap_vals


# ── UI controls ────────────────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(mo):
    n_samples_slider = mo.ui.slider(
        500, 1500, step=250, value=1000, label="Samples shown"
    )
    return (n_samples_slider,)


# ── SHAP intro header ──────────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(mo, n_samples_slider, r2):
    mo.md(
        f"""
        ## 1 · Explore SHAP Values

        Each line in the parallel coordinates is one test sample. Axes are the **raw SHAP values**
        for the 8 features — how much each feature pushed the model's prediction up (positive)
        or down (negative) relative to the base value. Lines are coloured by predicted price bucket.

        Model R² = **{r2:.4f}** &nbsp;|&nbsp; {n_samples_slider}
        """
    )
    return


# ── Build subsample DataFrame for widgets ─────────────────────────────────────
@app.cell
def _(feature_names, n_samples_slider, np, pl, shap_vals, y_pred):
    _n   = n_samples_slider.value
    _idx = np.random.default_rng(7).choice(len(shap_vals), size=_n, replace=False)

    sv_sub  = shap_vals[_idx]      # (n, 8) — SHAP for the visible subset
    yp_sub  = y_pred[_idx]         # (n,)   — predicted prices for the subset
    row_idx = _idx                 # original test-set row numbers

    # Price bucket label (quintiles of the full test-set prediction)
    _q = np.quantile(y_pred, [0.2, 0.4, 0.6, 0.8])
    def _bucket(v):
        if v < _q[0]: return "Very Low"
        if v < _q[1]: return "Low"
        if v < _q[2]: return "Medium"
        if v < _q[3]: return "High"
        return "Very High"

    df = pl.DataFrame(
        {f"shap_{feat}": sv_sub[:, i] for i, feat in enumerate(feature_names)}
    ).with_columns([
        pl.Series("price_bucket", [_bucket(v) for v in yp_sub]),
        pl.Series("y_pred",       yp_sub.tolist()),
        pl.Series("_row",         _idx.tolist()),  # kept for index lookups
    ])
    return df, row_idx, sv_sub, yp_sub


# ── SHAP parallel coordinates ──────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(ParallelCoordinates, df, mo):
    shap_widget = mo.ui.anywidget(
        ParallelCoordinates(df.drop("_row"), height=500, color_by="price_bucket")
    )
    shap_widget
    return (shap_widget,)


# ── Selection summary: SHAP widget ─────────────────────────────────────────────
@app.cell(hide_code=True)
def _(feature_names, mo, np, plt, shap_widget, sv_sub, yp_sub):
    _sel = shap_widget.selected_indices
    mo.stop(
        not _sel,
        mo.md("_Brush an axis above to select samples — their SHAP profiles appear here._"),
    )
    _arr   = np.array(_sel[:30])
    _s_sv  = sv_sub[_arr]
    _s_yp  = yp_sub[_arr]

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0d1117")
    _fig.patch.set_facecolor("#0d1117")

    # Mean |SHAP|: selection vs all
    _a1.set_facecolor("#0d1117")
    _xs = np.arange(len(feature_names))
    _a1.barh(_xs - 0.2, np.abs(sv_sub).mean(0),  0.35, label="All shown",  color="#58a6ff", alpha=0.7)
    _a1.barh(_xs + 0.2, np.abs(_s_sv).mean(0),   0.35, label="Selection", color="#3fb950", alpha=0.9)
    _a1.set_yticks(_xs)
    _a1.set_yticklabels(feature_names, color="#e6edf3", fontsize=9)
    _a1.set_xlabel("Mean |SHAP value|", color="#8b949e")
    _a1.set_title(f"Feature Importance — {len(_arr)} selected", color="#e6edf3", fontweight="semibold")
    _a1.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9, edgecolor="#21262d")
    for _sp in _a1.spines.values(): _sp.set_color("#21262d")
    _a1.tick_params(colors="#8b949e")

    # Predicted price: selection vs all
    _a2.set_facecolor("#0d1117")
    _a2.hist(yp_sub, bins=30, color="#58a6ff", alpha=0.4, label="All shown", density=True)
    _a2.hist(_s_yp,  bins=12, color="#3fb950", alpha=0.85, label=f"Selection (n={len(_arr)})", density=True)
    _a2.set_xlabel("Predicted price (×$100k)", color="#8b949e")
    _a2.set_ylabel("Density", color="#8b949e")
    _a2.set_title("Predicted Price Distribution", color="#e6edf3", fontweight="semibold")
    _a2.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9, edgecolor="#21262d")
    for _sp in _a2.spines.values(): _sp.set_color("#21262d")
    _a2.tick_params(colors="#8b949e")

    plt.tight_layout()
    _fig
    return


# ── EVoC section header ────────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## 2 · Now let's EVoC! 🦅

        EVoC clusters the 8-dimensional SHAP space into a **nested hierarchy of layers**.
        We expose three of those layers as extra axes on the parallel coordinates:

        | axis | layer | description |
        |------|-------|-------------|
        | **c0** | coarsest | 2–4 broad model-behaviour regimes |
        | **c1** | mid | moderate resolution |
        | **c2** | finest | tight pockets of near-identical SHAP vectors |

        A small **random jitter** is added to each cluster ID so you can read *density*
        within a cluster rather than a discrete step.  
        Noise points (cluster = −1) appear at values < 0.

        > Brush **c0** first to pick a broad regime, then narrow with **c1** or **c2**.
        """
    )
    return


# ── EVoC fit ───────────────────────────────────────────────────────────────────
@app.cell
def _(EVoC, row_idx, shap_vals):
    est = EVoC(max_layers=6, base_min_cluster_size=30, random_state=42)
    est.fit(shap_vals[row_idx])          # fit on the visible subset only
    _nl  = len(est.cluster_layers_)
    mid_layer  = max(1, _nl // 2)
    last_layer = _nl - 1
    return est, last_layer, mid_layer


# ── EVoC parallel coordinates ──────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(ParallelCoordinates, df, est, last_layer, mid_layer, mo, np, pl):
    _rj = np.random.default_rng(99)
    _n  = len(df)

    # Convention mirrors the original evoc-fashion notebook:
    # c0 = coarsest layer, c1 = mid, c2 = finest
    evoc_pltr = df.with_columns(
        c0=est.cluster_layers_[last_layer] + _rj.random(_n) / 1.2,
        c1=est.cluster_layers_[mid_layer]  + _rj.random(_n) / 1.2,
        c2=est.cluster_layers_[0]          + _rj.random(_n) / 1.2,
    )

    evoc_widget = mo.ui.anywidget(
        ParallelCoordinates(evoc_pltr.drop("_row"), height=520, color_by="price_bucket")
    )
    evoc_widget
    return evoc_pltr, evoc_widget


# ── Selection summary: EVoC widget ─────────────────────────────────────────────
@app.cell(hide_code=True)
def _(evoc_widget, feature_names, mo, np, plt, sv_sub, yp_sub):
    _sel = evoc_widget.selected_indices
    mo.stop(
        not _sel,
        mo.md("_Brush an axis above to select samples — their SHAP profiles appear here._"),
    )
    _arr  = np.array(_sel[:30])
    _s_sv = sv_sub[_arr]
    _s_yp = yp_sub[_arr]

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0d1117")
    _fig.patch.set_facecolor("#0d1117")

    _a1.set_facecolor("#0d1117")
    _xs = np.arange(len(feature_names))
    _a1.barh(_xs - 0.2, np.abs(sv_sub).mean(0),  0.35, label="All shown",  color="#58a6ff", alpha=0.7)
    _a1.barh(_xs + 0.2, np.abs(_s_sv).mean(0),   0.35, label="Selection", color="#3fb950", alpha=0.9)
    _a1.set_yticks(_xs)
    _a1.set_yticklabels(feature_names, color="#e6edf3", fontsize=9)
    _a1.set_xlabel("Mean |SHAP value|", color="#8b949e")
    _a1.set_title(f"SHAP Importance — {len(_arr)} selected", color="#e6edf3", fontweight="semibold")
    _a1.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9, edgecolor="#21262d")
    for _sp in _a1.spines.values(): _sp.set_color("#21262d")
    _a1.tick_params(colors="#8b949e")

    _a2.set_facecolor("#0d1117")
    _a2.hist(yp_sub, bins=30, color="#58a6ff", alpha=0.4, label="All shown", density=True)
    _a2.hist(_s_yp,  bins=12, color="#3fb950", alpha=0.85, label=f"Selection (n={len(_arr)})", density=True)
    _a2.set_xlabel("Predicted price (×$100k)", color="#8b949e")
    _a2.set_ylabel("Density", color="#8b949e")
    _a2.set_title("Predicted Price Distribution", color="#e6edf3", fontweight="semibold")
    _a2.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9, edgecolor="#21262d")
    for _sp in _a2.spines.values(): _sp.set_color("#21262d")
    _a2.tick_params(colors="#8b949e")

    plt.tight_layout()
    _fig
    return


# ── Treemap section header ─────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## 3 · Treemap — Navigate the Full Hierarchy

        Rectangle area ∝ number of samples in that cluster.

        **Outer ring = c0 (coarsest) → c1 → c2 (finest, innermost)**

        Hover any rectangle to see the **signed SHAP fingerprint** and **price distribution**
        for just those samples — instantly revealing which features define that cluster.
        """
    )
    return


# ── Treemap widget ─────────────────────────────────────────────────────────────
@app.cell
def _(Treemap, df, est, last_layer, mid_layer, mo, pl):
    treemapped = df.select(
        c0=pl.Series("c0", est.cluster_layers_[last_layer].astype(str)),
        c1=pl.Series("c1", est.cluster_layers_[mid_layer].astype(str)),
        c2=pl.Series("c2", est.cluster_layers_[0].astype(str)),
        n=pl.lit(1),
        r=pl.Series("r", list(range(len(df)))),
    )

    _agg = (
        treemapped
        .group_by("c0", "c1", "c2")
        .len()
        .sort("len", descending=True)
    )

    treemap = mo.ui.anywidget(
        Treemap.from_dataframe(_agg, path_cols=["c0", "c1", "c2"], width="100%", height=480)
    )
    treemap
    return treemap, treemapped


# ── Filter by hovered treemap path ────────────────────────────────────────────
@app.cell
def _(pl, treemap, treemapped):
    subset = treemapped
    for _col, _val in enumerate(treemap.hovered_path[1:]):
        subset = subset.filter(pl.col(f"c{_col}") == _val)
    return (subset,)


# ── Cluster profile display ────────────────────────────────────────────────────
@app.cell(hide_code=True)
def _(feature_names, mo, np, plt, subset, sv_sub, yp_sub):
    _rows = subset["r"].to_list()
    mo.stop(
        not _rows,
        mo.md("_Hover over a treemap rectangle to see that cluster's SHAP fingerprint._"),
    )

    _h_sv = sv_sub[np.array(_rows)]
    _h_yp = yp_sub[np.array(_rows)]

    _fig2, (_b1, _b2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0d1117")
    _fig2.patch.set_facecolor("#0d1117")

    # Signed mean SHAP: green = positive driver, red = negative driver
    _b1.set_facecolor("#0d1117")
    _mn    = _h_sv.mean(axis=0)
    _bcols = ["#3fb950" if v >= 0 else "#f78166" for v in _mn]
    _b1.barh(np.arange(len(feature_names)), _mn, color=_bcols, alpha=0.85)
    _b1.set_yticks(np.arange(len(feature_names)))
    _b1.set_yticklabels(feature_names, color="#e6edf3", fontsize=9)
    _b1.axvline(0, color="#8b949e", lw=0.8, ls="--")
    _b1.set_xlabel("Mean SHAP value  (green = price ↑,  red = price ↓)", color="#8b949e")
    _b1.set_title(f"Cluster SHAP Fingerprint — {len(_rows)} samples", color="#e6edf3", fontweight="semibold")
    for _sp in _b1.spines.values(): _sp.set_color("#21262d")
    _b1.tick_params(colors="#8b949e")

    # Price distribution vs background
    _b2.set_facecolor("#0d1117")
    _b2.hist(yp_sub, bins=30, color="#58a6ff", alpha=0.35, label="All shown", density=True)
    _b2.hist(_h_yp,  bins=15, color="#d2a8ff", alpha=0.85, label=f"Cluster (n={len(_h_yp)})", density=True)
    _b2.set_xlabel("Predicted price (×$100k)", color="#8b949e")
    _b2.set_ylabel("Density", color="#8b949e")
    _b2.set_title("Price Distribution — Hovered Cluster", color="#e6edf3", fontweight="semibold")
    _b2.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9, edgecolor="#21262d")
    for _sp in _b2.spines.values(): _sp.set_color("#21262d")
    _b2.tick_params(colors="#8b949e")

    plt.tight_layout()
    _fig2
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()