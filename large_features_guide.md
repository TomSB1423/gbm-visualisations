# Scaling GBM Visualisation for Large Feature Sets

## Current Limitations

The current implementation is optimized for small feature sets (8 features) and faces several challenges with large feature sets:

### 1. Visualization Challenges

- **Parallel Coordinates Clutter**: With 50+ features, lines become indistinguishable
- **Screen Space**: Each feature needs horizontal space for readability
- **Cognitive Load**: Humans struggle to interpret high-dimensional parallel coordinates

### 2. Computational Challenges

- **SHAP Computation**: TreeExplainer scales poorly with feature count
- **Memory Usage**: SHAP matrices grow quadratically with features
- **Clustering Time**: EVoC in high dimensions becomes computationally expensive

### 3. Interpretability Issues

- **Feature Interactions**: Hard to trace relationships across many dimensions
- **Cluster Separation**: High-dimensional clusters may not be visually separable

## Scaling Strategies

### Strategy 1: Dimensionality Reduction Before Visualization

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, UMAP

# Reduce SHAP space to 2D/3D for visualization
pca = PCA(n_components=2)
shap_2d = pca.fit_transform(shap_vals)

# Or use t-SNE for non-linear dimensionality reduction
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
shap_2d = tsne.fit_transform(shap_vals)
```

**Pros**: Maintains global structure, computationally feasible
**Cons**: Loses feature-specific interpretability

### Strategy 2: Feature Selection/Importance-Based Filtering

```python
# Select top-k most important features
feature_importance = np.abs(shap_vals).mean(axis=0)
top_k_indices = np.argsort(feature_importance)[-20:]  # Top 20 features
shap_filtered = shap_vals[:, top_k_indices]
feature_names_filtered = [feature_names[i] for i in top_k_indices]
```

**Pros**: Preserves interpretability, reduces computational load
**Cons**: May miss important feature interactions

### Strategy 3: Hierarchical Feature Grouping

```python
# Group features by correlation or domain knowledge
feature_groups = {
    'demographic': ['age', 'income', 'education'],
    'geographic': ['latitude', 'longitude', 'zipcode'],
    'temporal': ['year_built', 'last_renovated']
}

# Create aggregate SHAP values per group
group_shap = {}
for group_name, features in feature_groups.items():
    group_mask = [f in features for f in feature_names]
    group_shap[group_name] = shap_vals[:, group_mask].mean(axis=1)
```

### Strategy 4: Multi-Resolution Visualization

```python
def create_multi_resolution_plot(shap_vals, feature_names, max_features_per_plot=15):
    """Create multiple parallel coordinates plots for different feature subsets"""

    n_features = len(feature_names)
    n_plots = (n_features + max_features_per_plot - 1) // max_features_per_plot

    fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 8))

    for i in range(n_plots):
        start_idx = i * max_features_per_plot
        end_idx = min((i+1) * max_features_per_plot, n_features)

        subset_features = feature_names[start_idx:end_idx]
        subset_shap = shap_vals[:, start_idx:end_idx]

        # Create parallel coordinates for this subset
        plot_parallel_coordinates(subset_shap, subset_features, ax=axes[i])

    return fig
```

## Implementation: Large-Scale Version

Here's how to modify the code for large feature sets:

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression

def preprocess_large_feature_set(X, y, shap_vals, feature_names,
                                max_visualization_features=20,
                                use_pca=False, pca_components=10):
    """
    Preprocess large feature sets for visualization.

    Returns:
        processed_shap: SHAP values ready for visualization
        processed_features: Corresponding feature names
        reduction_method: Description of preprocessing applied
    """

    n_features = X.shape[1]

    if n_features <= max_visualization_features:
        # Small feature set - use as-is
        return shap_vals, feature_names, "original"

    elif use_pca:
        # Dimensionality reduction approach
        pca = PCA(n_components=min(pca_components, n_features))
        shap_reduced = pca.fit_transform(shap_vals)

        # Create synthetic feature names
        synthetic_features = [f"PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})"
                             for i in range(pca.n_components_)]

        return shap_reduced, synthetic_features, f"PCA_{pca_components}d"

    else:
        # Feature selection approach
        # Use SHAP importance for feature selection
        shap_importance = np.abs(shap_vals).mean(axis=0)
        top_k = min(max_visualization_features, n_features)

        # Select top-k most important features
        top_indices = np.argsort(shap_importance)[-top_k:]
        shap_selected = shap_vals[:, top_indices]
        features_selected = [feature_names[i] for i in top_indices]

        return shap_selected, features_selected, f"top_{top_k}_features"
```

## Performance Optimizations

### 1. SHAP Computation Optimization

```python
# For large feature sets, use approximate SHAP
explainer = shap.TreeExplainer(lgbm, feature_perturbation='interventional')

# Or use sampling for large datasets
sample_size = min(1000, len(X_test))
sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
shap_vals = explainer.shap_values(X_test.iloc[sample_indices])
```

### 2. Memory-Efficient Clustering

```python
# Use mini-batch EVoC for large datasets
clust = evoc.EVoC(
    max_layers=6,
    base_min_cluster_size=100,  # Larger minimum for stability
    batch_size=1000,  # Process in batches
    random_state=42,
)
```

### 3. Visualization Optimization

```python
def create_efficient_parallel_coords(shap_vals, feature_names, clusters,
                                   max_samples_per_cluster=200):
    """Memory-efficient parallel coordinates for large datasets"""

    fig, ax = plt.subplots(figsize=(12, 8))

    # Sample points per cluster to avoid overcrowding
    for cluster_id in np.unique(clusters):
        if cluster_id == -1:  # Noise points
            continue

        mask = clusters == cluster_id
        cluster_shap = shap_vals[mask]

        # Sample representative points
        if len(cluster_shap) > max_samples_per_cluster:
            indices = np.random.choice(len(cluster_shap),
                                     max_samples_per_cluster,
                                     replace=False)
            cluster_shap = cluster_shap[indices]

        # Plot cluster with transparency
        ax.plot(cluster_shap.T, alpha=0.1, linewidth=1)

    return fig
```

## Alternative Visualization Approaches

### 1. SHAP Summary Plots with Clustering

```python
import shap

# Traditional SHAP summary plot colored by clusters
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_vals, X_test,
                 feature_names=feature_names,
                 show=False)

# Overlay cluster information
# (Would require custom modification of SHAP plotting)
```

### 2. Dimensionality-Reduced Scatter Plots

```python
from sklearn.manifold import TSNE

# Reduce to 2D and color by cluster
tsne = TSNE(n_components=2, random_state=42)
shap_2d = tsne.fit_transform(shap_vals)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(shap_2d[:, 0], shap_2d[:, 1],
                     c=clusters, cmap='tab20', alpha=0.6)
plt.colorbar(scatter)
plt.title("SHAP Space Clusters (t-SNE projection)")
```

### 3. Feature Contribution Heatmaps

```python
def create_cluster_heatmap(shap_vals, feature_names, clusters):
    """Create heatmap showing average SHAP values per cluster"""

    unique_clusters = np.unique(clusters[clusters >= 0])

    # Calculate mean SHAP per cluster
    cluster_means = []
    for cid in unique_clusters:
        mask = clusters == cid
        cluster_means.append(shap_vals[mask].mean(axis=0))

    cluster_means = np.array(cluster_means)

    plt.figure(figsize=(12, 8))
    sns.heatmap(cluster_means,
                xticklabels=feature_names,
                yticklabels=[f"Cluster {int(c)}" for c in unique_clusters],
                cmap='RdBu_r', center=0)
    plt.title("Average SHAP Values by Cluster")
    plt.tight_layout()
```

## Recommended Approach for Large Feature Sets

1. **Feature Selection First**: Use SHAP importance to select top 20-30 features
2. **Sampling**: If dataset is large, sample representative points for SHAP computation
3. **Multi-Panel Visualization**: Split features across multiple parallel coordinate plots
4. **Interactive Exploration**: Consider web-based visualizations (Plotly, Bokeh) for exploration
5. **Summary Statistics**: Provide cluster-level statistics alongside visualizations

## Example: Modified Pipeline for 100 Features

```python
# Stage 3: SHAP with sampling for large datasets
sample_size = min(2000, len(X_test))  # Limit SHAP computation
sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
X_sample = X_test.iloc[sample_indices]

explainer = shap.TreeExplainer(lgbm)
shap_vals = explainer.shap_values(X_sample)

# Stage 4: Feature selection
shap_importance = np.abs(shap_vals).mean(axis=0)
top_20_indices = np.argsort(shap_importance)[-20:]
shap_filtered = shap_vals[:, top_20_indices]
features_filtered = [feature_names[i] for i in top_20_indices]

# Stage 5: Clustering on reduced space
clust = evoc.EVoC(max_layers=5, base_min_cluster_size=50)
clust.fit(shap_filtered)

# Stage 6: Multi-panel visualization
create_multi_panel_parallel_coords(shap_filtered, features_filtered,
                                 clust.cluster_layers_, max_per_panel=10)
```

This approach maintains interpretability while scaling to much larger feature sets.</content>
<parameter name="filePath">/Users/tom/Code/gbm-visualisation/large_features_guide.md
