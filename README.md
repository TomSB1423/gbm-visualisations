# GBM Visualisation: Parallel Coordinates for EVoC Nested Hierarchies on LightGBM SHAP Values

This project demonstrates a comprehensive pipeline for visualizing model explanations using SHAP values, hierarchical clustering, and parallel coordinates plots.

## Overview

The code implements a 6-stage pipeline that:

1. Generates a synthetic housing dataset
2. Trains a LightGBM regression model
3. Computes SHAP values for model explanations
4. Applies EVoC hierarchical clustering to the SHAP embedding space
5. Creates parallel coordinates visualizations of the clustered explanations
6. Provides summary statistics of the clustering hierarchy

## Pipeline Stages

### Stage 1: Dataset Generation

**Purpose**: Create a realistic synthetic dataset that mimics the California Housing dataset for controlled experimentation.

**Key Components**:

- **Features**: 8 housing-related variables (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
- **Sample Size**: 6,000 observations
- **Data Generation**: Uses numpy random distributions to create correlated, realistic feature distributions
- **Target Construction**: Synthetic house prices with known feature interactions and noise
- **Train/Test Split**: 75%/25% split for model evaluation

**Technical Details**:

```python
# Generate correlated features with realistic distributions
med_inc = np.clip(rng.lognormal(1.5, 0.8, N), 0.5, 15.0)
house_age = rng.uniform(1, 52, N)
# ... other features

# Construct target with known interactions
y = (
    0.45 * med_inc
    + 0.08 * ave_rooms
    - 0.05 * ave_bedrms
    + 0.20 * np.sin((latitude - 34.0) / 4.0)
    # ... other terms
    + rng.normal(0, 0.15, N)  # noise
)
```

### Stage 2: LightGBM Model Training

**Purpose**: Train a high-performance gradient boosting model to learn complex relationships in the housing data.

**Key Components**:

- **Algorithm**: LightGBM Regressor with optimized hyperparameters
- **Hyperparameters**:
  - 500 estimators for sufficient model capacity
  - Learning rate of 0.05 for stable convergence
  - 63 leaves for capturing non-linear interactions
  - Subsampling and column sampling for regularization
- **Evaluation**: R² score on held-out test set

**Technical Details**:

```python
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
```

### Stage 3: SHAP Value Computation

**Purpose**: Generate model explanations by computing SHAP values for each test sample.

**Key Components**:

- **Explainer**: SHAP TreeExplainer (optimized for tree-based models)
- **Output**: SHAP matrix of shape (n_test_samples, n_features)
- **Interpretation**: Each SHAP value represents a feature's contribution to an individual prediction

**Technical Details**:

```python
explainer = shap.TreeExplainer(lgbm)
shap_vals = explainer.shap_values(X_test)  # (n_test, n_features)
```

**Significance**: SHAP values create an 8-dimensional embedding space where each point represents how the model explains a particular prediction.

### Stage 4: EVoC Hierarchical Clustering

**Purpose**: Discover nested hierarchical structure in the SHAP explanation space.

**Key Components**:

- **Algorithm**: EVoC (Evolutionary Clustering) for multi-resolution clustering
- **Parameters**:
  - Maximum 6 hierarchy layers
  - Minimum cluster size of 40 samples
  - Deterministic random state for reproducibility
- **Output**: List of cluster label arrays (fine to coarse resolution)
- **Persistence Scores**: Measure cluster stability across hierarchy levels

**Technical Details**:

```python
clust = evoc.EVoC(
    max_layers=6,
    base_min_cluster_size=40,
    random_state=42,
)
clust.fit(shap_vals)

layers = clust.cluster_layers_  # Fine → coarse hierarchy
persistence = clust.persistence_scores_
```

**Interpretation**:

- **Fine layers**: Many small clusters capturing detailed explanation patterns
- **Coarse layers**: Few large clusters representing broad behavioral regimes
- **Noise points**: Samples that don't belong to any stable cluster (labeled -1)

### Stage 5: Parallel Coordinates Visualization

**Purpose**: Create an intuitive visualization of clustered SHAP explanations across multiple hierarchy levels.

**Key Components**:

- **Layout**: Multi-panel plot showing 3 selected hierarchy layers
- **Visualization Elements**:
  - **Cluster Centroids**: Colored lines showing mean SHAP values per cluster
  - **Uncertainty Bands**: Shaded regions showing ±½ standard deviation
  - **Noise Points**: Faint gray lines in background
  - **Normalization**: Per-feature scaling to [0,1] range for consistent plotting
- **Styling**: Dark theme with GitHub-inspired color palette

**Technical Details**:

```python
# Select representative layers (finest, middle, coarsest)
display_idx = [0, n_layers // 2, n_layers - 1]

# For each cluster: plot mean line with uncertainty bands
for ci, cid in enumerate(cl_ids):
    mask = lbl == cid
    sv = shap_vals[mask]
    mn = norm(sv.mean(axis=0))  # Normalized mean
    sd = sv.std(axis=0) / feat_rng  # Normalized std
    
    # Draw uncertainty bands and mean line
    # ... visualization code
```

**Interpretation Guide**:

- **Left to right**: Navigate through feature dimensions
- **Colored bands**: Show cluster variability in SHAP space
- **Line position**: Indicates feature importance direction and magnitude
- **Band width**: Shows within-cluster variability in explanations

### Stage 6: Layer Summary and Analysis

**Purpose**: Provide quantitative summary of the hierarchical clustering results.

**Key Components**:

- **Layer Statistics**: Number of clusters, noise points, and persistence scores
- **Interpretation Labels**:
  - Layer 0: "Finest — individual topic pockets"
  - Final Layer: "Coarsest — broad behavioural regimes"
  - Middle Layers: "Intermediate resolution"

**Output Format**:

```
Layer  Clusters  Noise  Persistence  Interpretation
-----  --------  -----  ----------  --------------
0      15        234   0.923       Finest — individual topic pockets
1      8         189   0.856       Intermediate resolution
2      4         145   0.789       Intermediate resolution
3      2         98    0.712       Coarsest — broad behavioural regimes
```

## Key Insights and Applications

### What This Reveals

1. **Explanation Patterns**: How the model groups similar predictions in SHAP space
2. **Hierarchical Structure**: Multi-resolution view of explanation complexity
3. **Feature Interactions**: How different features contribute within clusters
4. **Model Behavior**: Broad vs. detailed patterns in model decision-making

### Use Cases

- **Model Debugging**: Identify systematic explanation patterns
- **Feature Engineering**: Understand which features cluster together
- **Model Comparison**: Compare explanation structures across models
- **Domain Insights**: Discover behavioral regimes in the data

## Dependencies

- `numpy`: Numerical computations and random data generation
- `pandas`: Data manipulation and DataFrame operations
- `matplotlib`: Plotting and visualization
- `lightgbm`: Gradient boosting model implementation
- `shap`: Model explanation and SHAP value computation
- `evoc`: Hierarchical clustering algorithm
- `scikit-learn`: Dataset utilities and evaluation metrics

## Output

The script generates a high-resolution PNG file (`evoc_parallel_coords_lgbm.png`) containing the parallel coordinates visualization and prints detailed statistics to the console.

## Configuration

Key parameters that can be adjusted:

- Dataset size (`N = 6000`)
- Model hyperparameters (estimators, learning rate, etc.)
- Clustering parameters (max_layers, min_cluster_size)
- Visualization settings (display layers, color palette, figure size)</content>
<parameter name="filePath">/Users/tom/Code/gbm-visualisation/README.md
