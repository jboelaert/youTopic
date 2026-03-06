"""
Tab 6 – About: help & documentation.
"""
from __future__ import annotations

import streamlit as st

from src.config import APP_DIR, DATA_DIR, MODELS_DIR


def render():

    st.markdown("""
# youTopic

A local application for exploring large collections of text documents.
It helps you understand *what* your corpus talks about, *how* documents relate to each other,
and *how stable* those patterns are — entirely on your machine, with no cloud and no telemetry.

---

## Quickstart

### What it does

youTopic takes a table of documents (a CSV or spreadsheet) and lets you:

1. **Visualise** your corpus as an interactive 2-D map where similar documents appear near each other.
2. **Discover topics** automatically — groups of documents that share a common theme, described by their most distinctive words.
3. **Evaluate quality** — check whether the topics are coherent, diverse, and stable across different runs or data splits.
4. **Export** the results back to a file enriched with topic labels and/or 2-D coordinates.

### Typical workflow

```
Your CSV / Parquet file
        │
        ▼
 1. Projects ──── upload your dataset, name it, pick text column(s)
        │
        ▼
 2. Embeddings ── convert text to vectors
        │         (sentence-transformers for text-level semantics,
        │          fastText for averaged word embeddings,
        │          document-term matrix for keywords)
        │
        ├──────► 3. Visualization ── interactive 2-D scatter plot
        │                            colour points by any variable
        │
        └──────► 4. Topics ─────────┬─ BERTopic-like: UMAP + HDBScan/K-Medoids/…
                                    ├─ LDA: probabilistic topic model
                                    │
                                    ├─ quality table (C_v, NPMI, diversity)
                                    ├─ robustness checks (cross-validation, multi-run)
                                    └─ comparison between models or with a variable
        │
        ▼
 5. Export ────── download enriched dataset (CSV or Parquet)
```

### Choosing an embedding method

| My corpus is… | Recommended method |
|---------------|-------------------|
| English or multilingual, meaning matters | sentence-transformers (`all-MiniLM-L6-v2` is a good default) |
| A specific language, short texts | fastText (official language model) |
| Keyword-heavy, or I want LDA | TF-IDF / Count (DTM) |
| I already have vectors | Import embeddings |

### Choosing a topic method

| I want… | Recommended method |
|---------|-------------------|
| Automatic number of topics, noise detection | BERTopic-like with HDBScan |
| A fixed number of topics | BERTopic-like with K-Medoids or Hierarchical |
| A classic probabilistic model, no embeddings needed | LDA |

### Tips

- **Start small**: run a quick UMAP visualization first to get a sense of the data before investing time in clustering.
- **Iterate**: try several clustering methods or LDA topic counts; the quality table makes it easy to compare them side by side.
- **Names are free**: give each embedding, visualization, and topic model a descriptive name — duplicate names are automatically disambiguated with (2), (3), etc.
- **Nothing is lost**: all results are saved to disk and persist across sessions. Delete only what you no longer need.

---

## Reference

The sections below document every option in detail.

---

## Projects

The Projects tab is the entry point. Every other tab operates on the currently active project.

**Creating a project**

Upload a dataset in CSV, TSV, or Parquet format. After upload a preview is shown.
Configure the following fields, then click **Create project**:

| Field | Description |
|-------|-------------|
| **Project name** | Free-form label for the project. |
| **Text column(s)** | One or more columns whose content will be used for embeddings. When multiple columns are chosen their text is concatenated (space-separated) before encoding. String columns are detected automatically as suggested defaults. |
| **Document ID column** | Optional. If provided, this column is used to match documents when importing external embeddings. Shown in interactive plots and exports. |

**Managing projects**

Each saved project shows its document count, text columns, ID column, and creation date.
Available actions: **Select** (make active), **Rename**, **Delete** (irreversible — removes all embeddings, visualizations, and topic models).

---

## Embeddings

Embeddings convert text into numeric vectors that downstream steps (visualization, clustering) operate on.
All embeddings for the active project are listed with their shape (documents × dimensions).

### New embedding

Choose one of three methods:

#### sentence-transformers

Dense semantic embeddings produced by transformer models from HuggingFace.

| Option | Description |
|--------|-------------|
| **Model** | Select from locally cached models. The default `all-MiniLM-L6-v2` is always offered even before download. Download additional models in **Model management**. |
| **Batch size** | Number of documents encoded per GPU/CPU batch. Reduce if you run out of memory. Default: 32. |

#### fastText

Word-vector averaging over whitespace-tokenised text. Supports 157 languages via official `cc.<lang>.300.bin` models (300-dimensional).

| Option | Description |
|--------|-------------|
| **Source** | *Official language model* — select a language code; the model must be downloaded first via **Model management**. *Custom binary* — any `.bin` file placed in the fastText models directory. |

#### DTM (Document-Term Matrix)

Sparse bag-of-words features using sklearn's vectorisers.
Useful as a lightweight baseline or for LDA topic modelling.

| Option | Description |
|--------|-------------|
| **Weighting** | *TF-IDF* — term frequency × inverse document frequency. *Count* — raw occurrence counts. |
| **Max features** | Maximum vocabulary size (most frequent terms kept). Default: 10 000. |
| **Min document frequency** | Terms appearing in fewer than this many documents are ignored. Default: 2. |
| **Max document frequency (%)** | Terms appearing in more than this fraction of documents are ignored (stop-word proxy). Default: 95 %. |
| **N-gram min / max** | Range of n-gram sizes to include (e.g. 1–2 adds unigrams and bigrams). Default: 1–1. |
| **Sublinear TF scaling** | *(TF-IDF only)* Replace raw term frequency with `1 + log(tf)`. Reduces the influence of very frequent terms. Default: on. |

### Import embeddings

Load pre-computed embeddings from a CSV or Parquet file.
All numeric columns are used as the embedding dimensions; non-numeric columns are ignored.

| Option | Description |
|--------|-------------|
| **ID column** | Column in the imported file that matches the project's ID column. Rows are aligned by ID; extra rows in the file are discarded. If the project has no ID column, rows are matched by position and the file must have the same number of rows as the dataset. |
| **Embedding name** | Label for the stored embedding. |

### Model management

Download and delete local model files without leaving the app.

- **sentence-transformers**: choose from a list of suggested models or enter any HuggingFace model ID (e.g. `BAAI/bge-small-en-v1.5`). Downloaded models are cached locally and available immediately in **New embedding**.
- **fastText**: download official language models by language code. Each model is ~7 GB; only languages you need should be kept.

---

## Visualization

Projects 2-D scatter plots of the document embeddings. Points can be coloured by any dataset variable and clicked to inspect the underlying text.

### New visualization

| Option | Description |
|--------|-------------|
| **Embedding** | Which saved embedding to project. |
| **Method** | Dimensionality reduction algorithm (see table below). |

**UMAP** parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| n_neighbors | 15 | Size of the local neighbourhood used to learn the manifold. Larger values → more global structure. |
| min_dist | 0.1 | Minimum distance between points in 2-D. Smaller values → tighter clusters. |
| Metric | cosine | Distance metric in the original embedding space. Also available: *euclidean*, *manhattan*. |

**t-SNE** parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Perplexity | 30 | Balances local and global aspects. Typical range: 5–500. |
| Iterations | 1 000 | Optimisation steps. More iterations → more stable layout. |
| Metric | cosine | Distance metric. Also: *euclidean*. |

**PCA**: no extra parameters. Always projects to 2 principal components.

### Interactive plot

Select a saved visualization and optionally colour points by a dataset variable:

| Option | Description |
|--------|-------------|
| **Color by dataset variable** | Any dataset column. Select *(none)* for a plain plot. |
| **Treat as** | For numeric columns with fewer than 60 unique values: *Categorical* (discrete colour palette, alphabetical / numeric legend order) or *Numeric* (continuous colour scale). Columns with ≥ 60 unique values are always treated as numeric. Non-numeric columns are always categorical. |

Click any point to display its document ID, variable value, and full text in the side panel.
Hold Shift or draw a box to select multiple points.

---

## Topics

Three subtabs: **Topic models**, **Robustness**, **Comparison**.

### Topic models

#### New topic model

Two paradigms are available:

**BERTopic-like** (embedding → pre-reduction → clustering)

First choose an embedding and a pre-reduction method, then a clustering algorithm.

*Pre-reduction — UMAP*:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Components | 5 | Dimensionality of the reduced space fed to the clusterer. |
| n_neighbors | 15 | Neighbourhood size; same effect as in visualization UMAP. |
| min_dist | 0.0 | Set to 0 for tighter clusters in the reduced space. |
| Metric | cosine | Distance metric. Also: *euclidean*. |

*Pre-reduction — t-SNE*:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Components | 2 | 2 or 3. |
| Perplexity | 30 | |
| Iterations | 1 000 | |
| Metric | cosine | |

Note: t-SNE does not support out-of-sample projection, so **cross-validation robustness is not available** for models using t-SNE pre-reduction.

*Pre-reduction — PCA*:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Components | 10 | Number of principal components. |

*Clustering — HDBScan*:

| Parameter | Default | Description |
|-----------|---------|-------------|
| min_cluster_size | 10 | Minimum number of documents to form a cluster. Documents that do not fit any cluster are assigned to the noise cluster (−1). |
| min_samples | 5 | Controls how conservative the clustering is. Higher values → more noise. |

*Clustering — K-Medoids*:

| Parameter | Default | Description |
|-----------|---------|-------------|
| n_clusters | 10 | Number of clusters to produce. |
| Metric | euclidean | Distance metric. Also: *cosine*. |
| Method | pam | Optimisation strategy: *pam* (exact) or *alternate* (faster approximation). |

*Clustering — Hierarchical* (agglomerative):

| Parameter | Default | Description |
|-----------|---------|-------------|
| n_clusters | 10 | Number of clusters. |
| Linkage | ward | Merging criterion: *ward* (minimises variance), *complete* (max distance), *average*, or *single* (min distance). |

**LDA** (Latent Dirichlet Allocation via Gensim)

Works directly on raw text; no embedding required.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Number of topics | 10 | |
| Vocabulary size | 10 000 | Maximum number of terms kept after filtering. |
| Min doc frequency | 2 | Terms in fewer than this many documents are ignored. |
| Max document frequency (%) | 95 | Terms in more than this fraction of documents are ignored. |
| Passes | 10 | Full passes over the corpus during training. More passes → better convergence at the cost of time. |
| Iterations | 100 | E-step iterations per document per pass. |
| Alpha | asymmetric | Dirichlet prior on the per-document topic distribution. *asymmetric* (learned from data, different weight per topic), *symmetric* (uniform), *auto* (fully learned), or a custom scalar. |
| Beta | auto | Dirichlet prior on the per-topic word distribution. *auto* (learned), *symmetric* (uniform), or a custom scalar. |

#### Topic model quality table

Displays quality metrics for all saved models. Metrics are computed on demand (background job) and persisted to disk.

| Metric | Range | Interpretation |
|--------|-------|----------------|
| **C_v coherence** | ~0–1 | Semantic similarity of a topic's top words using sliding-window NPMI and cosine similarity over word co-occurrence vectors. Higher is better. Typical good values: 0.5–0.7. |
| **NPMI coherence** | −1 to 1 | Average normalised pointwise mutual information over all pairs of top words within each topic. 0 = independent. Higher is better. Typical good values: 0.1–0.3. |
| **Diversity** | 0–1 | Fraction of unique words across all topics' top-word lists. Higher means topics share fewer words (less redundancy). Values above 0.7 indicate good coverage of distinct themes. |

#### Inspect topics

Select a saved model to explore it:

- **Visualization** — overlay topic labels on any saved 2-D projection. Points are coloured by topic; the top-5 representative words are shown in the legend. Click a point to read the document text.
- **Topics table** — one row per topic: document count, top-10 c-TF-IDF words, and a representative excerpt.
- **Documents in topic** — select a topic from the dropdown to browse all its documents as a full table.

Topic terms are derived using **c-TF-IDF**: `score(t, c) = log(1 + A / f_t) × tf(t, c) / Σ tf(t, c)`, where `f_t` is the corpus-wide frequency of term `t` and `A` is the average cluster size.

### Robustness

Estimates how stable a topic model is, stored as timestamped runs per model.

**Cross-validation** (clustering models only)

| Parameter | Default | Description |
|-----------|---------|-------------|
| K (folds) | 10 | The embedding matrix is split into K folds. For each fold, UMAP + the clusterer are trained on K-1 folds; the held-out fold is projected out-of-sample using `umap.transform()` and labelled using `hdbscan.approximate_predict()` (HDBScan), `predict()` (K-Medoids), or nearest-centroid assignment (Hierarchical). AMI and ARI are computed between predicted labels and the reference labels from the full-data run. |

**Multi-run** (LDA and BERTopic-like with UMAP or t-SNE)

| Parameter | Default | Description |
|-----------|---------|-------------|
| Number of runs | 5 | The full topic model pipeline is run N times with different random seeds. All N×(N−1)/2 pairs of runs are compared via AMI and ARI. |

Results table columns: timestamp, type (CV / Multi-run), N (folds or runs), median AMI, median ARI, AMI range, ARI range.

**AMI** (Adjusted Mutual Information): measures how much information two clusterings share, corrected for chance. 0 = no better than random; 1 = perfect agreement. Typical good values: > 0.5.

**ARI** (Adjusted Rand Index): fraction of document pairs assigned consistently across two clusterings, corrected for chance. 0 = random agreement; 1 = perfect. Typical good values: > 0.5.

### Comparison

**Model vs Model**

Select two saved topic models. Noise documents (cluster −1) are excluded.
Displays AMI, ARI, and a crosstab heatmap with columns reordered so that high-count cells fall near the diagonal (Hungarian optimal assignment). Limited to the 20 largest clusters on each side for readability.

**Model vs Variable**

Compare a topic model against any dataset variable with fewer than 60 unique values.
Displays AMI, ARI, and a topic × variable crosstab with the same diagonal ordering.

---

## Export

Download the dataset enriched with any combination of topic labels and 2-D coordinates.

| Column added | Naming |
|-------------|--------|
| Topic cluster labels | `cluster_<model_name>` — integer cluster ID per document (−1 for noise). |
| 2-D coordinates | `x_<viz_name>` and `y_<viz_name>` — float32 coordinates. |

A preview of the first 10 rows is shown before downloading.
Available formats: **CSV** and **Parquet**.

---

## Storage

""" + f"""
| Path | Contents |
|------|----------|
| `{DATA_DIR}` | Projects, embeddings, visualizations, topics |
| `{MODELS_DIR}/sentence_transformers/` | sentence-transformers model cache |
| `{MODELS_DIR}/fasttext/` | fastText `.bin` models |

""" + """
Each project is stored under `<data_dir>/projects/<uuid>/`:

```
<project_uuid>/
├── metadata.json
├── data.parquet
├── embeddings/
│   ├── index.json
│   └── <emb_uuid>.npy
├── visualizations/
│   ├── index.json
│   └── <viz_uuid>.parquet
└── topics/
    ├── index.json
    └── <topic_uuid>/
        ├── metadata.json
        ├── labels.parquet
        ├── cluster_info.json
        ├── quality.json
        └── robustness/
            └── <rob_uuid>.json
```

---

## License

MIT License — see `LICENSE` file in the application directory.
""")

    st.subheader("System info")
    import platform, sys
    st.code(
        f"Python {sys.version}\n"
        f"Platform: {platform.platform()}\n"
        f"App dir: {APP_DIR}\n",
        language="text",
    )

    try:
        import streamlit
        import pandas
        import numpy
        st.code(
            f"streamlit {streamlit.__version__}\n"
            f"pandas {pandas.__version__}\n"
            f"numpy {numpy.__version__}",
            language="text",
        )
    except Exception:
        pass
