# youTopic

A local Streamlit application for text visualization and topic modelling.
Upload a dataset, embed your documents, explore them in 2-D, and discover
thematic clusters — all on your own machine, with no data leaving it.

---

## Features

- **Three embedding methods** — sentence-transformers (HuggingFace), fastText (157 languages), TF-IDF / Count
- **Three visualization methods** — UMAP, t-SNE, PCA with an interactive Plotly scatter plot
- **Four clustering methods** — HDBScan, K-Medoids, Hierarchical, LDA
- **Automatic topic labelling** via c-TF-IDF (no manual keyword selection)
- **Robustness evaluation** — K-fold AMI/ARI with out-of-sample UMAP projection
- **Result comparison** — AMI/ARI cross-tabulation between any two topic results
- **Export** — enriched CSV or Parquet with cluster labels and/or 2-D coordinates
- **Fully local** — projects, embeddings, models, and results are stored on disk

---

## Installation

### Prerequisites

- Python 3.11
- Git

### 1. Clone the repository

```bash
git clone https://github.com/jboelaert/youTopic.git
```

### 2. Install dependencies

#### Recommended: pip + virtual environment

This is the lightest install path (~2–3 GB). Installing PyTorch separately
before the rest of the requirements ensures you get the CPU-only wheel
(~700 MB) instead of the default CUDA build (~5 GB).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

#### Alternative: conda (CPU)

The `cpuonly` package pins conda to the CPU build of PyTorch.

```bash
conda env create -f environment_cpu.yml
conda activate youtopic
```

#### GPU

```bash
conda env create -f environment_gpu.yml
conda activate youtopic
```

### 3. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Quick start

1. **Projects tab** — click *Create new project*, upload a CSV or Parquet file,
   select one or more text columns (they will be concatenated), optionally choose
   a unique document-ID column, and click *Create project*.

2. **Embeddings tab** — pick an embedding method and click *Compute embedding*.
   - For sentence-transformers: choose a model from the dropdown (or type any
     HuggingFace model ID). The model is downloaded once and cached locally.
   - For fastText: go to *Model Management* first to download the model for your
     language.
   - For TF-IDF / Count: tune vocabulary size and n-gram range as needed.

3. **Visualization tab** — select the embedding you just computed, choose UMAP /
   t-SNE / PCA, and click *Compute visualization*. Then open the *Plot* sub-tab to
   explore documents interactively. Click any point to read its text in the side panel.

4. **Topics tab**
   - *Clustering*: select an embedding, tune UMAP pre-reduction and the clustering
     algorithm, and click *Run clustering*.
   - *LDA*: works directly on raw text (no embedding required).
   - *Manage*: inspect top terms per cluster, rename or delete results.
   - *Robustness*: run K-fold cross-validation on a clustering result to get
     AMI / ARI stability scores.
   - *Compare*: measure agreement between two topic results.

5. **Export tab** — optionally add cluster-label columns and/or 2-D coordinate
   columns, preview the result, and download as CSV or Parquet.

---

## Project storage

Everything is stored inside the application directory:

```
app_folder/
└── data/
    └── projects/
        └── <uuid>/
            ├── metadata.json           # name, text_cols, id_col, created_at, n_docs
            ├── data.parquet            # full uploaded dataset
            ├── embeddings/
            │   ├── index.json
            │   └── <id>.parquet        # embedding matrix (n_docs × dim)
            ├── visualizations/
            │   ├── index.json
            │   └── <id>.parquet        # x, y, doc_idx, doc_id
            └── topics/
                ├── index.json
                └── <id>/
                    ├── metadata.json
                    ├── labels.parquet  # doc_idx → cluster_id
                    ├── cluster_info.json
                    └── robustness/
                        └── <id>.json
```

Downloaded models are stored separately:

```
app_folder/
└── models/
    ├── sentence_transformers/   # one subdirectory per model
    └── fasttext/                # cc.<lang>.300.bin files
```

Neither `data/` nor `models/` is tracked by git.

---

## Embedding methods

### sentence-transformers

Dense semantic embeddings from the
[sentence-transformers](https://www.sbert.net/) library. Documents are encoded
in batches; the model is loaded from a local cache after the first download.

Suggested models (downloaded on demand):

| Model | Dimensions | Languages | Notes |
|-------|-----------|-----------|-------|
| `all-MiniLM-L6-v2` | 384 | EN | Fast, good quality |
| `all-mpnet-base-v2` | 768 | EN | Higher quality, slower |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 50+ | Multilingual, compact |
| `paraphrase-multilingual-mpnet-base-v2` | 768 | 50+ | Multilingual, higher quality |
| `LaBSE` | 768 | 109 | Best multilingual quality |

Any HuggingFace model ID is accepted.

### fastText

Word-vector averaging using the official
[fastText](https://fasttext.cc/docs/en/crawl-vectors.html) Common Crawl models.
157 language codes are supported (ISO 639-1/3). Models (~2 GB each) are
downloaded from `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/` and
decompressed locally. Out-of-vocabulary tokens are handled by fastText's
subword mechanism.

### TF-IDF / Count

Sparse document-term matrices built with scikit-learn's `TfidfVectorizer` /
`CountVectorizer`. Useful as a fast baseline or for short documents where
subword models are less effective. Supports configurable vocabulary size,
document-frequency thresholds, and n-gram ranges.

---

## Visualization methods

| Method | Notes |
|--------|-------|
| **UMAP** | Non-linear; preserves local and global structure; fast on large corpora. Recommended default. |
| **t-SNE** | Non-linear; excellent local structure; slower; does not support out-of-sample projection. |
| **PCA** | Linear; deterministic; no hyperparameters; good sanity-check baseline. |

Coordinates are stored independently of topic results and can be combined freely
in the plot (any visualization × any topic result).

---

## Clustering methods

### HDBScan

Density-based hierarchical clustering. Automatically determines the number of
clusters; documents that do not belong to any dense region are labelled **−1**
(noise). Works best with UMAP pre-reduction.

Key parameters:
- `min_cluster_size` — minimum number of documents to form a cluster.
- `min_samples` — controls how conservative the cluster boundary is.

### K-Medoids

Partitional clustering that requires specifying *k*. More robust to outliers
than k-means because it uses actual data points as cluster centers. Uses the
[scikit-learn-extra](https://scikit-learn-extra.readthedocs.io/) `KMedoids`
implementation with the PAM algorithm.

### Hierarchical (Agglomerative)

Bottom-up hierarchical clustering. Requires specifying *k*. Supports ward,
complete, average, and single linkage. Ward linkage is restricted to Euclidean
distance.

### LDA (Latent Dirichlet Allocation)

Probabilistic topic model that operates on raw text (no embedding needed).
Each document is represented as a mixture of topics; the dominant topic is used
as the cluster label. Implemented via scikit-learn's
`LatentDirichletAllocation`.

---

## c-TF-IDF topic labelling

All clustering results are automatically labelled using **c-TF-IDF**
(class-based TF-IDF):

```
score(t, c) = log(1 + A / f_t) × tf(t, c) / Σ_t tf(t, c)
```

where:
- `tf(t, c)` — frequency of term *t* in cluster *c* (all documents concatenated)
- `f_t` — total frequency of term *t* across all clusters
- `A` — average number of words per cluster

The top-10 terms per cluster are stored in `cluster_info.json` and displayed
in the *Manage* sub-tab.

---

## Robustness evaluation

K-fold cross-validation estimates clustering stability without a fixed random
seed (each run is intentionally stochastic):

1. Documents are split into *K* folds.
2. For each fold, UMAP + clustering are **fit on K−1 folds**.
3. The held-out fold is projected **out-of-sample** using `umap.transform()`.
4. Labels are predicted using `hdbscan.approximate_predict()` (HDBScan),
   `model.predict()` (K-Medoids), or nearest-centroid assignment (Hierarchical).
5. **AMI** and **ARI** between the reference labels (full-data run) and the
   fold predictions are recorded.

High mean AMI/ARI with low standard deviation indicates stable clustering.

---

## Source layout

```
src/
├── config.py                   # Paths and constants
├── computation.py              # Background-thread job management
├── project/
│   ├── manager.py              # ProjectManager: CRUD
│   └── data.py                 # File loading, text concatenation, ID validation
├── embeddings/
│   ├── manager.py              # EmbeddingManager: compute / list / rename / delete
│   ├── transformers_embed.py   # sentence-transformers encoding
│   ├── fasttext_embed.py       # fastText download + encoding
│   └── dtm_embed.py            # TF-IDF / Count
├── visualization/
│   └── manager.py              # VizManager: UMAP / t-SNE / PCA
├── topics/
│   ├── ctfidf.py               # c-TF-IDF implementation
│   ├── clustering.py           # UMAP pre-reduction + clustering algorithms
│   ├── lda_model.py            # LDA wrapper
│   ├── robustness.py           # K-fold evaluation
│   └── manager.py              # TopicManager: orchestration + persistence
└── ui/
    ├── create_project.py       # Tab 1
    ├── embeddings_tab.py       # Tab 2
    ├── visualization_tab.py    # Tab 3
    ├── topics_tab.py           # Tab 4
    ├── export_tab.py           # Tab 5
    └── about_tab.py            # Tab 6
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI |
| `pandas` / `pyarrow` | Data loading and storage |
| `numpy` | Numerical operations |
| `scikit-learn` | TF-IDF, LDA, PCA, t-SNE, metrics |
| `scikit-learn-extra` | K-Medoids |
| `umap-learn` | UMAP projection |
| `hdbscan` | HDBScan clustering |
| `sentence-transformers` | Dense semantic embeddings |
| `transformers` / `huggingface-hub` | HuggingFace model inference and downloads |
| `torch` | Backend for sentence-transformers |
| `fasttext-wheel` | fastText encoding |
| `plotly` | Interactive scatter plot |

---

## License

Author: Julien Boelaert

MIT License — see [LICENSE](LICENSE).
