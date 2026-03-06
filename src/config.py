"""
Central configuration: paths and constants.
The app directory is the working directory (where app.py lives).
"""
from pathlib import Path

# Root of the application (where app.py is located)
APP_DIR = Path(__file__).parent.parent.resolve()

# Data storage
DATA_DIR = APP_DIR / "data"
PROJECTS_DIR = DATA_DIR / "projects"

# Model storage
MODELS_DIR = APP_DIR / "models"
ST_MODELS_DIR = MODELS_DIR / "sentence_transformers"
FASTTEXT_MODELS_DIR = MODELS_DIR / "fasttext"

# Ensure directories exist at import time
for _d in [PROJECTS_DIR, ST_MODELS_DIR, FASTTEXT_MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Embedding constants ────────────────────────────────────────────────────────
FASTTEXT_BASE_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{lang}.300.bin.gz"

# Languages available for fastText (ISO 639-1 / ISO 639-3 codes used by FastText)
FASTTEXT_LANGUAGES = [
    "af", "als", "am", "an", "ar", "arz", "as", "ast", "az",
    "azb", "ba", "bar", "bcl", "be", "bg", "bh", "bn", "bo",
    "bpy", "br", "bs", "ca", "ce", "ceb", "ckb", "co", "cs",
    "cv", "cy", "da", "de", "diq", "dv", "el", "eml", "en",
    "eo", "es", "et", "eu", "fa", "fi", "fr", "frr", "fy",
    "ga", "gl", "gom", "gu", "gd", "he", "hi", "hr", "hsb",
    "ht", "hu", "hy", "ia", "id", "ilo", "io", "is", "it",
    "ja", "jv", "ka", "kk", "km", "kn", "ko", "ku", "ky",
    "la", "lb", "li", "lmo", "lt", "lv", "mai", "mg", "mhr",
    "min", "mk", "ml", "mn", "mr", "mrj", "ms", "mt", "mwl",
    "my", "myv", "mzn", "nah", "nap", "nds", "ne", "new",
    "nl", "nn", "no", "oc", "or", "os", "pa", "pam", "pfl",
    "pl", "pms", "pnb", "ps", "pt", "qu", "rm", "ro", "ru",
    "rue", "sa", "sah", "sc", "scn", "sco", "sd", "sh", "si",
    "sk", "sl", "so", "sq", "sr", "su", "sv", "sw", "ta",
    "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur",
    "uz", "vec", "vi", "vls", "vo", "wa", "war", "wuu", "xmf",
    "yi", "yo", "zh",
]

# ── Visualization constants ────────────────────────────────────────────────────
VIZ_METHODS = ["UMAP", "t-SNE", "PCA"]

UMAP_DEFAULTS = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "cosine",
    "n_components": 2,
}

TSNE_DEFAULTS = {
    "perplexity": 30,
    "learning_rate": "auto",
    "n_iter": 1000,
    "metric": "cosine",
    "n_components": 2,
}

PCA_DEFAULTS = {
    "n_components": 2,
}

# ── Clustering constants ───────────────────────────────────────────────────────
CLUSTERING_METHODS = ["HDBScan", "K-Medoids", "Hierarchical"]
CLUSTER_DIM_REDUCTION_DEFAULTS = {
    "n_components": 5,
    "n_neighbors": 15,
    "min_dist": 0.0,
    "metric": "cosine",
}

HDBSCAN_DEFAULTS = {
    "min_cluster_size": 10,
    "min_samples": 5,
    "metric": "euclidean",
}

KMEDOIDS_DEFAULTS = {
    "n_clusters": 10,
    "metric": "euclidean",
    "method": "pam",
}

HIERARCHICAL_DEFAULTS = {
    "n_clusters": 10,
    "linkage": "ward",
    "metric": "euclidean",
}

LDA_DEFAULTS = {
    "n_topics": 10,
    "max_iter": 10,
    "learning_method": "online",
}

# ── c-TF-IDF constants ─────────────────────────────────────────────────────────
CTFIDF_TOP_N_TERMS = 10

# ── Robustness constants ───────────────────────────────────────────────────────
ROBUSTNESS_N_SPLITS = 5

# ── UI constants ───────────────────────────────────────────────────────────────
TAB_NAMES = ["📁 Projects", "🔢 Embeddings", "🗺️ Visualization", "🏷️ Topics", "📤 Export", "ℹ️ Help"]
PLOT_POINT_SIZE = 4
PLOT_OPACITY = 0.7
