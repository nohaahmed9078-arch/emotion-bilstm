"""
All settings in one place.

PAPER_CFG    = Glenn et al. (2023), Sec. 3.8 + Table 7 (single-layer BiLSTM).
BASELINE_CFG = one LSTM layer, same split / preprocessing / embeddings.
IMPROVED_CFG = our modified model for the bonus (chosen on the VALIDATION set only).
"""
import os

# ---------------- Paths ----------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_DIR = os.path.join(ROOT_DIR, "data", "embeddings")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")

# ---------------- Dataset ----------------
HF_DATASET_NAME = "dair-ai/emotion"
HF_DATASET_CONFIG = "split"        # official split: 16,000 train / 2,000 val / 2,000 test

# ---------------- Seeds ----------------
SEED = 42
SEEDS = [42, 43, 44]               # final comparison and bonus: every model is run 3 times

# ---------------- FastText (English, 300-d) ----------------
# The paper used 100-d Indonesian FastText vectors; English FastText is only published in 300-d.
FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.vec.zip"
FASTTEXT_FILE = os.path.join(EMBEDDINGS_DIR, "wiki-news-300d-1M-subword.vec")
EMB_DIM = 300

# ---------------- Model configurations ----------------
PAPER_CFG = dict(
    arch="bilstm",
    remove_stop=True,        # paper: NLTK stop-word removal
    units=512,               # LSTM units per direction
    rec_dropout=0.2,         # NOTE: disables the fast cuDNN kernel -> slow (~15 min per run on a T4)
    lstm_dropout=0.2,
    spatial_dropout=0.2,
    dense_dropout=0.5,
    pooling="max",           # GlobalMaxPooling1D
    lr=1e-3,                 # RMSprop, rho = 0.9
    batch=64,
    epochs=20,
    lr_schedule=False,
    early_stopping=False,
)

BASELINE_CFG = dict(
    arch="baseline",         # Embedding -> LSTM -> softmax
    remove_stop=True,
    units=64,
    lr=1e-3,
    batch=64,
    epochs=20,
    lr_schedule=False,
    early_stopping=False,
)

# Changes w.r.t. the paper, selected on the validation set (see src/ablation.py)
IMPROVED_CFG = {
    **PAPER_CFG,
    "remove_stop": False,    # keep words like "not" / "no"
    "units": 384,
    "rec_dropout": 0.0,      # cuDNN kernel -> much faster training
    "pooling": "maxavg",     # concat(global max pooling, global average pooling)
    "lr_schedule": True,     # ReduceLROnPlateau on val_loss
    "early_stopping": True,  # patience 4 on val_accuracy
    "dense_dropout": 0.4,
}

CONFIGS = {"paper": PAPER_CFG, "baseline": BASELINE_CFG, "improved": IMPROVED_CFG}

# ---------------- Numbers reported by the paper ----------------
# TODO (team): check in Table 8 whether the paper's 76/75/75 are weighted or macro averages
# and name the column correctly in the report.
PAPER_ROWS = [
    {"model": "PAPER: Saputri LR + FastText (Indonesian)", "accuracy %": 62.49},
    {"model": "PAPER: Saputri LR + dense features (Indonesian)", "accuracy %": 69.73},
    {"model": "PAPER: BiLSTM + FastText, tuned (Indonesian, 10-fold CV val acc)",
     "accuracy %": 70.83, "precision %": 76, "recall %": 75, "F1 %": 75},
]
