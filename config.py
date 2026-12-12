"""
All settings in one place (values copied from the notebook DL_Project_BiLSTM_Emotion).

PAPER_CFG    = Glenn et al. (2023), Sec. 3.8 + Table 7: single-layer BiLSTM.
BASELINE_CFG = ONE LSTM layer, same split / preprocessing / embeddings.
"""
import os

# ---------------- Paths ----------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_DIR = os.path.join(ROOT_DIR, "data", "embeddings")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")

# ---------------- Dataset ----------------
HF_DATASET_NAME = "dair-ai/emotion"      # 16,000 train / 2,000 validation / 2,000 test

# ---------------- Seed ----------------
SEED = 42

# ---------------- FastText (English, 300-d) ----------------
# The paper used 100-d FastText trained on Indonesian tweets (not usable for English).
VEC_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.vec.zip"
VEC_PATH = os.path.join(EMBEDDINGS_DIR, "wiki-news-300d-1M-subword.vec")
EMB_DIM = 300

# ---------------- Models ----------------
PAPER_CFG = dict(arch="bilstm", remove_stop=True, units=512, rec_dropout=0.2,
                 pooling="max", lr_schedule=False, epochs=20, batch=64, lr=1e-3)

BASELINE_CFG = dict(arch="baseline", remove_stop=True, units=64, rec_dropout=0.0,
                    pooling=None, lr_schedule=False, epochs=20, batch=64, lr=1e-3)

CONFIGS = {"paper": PAPER_CFG, "baseline": BASELINE_CFG}

# ---------------- Numbers reported by the paper ----------------
# TODO (team): check in Table 8 whether 76/75/75 are macro or weighted averages
# and name the columns correctly in the report.
PAPER_ROWS = [
    {"model": "PAPER: Saputri LR + FastText (Indonesian)", "accuracy %": 62.49},
    {"model": "PAPER: Saputri LR + dense features (Indonesian)", "accuracy %": 69.73},
    {"model": "PAPER: BiLSTM + FastText, tuned (Indonesian, 10-fold CV val acc)",
     "accuracy %": 70.83, "P %": 76, "R %": 75, "F1 %": 75},
]
