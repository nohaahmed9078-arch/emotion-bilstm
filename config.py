"""
All experiment settings live here, so any value can be changed in one place.

[PAPER] = value taken from Glenn et al. (2023), Section 3.8 and Table 7.
[OURS]  = changed for the new dataset; the reason is written next to it.
"""
import os

# ---------------- Paths ----------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")              # CSV files of the dataset
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")      # curves, confusion matrices, metrics
MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")

# ---------------- Reproducibility ----------------
SEED = 42

# ---------------- Dataset ----------------
HF_DATASET_NAME = "dair-ai/emotion"
HF_DATASET_CONFIG = "split"          # official split: 16,000 train / 2,000 val / 2,000 test
CLASS_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # label ids 0..5
NUM_CLASSES = len(CLASS_NAMES)       # [OURS] 6 classes (paper: 5)

# ---------------- Text preprocessing ----------------
REMOVE_STOPWORDS = True   # [PAPER] NLTK stop words (paper: Indonesian list, ours: English list)
MAX_VOCAB = 20000         # [PAPER] embedding has 2,000,000 params = 20,000 words x 100 dims
MAX_LEN = None            # [PAPER] pad to the longest tweet in the training set (None = compute it)

# ---------------- Word embeddings ----------------
# [OURS] The paper used Saputri et al.'s 100-d Indonesian FastText vectors.
# For English we use Facebook's official FastText vectors, which only come in 300-d.
FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
FASTTEXT_FILE = os.path.join(EMBEDDINGS_DIR, "wiki-news-300d-1M.vec")
EMBEDDING_DIM = 300           # [OURS] paper: 100
EMBEDDING_TRAINABLE = True    # [PAPER] embeddings are fine-tuned during training

# ---------------- Paper model (single-layer BiLSTM, Table 7) ----------------
SPATIAL_DROPOUT = 0.2         # [PAPER]
LSTM_UNITS = 512              # [PAPER] per direction -> output size 1024
LSTM_DROPOUT = 0.2            # [PAPER] dropout on the LSTM inputs
LSTM_RECURRENT_DROPOUT = 0.2  # [PAPER] NOTE: makes training slower (no cuDNN kernel).
                              # If one run takes more than ~2 hours, set to 0.0 and say why in the report.
FC1_UNITS = 512               # [PAPER]
FC2_UNITS = 256               # [PAPER]
FC_DROPOUT = 0.5              # [PAPER] after each FC layer

# ---------------- Training (paper model) ----------------
LEARNING_RATE = 0.001         # [PAPER] RMSprop default
RMSPROP_RHO = 0.9             # [PAPER] RMSprop default decay
LOSS = "categorical_crossentropy"  # [PAPER]
BATCH_SIZE = 64               # [PAPER] best value in Table 6
EPOCHS = 20                   # [PAPER]
MONITOR = "val_accuracy"      # [PAPER] keep the epoch with the highest validation accuracy

# ---------------- Baseline (one LSTM layer, from the course) ----------------
BASELINE_EMBEDDING_DIM = 100
BASELINE_LSTM_UNITS = 128
BASELINE_LEARNING_RATE = 0.001
BASELINE_BATCH_SIZE = 64
BASELINE_EPOCHS = 20

# ---------------- Paper results (for the comparison table) ----------------
# Mean validation accuracy over 10-fold CV (Table 5) and the classification report (Table 8).
PAPER_RESULTS = {
    "accuracy": 0.7083,
    "weighted_precision": 0.76,
    "weighted_recall": 0.75,
    "weighted_f1": 0.75,
}
