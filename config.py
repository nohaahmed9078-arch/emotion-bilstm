import os, random
import numpy as np

SEED = 42
SEEDS = [42, 43, 44]
EMB_DIM = 300
VEC_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.vec.zip"
VEC_PATH = "wiki-news-300d-1M-subword.vec"

# settings from the paper (section 3.8 and table 7)
PAPER_CFG = dict(arch="bilstm", remove_stop=True, units=512, rec_dropout=0.2,
                 pooling="max", lr_schedule=False, epochs=20, batch=64, lr=1e-3)

# baseline: one LSTM layer only
BASELINE_CFG = dict(arch="baseline", remove_stop=True, units=64, rec_dropout=0.0,
                    pooling=None, lr_schedule=False, epochs=20, batch=64, lr=1e-3)


def set_seed(seed):
    import tensorflow as tf
    from tensorflow import keras
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
