from tensorflow import keras
from tensorflow.keras import layers
from config import EMB_DIM
from model import compile_model


def build_baseline(cfg, D, n_classes):
    inp = layers.Input(shape=(D["max_len"],))
    x = layers.Embedding(D["vocab_size"], EMB_DIM, trainable=True, name="embedding")(inp)
    x = layers.LSTM(cfg["units"])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.get_layer("embedding").set_weights([D["emb"]])
    return compile_model(model, cfg)
