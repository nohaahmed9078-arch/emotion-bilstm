from tensorflow import keras
from tensorflow.keras import layers
from config import EMB_DIM


def compile_model(model, cfg):
    model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=cfg["lr"], rho=0.9),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_bilstm(cfg, D, n_classes):
    inp = layers.Input(shape=(D["max_len"],))
    x = layers.Embedding(D["vocab_size"], EMB_DIM, trainable=True, name="embedding")(inp)
    x = layers.SpatialDropout1D(cfg.get("spatial_dropout", 0.2))(x)
    x = layers.Bidirectional(layers.LSTM(cfg["units"], return_sequences=True,
                                         dropout=cfg.get("lstm_dropout", 0.2),
                                         recurrent_dropout=cfg["rec_dropout"]))(x)
    if cfg["pooling"] == "max":
        x = layers.GlobalMaxPooling1D()(x)
    else:
        x = layers.Concatenate()([layers.GlobalMaxPooling1D()(x), layers.GlobalAveragePooling1D()(x)])
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(cfg.get("dense_dropout", 0.5))(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(cfg.get("dense_dropout", 0.5))(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.get_layer("embedding").set_weights([D["emb"]])
    return compile_model(model, cfg)
