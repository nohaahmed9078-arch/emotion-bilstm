import time
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from config import set_seed


class BestWeights(keras.callbacks.Callback):
    # after training we go back to the epoch with the best validation accuracy
    def __init__(self):
        super().__init__()
        self.best, self.w, self.epoch = -1.0, None, 0

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_accuracy"] > self.best:
            self.best, self.w, self.epoch = logs["val_accuracy"], self.model.get_weights(), epoch + 1

    def on_train_end(self, logs=None):
        if self.w is not None:
            self.model.set_weights(self.w)


def train_model(cfg, seed, D, builder, n_classes, verbose=2):
    keras.backend.clear_session()
    set_seed(seed)
    model = builder(cfg, D, n_classes)
    best = BestWeights()
    cbs = [best]
    if cfg["lr_schedule"]:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                     patience=2, min_lr=1e-5, verbose=0))
    hist = model.fit(D["Xtr"], D["ytr_oh"], validation_data=(D["Xva"], D["yva_oh"]),
                     epochs=cfg["epochs"], batch_size=cfg["batch"], callbacks=cbs, verbose=verbose)
    return model, hist, best.best, best.epoch


FINAL = {}   # results saved by (name, seed) so we don't train twice


def run_final(name, cfg, seed, D, builder, n_classes):
    key = (name, seed)
    if key in FINAL:
        return FINAL[key]
    t0 = time.time()
    model, hist, best_val, best_ep = train_model(cfg, seed, D, builder, n_classes)
    # test set is only used here, after training is done
    y_pred = model.predict(D["Xte"], batch_size=256, verbose=0).argmax(1)
    p, r, f, _ = precision_recall_fscore_support(D["yte"], y_pred, average="macro", zero_division=0)
    FINAL[key] = dict(model=model, hist=hist.history, val_acc=best_val, best_epoch=best_ep,
                      test_acc=accuracy_score(D["yte"], y_pred), macro_p=p, macro_r=r, macro_f1=f,
                      y_pred=y_pred, D=D, cfg=cfg, minutes=(time.time() - t0) / 60)
    R = FINAL[key]
    print(f"[{name} | seed {seed}] best epoch {best_ep} | val acc {best_val:.4f} | "
          f"test acc {R['test_acc']:.4f} | macro-F1 {f:.4f} | {R['minutes']:.1f} min")
    return R
